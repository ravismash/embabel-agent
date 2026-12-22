/*
 * Copyright 2024-2026 Embabel Pty Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.embabel.agent.api.tool.async

import com.embabel.agent.api.common.Asyncer
import com.embabel.agent.api.tool.DelegatingTool
import com.embabel.agent.api.tool.Tool
import com.embabel.agent.api.tool.ToolCallContext
import com.embabel.agent.core.AgentProcess
import com.embabel.agent.spi.support.AgentProcessAccessor
import org.slf4j.LoggerFactory
import tools.jackson.databind.SerializationFeature
import tools.jackson.databind.json.JsonMapper
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.time.Duration
import java.time.Instant
import java.util.UUID
import java.util.concurrent.CancellationException
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CompletionException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException

/**
 * Proof of concept for the "Async Tool Decorator" in embabel-agent#2346 (the simplified model with a callback).
 *
 * 1. The LLM calls the tool.
 * 2. This decorator starts the delegate in the background with the [Asyncer]
 *    (the same infrastructure the parallel tool loop uses) and at once answers the LLM
 *    that the tool was invoked with its input, that the result is pending, and with a call id.
 * 3. The tool loop finishes without waiting, so the tool's run time does not count
 *    against the LLM timeout and cannot cause a retry.
 * 4. When the delegate finishes, [timeout] passes or [cancel] is called, [listener] gets an
 *    [AsyncToolCompletion]. The listener runs on the [Asyncer], with the agent process that made the call.
 * 5. The application continues the conversation in a separate LLM call with the respond API,
 *    passing [AsyncToolCompletion.toUserMessage]; the call id links that message to step 2.
 *
 * Repeated calls do not run a side-effecting tool twice. These guards are kept per agent process
 * (the process current when the tool is called), so one instance can be shared by many users or
 * conversations: a call never joins, and a failure never blocks, a call from another process.
 * Calls made outside any agent process share one scope.
 * - With [onePendingPerTool] (the default), any call in the same process while a call of this tool
 *   is pending there joins it, even with reworded arguments, and gets the same call id. Real models
 *   asked "is it ready?" tend to call again with different wording.
 * - Otherwise only a call in the same process with the same input (compared as JSON, so key order
 *   and spacing don't matter) joins the running call.
 * - After a timeout or cancel the delegate is interrupted. Stopping is cooperative: until the
 *   delegate really ends, a repeat is refused with an error instead of starting a second run.
 * - With [failureCooldown], a call within that time after a failed run in the same process is
 *   refused with an error telling the model not to retry, so a model does not loop on a failing tool.
 *
 * Artifacts: to sink a [Tool.Result.WithArtifact] (blackboard, assets), put the sinking decorator
 * inside this one, `AsyncTool(ArtifactSinkingTool(slow, ...), ...)`, so it runs when the real result
 * exists; a decorator outside only sees the pending reply. The artifact is also on
 * [AsyncToolCompletion.artifact], with the context, agent process and real running time.
 *
 * Not covered in this POC: persistence of running calls across restarts, provider continuation
 * ids, tool events for the background run (events time only the pending reply; the completion
 * has the real running time), and control-flow exceptions thrown by the delegate (replan,
 * terminate), which are reported as errors because the calling tool loop has moved on.
 *
 * @param delegate the slow tool
 * @param asyncer runs the delegate and the listener off the tool loop thread
 * @param listener called with the result when the delegate finishes, times out or is cancelled
 * @param timeout bound on the background run, [DEFAULT_TIMEOUT] by default; null for none.
 *   When it passes the delegate is interrupted and the completion is an error
 * @param onePendingPerTool when true, a call while any call of this tool is pending in the same agent process joins it
 * @param failureCooldown when set, calls in the same agent process within this time after a failed run there are refused
 * @param callIdGenerator creates call ids; random UUIDs by default
 */
class AsyncTool @JvmOverloads constructor(
    override val delegate: Tool,
    private val asyncer: Asyncer,
    private val listener: AsyncToolListener,
    private val timeout: Duration? = DEFAULT_TIMEOUT,
    private val onePendingPerTool: Boolean = true,
    private val failureCooldown: Duration? = DEFAULT_FAILURE_COOLDOWN,
    private val callIdGenerator: () -> String = { UUID.randomUUID().toString() },
) : DelegatingTool {

    private val logger = LoggerFactory.getLogger(javaClass)

    override val definition: Tool.Definition = Tool.Definition(
        name = delegate.definition.name,
        description = delegate.definition.description +
            "\nThis tool runs in the background: it returns a callId at once and the result arrives in a later message.",
        inputSchema = delegate.definition.inputSchema,
        metadata = delegate.definition.metadata,
    )

    override val metadata: Tool.Metadata get() = delegate.metadata

    private class Running(
        val callId: String,
        val input: String,
        val context: ToolCallContext,
        val agentProcess: AgentProcess?,
        val completion: CompletableFuture<AsyncToolCompletion> = CompletableFuture(),
        /** First of the delegate's result, the timeout and a cancel. */
        val outcome: CompletableFuture<Tool.Result> = CompletableFuture(),
    ) {
        val startedAt: Instant = Instant.now()

        /** Set when the wait ended (timeout or cancel) before the delegate did. */
        @Volatile
        var stopped: Boolean = false

        /** Thread running the delegate, set only while the delegate runs; guarded by `this`. */
        private var worker: Thread? = null

        fun <T> runOnWorker(block: () -> T): T {
            synchronized(this) { worker = Thread.currentThread() }
            try {
                return block()
            } finally {
                synchronized(this) { worker = null }
                // An interrupt that arrived as the delegate returned must not leak to the pooled thread's next task
                Thread.interrupted()
            }
        }

        fun interrupt() {
            synchronized(this) { worker?.interrupt() }
        }
    }

    private class Failure(val at: Instant, val callId: String, val message: String)

    /** Calls whose delegate has not ended yet, by slot key, so a repeated call joins the running one. */
    private val runningBySlot = ConcurrentHashMap<String, Running>()

    /** Calls whose completion has not been delivered yet, keyed by call id. */
    private val runningById = ConcurrentHashMap<String, Running>()

    /** Last failed run per agent process scope, for [failureCooldown]. */
    private val lastFailureByScope = ConcurrentHashMap<String, Failure>()

    override fun call(input: String, context: ToolCallContext): Tool.Result {
        val agentProcess = AgentProcess.get()
        val scope = scopeOf(agentProcess)
        recentFailure(scope)?.let { failure ->
            logger.info("Tool '{}' failed {} ago (callId {}); refusing to run it again", definition.name,
                Duration.between(failure.at, Instant.now()), failure.callId)
            return Tool.Result.error(
                "Tool '${definition.name}' FAILED moments ago (callId ${failure.callId}): ${failure.message}. " +
                    "It was not run again. Tell the user it failed; do not call it again for this request.",
            )
        }
        var started: Running? = null
        val slot = scope + SCOPE_SEPARATOR + if (onePendingPerTool) ONE_SLOT else canonicalKey(input)
        val running = runningBySlot.computeIfAbsent(slot) {
            Running(callIdGenerator(), input, context, agentProcess).also {
                runningById[it.callId] = it
                started = it
            }
        }
        if (running !== started) {
            if (running.stopped) {
                logger.warn("Tool '{}' was stopped but has not ended yet, callId {}", definition.name, running.callId)
                return Tool.Result.error(
                    "Tool '${definition.name}' is still running from an earlier call (callId ${running.callId}) " +
                        "that timed out or was cancelled. It was not started again.",
                )
            }
            logger.debug("Tool '{}' already pending, callId {}", definition.name, running.callId)
            return Tool.Result.text(pendingMessage(running.input, running.callId, alreadyRunning = true))
        }
        try {
            start(slot, running)
        } catch (e: Exception) {
            // The asyncer refused the task: nothing runs, so tell the LLM now
            runningBySlot.remove(slot, running)
            runningById.remove(running.callId, running)
            running.completion.completeExceptionally(e)
            return Tool.Result.error("Could not start tool '${definition.name}': ${e.message}", e)
        }
        return Tool.Result.text(pendingMessage(input, running.callId, alreadyRunning = false))
    }

    /**
     * The completion of a call not yet delivered to the listener, or null if [callId] is unknown or done.
     * Lets the application wait for a result instead of using the listener.
     */
    fun running(callId: String): CompletableFuture<AsyncToolCompletion>? =
        runningById[callId]?.completion

    /** Number of calls whose tool is still running, including ones stopped but not yet ended. */
    fun runningCount(): Int = runningBySlot.size

    /**
     * Stops the call with this call id: interrupts the delegate and completes the call
     * with an error, which the listener receives as usual. A cancel does not start [failureCooldown].
     * @return false if no call with this id is pending
     */
    fun cancel(callId: String): Boolean {
        val running = runningById[callId] ?: return false
        return stop(running, Tool.Result.error("Tool '${definition.name}' was cancelled", CancellationException("cancelled")))
    }

    private fun start(slot: String, running: Running) {
        running.outcome.thenAccept { result -> deliver(running, result) }
        asyncer.async { running.runOnWorker { delegate.call(running.input, running.context) } }
            .whenComplete { result, error ->
                // The tool really ended: a call after this point starts a new run
                runningBySlot.remove(slot, running)
                running.outcome.complete(result ?: errorResult(error))
            }
        if (timeout != null) {
            CompletableFuture.delayedExecutor(timeout.toMillis(), TimeUnit.MILLISECONDS).execute {
                stop(
                    running,
                    Tool.Result.error(
                        "Tool '${definition.name}' timed out after ${timeout.toMillis()}ms and was stopped",
                        TimeoutException("timed out"),
                    ),
                )
            }
        }
    }

    /** Ends the wait with [result] if the delegate has not ended, and interrupts the delegate. */
    private fun stop(running: Running, result: Tool.Result): Boolean {
        if (running.outcome.isDone) return false
        running.stopped = true
        if (!running.outcome.complete(result)) {
            running.stopped = false
            return false
        }
        running.interrupt()
        return true
    }

    /** Hands the completion to the listener on the asyncer, never on the timer thread. */
    private fun deliver(running: Running, result: Tool.Result) {
        val completion = AsyncToolCompletion(
            callId = running.callId,
            toolName = definition.name,
            input = running.input,
            result = result,
            runningTime = Duration.between(running.startedAt, Instant.now()),
            context = running.context,
            agentProcess = running.agentProcess,
        )
        if (failureCooldown != null && result is Tool.Result.Error && result.cause !is CancellationException) {
            val now = Instant.now()
            // Drop expired entries so processes that never call again do not pile up
            lastFailureByScope.values.removeIf { Duration.between(it.at, now) >= failureCooldown }
            lastFailureByScope[scopeOf(running.agentProcess)] = Failure(now, running.callId, result.message)
        }
        runningById.remove(running.callId, running)
        val notify = {
            AgentProcessAccessor.with(running.agentProcess) {
                try {
                    listener.onComplete(completion)
                } catch (e: Exception) {
                    logger.warn("Listener failed for tool '{}' callId {}", definition.name, running.callId, e)
                } finally {
                    running.completion.complete(completion)
                }
            }
        }
        try {
            asyncer.async(notify)
        } catch (e: Exception) {
            logger.warn("Asyncer refused the listener for tool '{}'; running it inline", definition.name, e)
            notify()
        }
    }

    private fun recentFailure(scope: String): Failure? {
        val cooldown = failureCooldown ?: return null
        val failure = lastFailureByScope[scope] ?: return null
        return failure.takeIf { Duration.between(it.at, Instant.now()) < cooldown }
    }

    /** Guards are kept per agent process; calls outside any process share [NO_PROCESS_SCOPE]. */
    private fun scopeOf(agentProcess: AgentProcess?): String = agentProcess?.id ?: NO_PROCESS_SCOPE

    /**
     * Same arguments in another key order or spacing give the same key, so they join the running call.
     * Input that is not JSON is used as it is.
     */
    private fun canonicalKey(input: String): String =
        runCatching { canonicalMapper.writeValueAsString(canonicalMapper.readValue(input, Any::class.java)) }
            .getOrDefault(input)

    private fun errorResult(error: Throwable): Tool.Result {
        val cause = if (error is CompletionException && error.cause != null) error.cause!! else error
        return Tool.Result.error("Tool '${definition.name}' failed: ${cause.message}", cause)
    }

    private fun pendingMessage(input: String, callId: String, alreadyRunning: Boolean): String {
        val note = if (alreadyRunning) {
            "A call of this tool is already running with the input shown; this call joined it and did not start a new run."
        } else {
            "The tool was invoked and is running."
        }
        val reply = objectMapper.createObjectNode()
        reply.put("status", "pending")
        reply.put("tool", definition.name)
        val parsedInput = runCatching { objectMapper.readTree(input) }.getOrNull()
        if (parsedInput != null) reply.set("input", parsedInput) else reply.put("input", input)
        reply.put("callId", callId)
        reply.put(
            "message",
            "$note Its result will arrive in a later message with this callId. " +
                "Do not call the tool again for this request; tell the user the result is on its way.",
        )
        return objectMapper.writeValueAsString(reply)
    }

    companion object {

        /** Default bound on a background run, so a tool that hangs does not stay running forever. */
        @JvmField
        val DEFAULT_TIMEOUT: Duration = Duration.ofMinutes(5)

        /** Default time after a failed run during which the tool is not run again. */
        @JvmField
        val DEFAULT_FAILURE_COOLDOWN: Duration = Duration.ofSeconds(30)

        private const val ONE_SLOT = "*"

        private const val NO_PROCESS_SCOPE = ""

        private const val SCOPE_SEPARATOR = "\u0000"

        private val objectMapper = jacksonObjectMapper()

        private val canonicalMapper = JsonMapper.builder()
            .enable(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS)
            .build()
    }
}
