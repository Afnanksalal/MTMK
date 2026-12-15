package com.mtmk.deploy.core

import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap

/**
 * Low-level inference backend executing named LiteRT/TFLite signatures.
 * Abstracted behind an interface so GateRunner, SpecialistRunner, and Orchestrator
 * can be unit-tested on pure JVM with deterministic fake models.
 */
interface InterpreterBackend : AutoCloseable {
    /**
     * Executes a gate model (`gates/<name>.tflite`) signature:
     *   input:  `features` -> FloatArray `[1, width]`
     *   output: `logits`   -> FloatArray `[n_out]`
     */
    fun runGate(relativePath: String, features: FloatArray, outputCount: Int): FloatArray

    /**
     * Executes a specialist model (`experts/<task>/model.tflite`) signature:
     *   inputs: `values`, `mask` -> row-major `[steps, channels]` (batched to `[1, steps, channels]`)
     *   outputs:
     *     - classification: `probabilities` `[K]`, `defer_score` scalar
     *     - regression:     `mean` `[C]`, `std` `[C]`, `defer_score` scalar
     */
    fun runSpecialist(
        relativePath: String,
        contract: ExpertContract,
        window: WindowTensor,
    ): SpecialistOutput
}

/**
 * Production Android backend backed by Google AI Edge LiteRT (`com.google.ai.edge.litert:litert`).
 * Uses single-threaded CPU execution (`numThreads = 1`) to match the Python parity benchmarks
 * (< 10 ms/window per D2) and caches loaded `Interpreter` instances lazily per relative asset path.
 */
class AndroidLiteRtBackend(
    private val bundleSource: BundleSource,
    private val numThreads: Int = 1,
    private val signatureKey: String = "serving_default",
) : InterpreterBackend {

    private class LockedInterpreter(val interpreter: Interpreter) {
        val lock = Any()
    }

    private val interpreters = ConcurrentHashMap<String, LockedInterpreter>()

    private fun getOrLoad(relativePath: String): LockedInterpreter =
        interpreters.computeIfAbsent(relativePath) { path ->
            val buffer: ByteBuffer = bundleSource.loadModelBuffer(path)
            val options = Interpreter.Options().apply {
                setNumThreads(numThreads)
            }
            LockedInterpreter(Interpreter(buffer, options))
        }

    override fun runGate(relativePath: String, features: FloatArray, outputCount: Int): FloatArray {
        val holder = getOrLoad(relativePath)
        val inputBatch = arrayOf(features)
        val logitsBatch = Array(1) { FloatArray(outputCount) }
        val inputs = mapOf<String, Any>("features" to inputBatch)
        val outputs = mapOf<String, Any>("logits" to logitsBatch)

        synchronized(holder.lock) {
            holder.interpreter.runSignature(inputs, outputs, resolveSignatureKey(holder.interpreter))
        }
        return logitsBatch[0]
    }

    override fun runSpecialist(
        relativePath: String,
        contract: ExpertContract,
        window: WindowTensor,
    ): SpecialistOutput {
        val clean = window.sanitized()
        require(clean.steps == contract.steps && clean.channels == contract.channels) {
            "${contract.task}: expected [${contract.steps}, ${contract.channels}], " +
                "got [${clean.steps}, ${clean.channels}]"
        }

        val holder = getOrLoad(relativePath)
        val values3d = toBatch3D(clean.values, clean.steps, clean.channels)
        val mask3d = toBatch3D(clean.mask, clean.steps, clean.channels)

        val inputs = mapOf<String, Any>(
            "values" to values3d,
            "mask" to mask3d,
        )

        val startNs = System.nanoTime()
        return if (contract.isClassification) {
            val nClasses = contract.classes.size
            val probsBatch = Array(1) { FloatArray(nClasses) }
            val deferBatch = FloatArray(1)
            val outputs = mapOf<String, Any>(
                "probabilities" to probsBatch,
                "defer_score" to deferBatch,
            )
            synchronized(holder.lock) {
                holder.interpreter.runSignature(inputs, outputs, resolveSignatureKey(holder.interpreter))
            }
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
            SpecialistOutput(
                task = contract.task,
                kind = contract.kind,
                probabilities = probsBatch[0],
                deferScore = deferBatch[0],
                latencyMs = elapsedMs,
            )
        } else {
            val nChannels = contract.channels
            val meanBatch = Array(1) { FloatArray(nChannels) }
            val stdBatch = Array(1) { FloatArray(nChannels) }
            val deferBatch = FloatArray(1)
            val outputs = mapOf<String, Any>(
                "mean" to meanBatch,
                "std" to stdBatch,
                "defer_score" to deferBatch,
            )
            synchronized(holder.lock) {
                holder.interpreter.runSignature(inputs, outputs, resolveSignatureKey(holder.interpreter))
            }
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
            SpecialistOutput(
                task = contract.task,
                kind = contract.kind,
                mean = meanBatch[0],
                std = stdBatch[0],
                deferScore = deferBatch[0],
                latencyMs = elapsedMs,
            )
        }
    }

    private fun resolveSignatureKey(interpreter: Interpreter): String {
        val keys = interpreter.signatureKeys
        return when {
            keys.contains(signatureKey) -> signatureKey
            keys.isNotEmpty() -> keys[0]
            else -> signatureKey
        }
    }

    override fun close() {
        for (holder in interpreters.values) {
            synchronized(holder.lock) {
                holder.interpreter.close()
            }
        }
        interpreters.clear()
    }

    companion object {
        internal fun toBatch3D(flat: FloatArray, steps: Int, channels: Int): Array<Array<FloatArray>> {
            val inner = Array(steps) { t ->
                val row = FloatArray(channels)
                System.arraycopy(flat, t * channels, row, 0, channels)
                row
            }
            return arrayOf(inner)
        }
    }
}
