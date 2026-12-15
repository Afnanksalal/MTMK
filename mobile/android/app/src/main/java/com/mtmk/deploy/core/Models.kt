package com.mtmk.deploy.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/**
 * Schema version matching Python `mtmk.deploy.runtime.VERSION`.
 * SYNC WITH Python: src/mtmk/deploy/runtime.py
 */
const val DEPLOY_BUNDLE_VERSION = 1

/**
 * Default input order matching Python `mtmk.moe.features.INPUT_ORDER` with non-shipped
 * research-only inputs represented as null (preserving the trained 35-dim group gate width).
 * SYNC WITH Python: src/mtmk/deploy/export.py & src/mtmk/moe/features.py
 */
val DEFAULT_SHIP_INPUT_ORDER: List<String?> = listOf(
    "E1",
    "E1eeg",
    "E2",
    "E4",
    "ECG12",
    null,
    null,
)

@Serializable
data class DeployManifest(
    val version: Int,
    @SerialName("contract_version") val contractVersion: Int,
    val fold: Int = 0,
    val seed: Int = 0,
    val routing: String = "hard",
    val tasks: List<String>,
    @SerialName("group_order") val groupOrder: List<String>,
    val groups: Map<String, List<String>>,
    @SerialName("input_order") val inputOrder: List<String?>,
    val contracts: Map<String, ManifestContractSummary> = emptyMap(),
    val parity: ManifestParity? = null,
    val sha256: Map<String, String> = emptyMap(),
)

@Serializable
data class ManifestParity(
    val gates: Map<String, GateParity> = emptyMap(),
    @SerialName("physical_rtol") val physicalRtol: Double? = null,
)

@Serializable
data class GateParity(
    val width: Int,
    val atol: Double? = null,
)

@Serializable
data class ManifestContractSummary(
    @SerialName("input_name") val inputName: String,
    val inputs: Map<String, List<Int>>,
    val slots: List<String>,
    val units: Map<String, String>,
    @SerialName("step_s") val stepS: Double? = null,
    val fs: Double? = null,
    val kind: String,
    val outputs: List<String>,
    @SerialName("target_slots") val targetSlots: List<Int> = emptyList(),
)

@Serializable
data class ExpertContract(
    val task: String,
    @SerialName("input_name") val inputName: String,
    val kind: String,
    val inputs: Map<String, List<Int>>,
    val slots: List<String>,
    val units: Map<String, String>,
    @SerialName("step_s") val stepS: Double? = null,
    val fs: Double? = null,
    val classes: List<String> = emptyList(),
    val outputs: List<String> = emptyList(),
    @SerialName("missing_values") val missingValues: String = "Set mask to 0 at missing entries.",
    @SerialName("local_only") val localOnly: Boolean = false,
    val fold: Int = 0,
    val seed: Int = 0,
    val scaler: ScalerSpec? = null,
    @SerialName("flat_win") val flatWin: Int? = null,
    val calibration: CalibrationSpec? = null,
    val deferral: DeferralSpec? = null,
    val sequence: SequenceSpec? = null,
    @SerialName("target_slots") val targetSlots: List<Int> = emptyList(),
) {
    val steps: Int
        get() = inputs["values"]?.getOrNull(1)
            ?: error("$task: contract missing inputs.values shape")

    val channels: Int
        get() = inputs["values"]?.getOrNull(2)
            ?: error("$task: contract missing inputs.values shape")

    val isClassification: Boolean get() = kind == "cls"
    val isRegression: Boolean get() = kind == "reg"
}

@Serializable
data class ScalerSpec(
    val median: List<Double>,
    val iqr: List<Double>,
    val observed: List<Boolean>,
)

@Serializable
data class CalibrationSpec(
    val temperature: Double,
    val tau: Double,
    @SerialName("log_prior") val logPrior: List<Double> = emptyList(),
)

@Serializable
data class DeferralSpec(
    val kind: String,
    @SerialName("lambda_cov") val lambdaCov: Double = 0.0,
    @SerialName("target_slots") val targetSlots: List<Int> = emptyList(),
)

@Serializable
data class SequenceSpec(
    val transition: List<List<Double>> = emptyList(),
    val prior: List<Double> = emptyList(),
    @SerialName("step_dt") val stepDt: Double = 300.0,
    val gamma: Double = 0.0,
    val beta: Double = 0.0,
)

data class GroupSpec(
    val name: String,
    val tasks: List<String>,
    val inputs: List<String>,
)

data class LoadedBundle(
    val manifest: DeployManifest,
    val contracts: Map<String, ExpertContract>,
    val labels: LabelCatalog,
    val groupSpecs: Map<String, GroupSpec>,
    /**
     * Maps task -> buffer key ("E4" for E4, "E4fit" for E4fit, "E1" for E1, etc.)
     * Mirrors `DeployRuntime.buffer_keys` in Python so tasks sharing an input tensor
     * with different physical units never silently cross-feed.
     */
    val bufferKeys: Map<String, String>,
    val verifiedFileCount: Int,
    val skippedOptionalOnnxCount: Int,
)

/**
 * Single-window float32 tensor pair `(values, mask)` with row-major layout `[steps, channels]`.
 * Non-finite values are always zeroed and masked out, matching `_observations` in `runtime.py`.
 */
data class WindowTensor(
    val inputName: String,
    val steps: Int,
    val channels: Int,
    val values: FloatArray,
    val mask: FloatArray,
) {
    init {
        val expected = steps * channels
        require(steps > 0 && channels > 0) { "$inputName: invalid shape [$steps, $channels]" }
        require(values.size == expected && mask.size == expected) {
            "$inputName: expected $expected floats for [$steps, $channels], got values=${values.size}, mask=${mask.size}"
        }
    }

    fun sanitized(): WindowTensor {
        val cleanX = FloatArray(values.size)
        val cleanM = FloatArray(mask.size)
        for (i in values.indices) {
            val v = values[i]
            val observed = v.isFinite() && mask[i] > 0.5f
            if (observed) {
                cleanX[i] = v
                cleanM[i] = 1.0f
            } else {
                cleanX[i] = 0.0f
                cleanM[i] = 0.0f
            }
        }
        return WindowTensor(inputName, steps, channels, cleanX, cleanM)
    }

    fun valueAt(step: Int, channel: Int): Float = values[step * channels + channel]
    fun maskAt(step: Int, channel: Int): Float = mask[step * channels + channel]

    fun overallCoverage(): Float {
        var obs = 0
        for (i in mask.indices) {
            if (mask[i] > 0.5f) obs++
        }
        return obs.toFloat() / mask.size.toFloat()
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is WindowTensor) return false
        return inputName == other.inputName &&
            steps == other.steps &&
            channels == other.channels &&
            values.contentEquals(other.values) &&
            mask.contentEquals(other.mask)
    }

    override fun hashCode(): Int {
        var result = inputName.hashCode()
        result = 31 * result + steps
        result = 31 * result + channels
        result = 31 * result + values.contentHashCode()
        result = 31 * result + mask.contentHashCode()
        return result
    }
}

/**
 * Rolling contract window matching Python `mtmk.deploy.runtime.WindowBuffer`.
 * Push evenly spaced rows `[C]` or chunks `[T, C]`; non-finite entries become missing (mask=0).
 */
class WindowBuffer(
    val inputName: String,
    val steps: Int,
    val channels: Int,
    val slots: List<String>,
    val stepS: Double?,
    val fs: Double?,
) {
    private val values = FloatArray(steps * channels)
    private val mask = FloatArray(steps * channels)
    var count: Int = 0
        private set

    val ready: Boolean get() = count == steps

    fun pushRow(rowValues: FloatArray, rowMask: FloatArray? = null) {
        require(rowValues.size == channels) { "$inputName: expected $channels channels, got ${rowValues.size}" }
        if (rowMask != null) {
            require(rowMask.size == channels) { "$inputName: mask size mismatch" }
        }
        // Shift left by one row
        val shift = (steps - 1) * channels
        System.arraycopy(values, channels, values, 0, shift)
        System.arraycopy(mask, channels, mask, 0, shift)
        val base = shift
        for (c in 0 until channels) {
            val v = rowValues[c]
            val obs = v.isFinite() && (rowMask == null || rowMask[c] > 0.5f)
            values[base + c] = if (obs) v else 0f
            mask[base + c] = if (obs) 1f else 0f
        }
        count = minOf(count + 1, steps)
    }

    fun snapshot(): WindowTensor = WindowTensor(
        inputName = inputName,
        steps = steps,
        channels = channels,
        values = values.copyOf(),
        mask = mask.copyOf(),
    )

    companion object {
        fun fromContract(contract: ExpertContract): WindowBuffer = WindowBuffer(
            inputName = contract.inputName,
            steps = contract.steps,
            channels = contract.channels,
            slots = contract.slots,
            stepS = contract.stepS,
            fs = contract.fs,
        )
    }
}

data class GateDecision(
    val gateName: String,
    val chosen: String,
    val chosenIndex: Int,
    val candidates: List<String>,
    val available: List<Boolean>,
    val logits: FloatArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is GateDecision) return false
        return gateName == other.gateName &&
            chosen == other.chosen &&
            chosenIndex == other.chosenIndex &&
            candidates == other.candidates &&
            available == other.available &&
            logits.contentEquals(other.logits)
    }

    override fun hashCode(): Int {
        var result = gateName.hashCode()
        result = 31 * result + chosen.hashCode()
        result = 31 * result + chosenIndex
        result = 31 * result + candidates.hashCode()
        result = 31 * result + available.hashCode()
        result = 31 * result + logits.contentHashCode()
        return result
    }
}

/**
 * Policy converting the specialist's on-device `defer_score` into a boolean deferral flag.
 * Higher `defer_score` = higher confidence / lower uncertainty (see `export_v2.py` lines 156 & 167).
 * A prediction is flagged `deferred = true` when `deferScore < threshold` or coverage is zero.
 */
data class DeferralPolicy(
    val clsThreshold: Float = 0.55f,
    val regThreshold: Float = 0.45f,
    val perTaskThresholds: Map<String, Float> = emptyMap(),
) {
    fun thresholdFor(task: String, isClassification: Boolean): Float =
        perTaskThresholds[task] ?: if (isClassification) clsThreshold else regThreshold

    fun shouldDefer(task: String, isClassification: Boolean, deferScore: Float, coverage: Float): Boolean {
        if (!deferScore.isFinite() || coverage <= 0f) return true
        return deferScore < thresholdFor(task, isClassification)
    }
}

data class SpecialistOutput(
    val task: String,
    val kind: String,
    val probabilities: FloatArray? = null,
    val mean: FloatArray? = null,
    val std: FloatArray? = null,
    val deferScore: Float,
    val latencyMs: Double,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SpecialistOutput) return false
        return task == other.task &&
            kind == other.kind &&
            probabilities.contentEquals(other.probabilities) &&
            mean.contentEquals(other.mean) &&
            std.contentEquals(other.std) &&
            deferScore == other.deferScore &&
            latencyMs == other.latencyMs
    }

    override fun hashCode(): Int {
        var result = task.hashCode()
        result = 31 * result + kind.hashCode()
        result = 31 * result + (probabilities?.contentHashCode() ?: 0)
        result = 31 * result + (mean?.contentHashCode() ?: 0)
        result = 31 * result + (std?.contentHashCode() ?: 0)
        result = 31 * result + deferScore.hashCode()
        result = 31 * result + latencyMs.hashCode()
        return result
    }
}

data class PredictionResult(
    val group: String,
    val task: String,
    val kind: String,
    val labels: List<String>,
    val probabilities: FloatArray? = null,
    val predictedLabel: String? = null,
    val mean: FloatArray? = null,
    val std: FloatArray? = null,
    val targetSlots: List<Int> = emptyList(),
    val units: Map<String, String> = emptyMap(),
    val deferScore: Float,
    val deferThreshold: Float,
    val deferred: Boolean,
    val coverage: Float,
    val groupGate: GateDecision? = null,
    val expertGate: GateDecision? = null,
    val latencyMs: Double = 0.0,
    val simulatedFallback: Boolean = false,
) {
    val topProbability: Float?
        get() = probabilities?.maxOrNull()

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PredictionResult) return false
        return group == other.group &&
            task == other.task &&
            kind == other.kind &&
            labels == other.labels &&
            probabilities.contentEquals(other.probabilities) &&
            predictedLabel == other.predictedLabel &&
            mean.contentEquals(other.mean) &&
            std.contentEquals(other.std) &&
            targetSlots == other.targetSlots &&
            units == other.units &&
            deferScore == other.deferScore &&
            deferThreshold == other.deferThreshold &&
            deferred == other.deferred &&
            coverage == other.coverage &&
            groupGate == other.groupGate &&
            expertGate == other.expertGate &&
            latencyMs == other.latencyMs &&
            simulatedFallback == other.simulatedFallback
    }

    override fun hashCode(): Int {
        var result = group.hashCode()
        result = 31 * result + task.hashCode()
        result = 31 * result + kind.hashCode()
        result = 31 * result + labels.hashCode()
        result = 31 * result + (probabilities?.contentHashCode() ?: 0)
        result = 31 * result + (predictedLabel?.hashCode() ?: 0)
        result = 31 * result + (mean?.contentHashCode() ?: 0)
        result = 31 * result + (std?.contentHashCode() ?: 0)
        result = 31 * result + targetSlots.hashCode()
        result = 31 * result + units.hashCode()
        result = 31 * result + deferScore.hashCode()
        result = 31 * result + deferThreshold.hashCode()
        result = 31 * result + deferred.hashCode()
        result = 31 * result + coverage.hashCode()
        result = 31 * result + (groupGate?.hashCode() ?: 0)
        result = 31 * result + (expertGate?.hashCode() ?: 0)
        result = 31 * result + latencyMs.hashCode()
        result = 31 * result + simulatedFallback.hashCode()
        return result
    }
}

/**
 * Combined dashboard output produced from a snapshot of windows:
 * - `freeRouted`: the top-level MoE hard-routed winner (runs exactly one specialist)
 * - `byGroup`: per-group hard-routed specialist results (sleep, state, trends, ecg)
 */
data class DashboardInferenceSuite(
    val freeRouted: PredictionResult?,
    val sleep: PredictionResult?,
    val state: PredictionResult?,
    val trends: PredictionResult?,
    val ecg: PredictionResult?,
    val anyDeferred: Boolean = listOfNotNull(freeRouted, sleep, state, trends, ecg).any { it.deferred },
)
