package com.mtmk.deploy.replay

import com.mtmk.deploy.core.DashboardInferenceSuite
import com.mtmk.deploy.core.DEFAULT_SHIP_INPUT_ORDER
import com.mtmk.deploy.core.DeferralPolicy
import com.mtmk.deploy.core.GateDecision
import com.mtmk.deploy.core.LabelCatalog
import com.mtmk.deploy.core.MaskFeatureExtractor
import com.mtmk.deploy.core.PredictionResult
import com.mtmk.deploy.core.WindowTensor
import com.mtmk.deploy.health.HealthConnectSlotMap
import kotlin.math.exp
import kotlin.math.ln

/**
 * Lightweight, clearly badged preview predictor used ONLY when the real LiteRT deploy bundle
 * (`assets/deploy/manifest.json` + `*.tflite`) has not been synced into Android assets yet.
 *
 * Still runs the real [MaskFeatureExtractor] coverage summaries and [DeferralPolicy] so the
 * full UI, coverage inspector, Health Connect pipeline, and deferral alerts can be explored
 * out of the box before running `scripts/copy_assets.sh`.
 */
object FallbackDemoPredictor {

    fun predictSuite(
        windows: Map<String, WindowTensor>,
        stateTask: String = "E2",
        policy: DeferralPolicy,
        scenarioHint: ReplayScenario? = null,
    ): DashboardInferenceSuite {
        if (windows.isEmpty()) {
            return DashboardInferenceSuite(null, null, null, null, null, anyDeferred = false)
        }

        val byRouterInput = windows.entries.associate { (k, w) -> w.inputName to w.sanitized() }
        // Still exercise the real MaskFeatureExtractor to validate window contracts
        val groupFeats = MaskFeatureExtractor.groupFeatures(byRouterInput, DEFAULT_SHIP_INPUT_ORDER)

        val groupOrder = listOf("sleep", "state", "trends", "ecg")
        val groupScores = FloatArray(groupOrder.size) { i ->
            when (groupOrder[i]) {
                "sleep" -> if ("E1" in windows || "E1eeg" in windows) groupFeats[0] * 3f + 0.4f else -10f
                "state" -> if ("E2" in windows) groupFeats[8] * 3f + 0.5f else -10f
                "trends" -> if ("E4fit" in windows || "E4" in windows) groupFeats[12] * 2.5f + 0.3f else -10f
                "ecg" -> if ("ECG12" in windows) groupFeats[16] * 3.2f + 0.6f else -10f
                else -> -10f
            }
        }
        val groupAvail = listOf(
            "E1" in windows || "E1eeg" in windows,
            "E2" in windows,
            "E4fit" in windows || "E4" in windows,
            "ECG12" in windows,
        )
        val bestGroupIdx = groupAvail.indices
            .filter { groupAvail[it] }
            .maxByOrNull { groupScores[it] } ?: 0
        val groupGate = GateDecision(
            gateName = "group (preview)",
            chosen = groupOrder[bestGroupIdx],
            chosenIndex = bestGroupIdx,
            candidates = groupOrder,
            available = groupAvail,
            logits = groupScores,
        )

        val sleep = windows["E1"]?.let { predictSleep(it, policy, scenarioHint?.sleepHint, groupGate) }
        val state = windows["E2"]?.let { predictState(it, stateTask, policy, scenarioHint?.stateHint) }
        val trends = (windows["E4fit"] ?: windows["E4"])?.let {
            val isFit = "E4fit" in windows
            predictTrends(it, isFit, policy, groupGate)
        }
        val ecg = windows["ECG12"]?.let { predictEcg(it, policy, scenarioHint?.ecgAbnormal, groupGate) }

        val freeWinner = when (groupGate.chosen) {
            "sleep" -> sleep
            "state" -> state
            "trends" -> trends
            "ecg" -> ecg
            else -> sleep ?: state ?: trends ?: ecg
        }

        return DashboardInferenceSuite(
            freeRouted = freeWinner,
            sleep = sleep,
            state = state,
            trends = trends,
            ecg = ecg,
        )
    }

    private fun predictSleep(
        window: WindowTensor,
        policy: DeferralPolicy,
        hint: String?,
        groupGate: GateDecision,
    ): PredictionResult {
        val summary = MaskFeatureExtractor.coverageSummary(window.mask, window.steps, window.channels)
        val cov = summary[0]
        val hrMean = channelMean(window, 0) ?: 64f
        val actMean = channelMean(window, 3) ?: 0.02f

        val logits = when (hint) {
            "deep" -> floatArrayOf(-1.4f, 0.3f, 2.2f, 0.2f)
            "rem" -> floatArrayOf(-1.2f, 0.4f, 0.1f, 2.1f)
            "wake" -> floatArrayOf(2.0f, 0.2f, -1.6f, -1.2f)
            else -> when {
                actMean > 0.15f || hrMean > 78f -> floatArrayOf(1.9f, 0.4f, -1.5f, -1.0f)
                hrMean < 58f -> floatArrayOf(-1.4f, 0.3f, 2.1f, 0.3f)
                else -> floatArrayOf(-0.6f, 1.5f, 0.3f, 0.5f)
            }
        }
        // Dampen confidence proportionally to missing coverage
        val scale = (0.35f + 0.65f * cov).coerceIn(0.2f, 1.0f)
        val probs = softmax(FloatArray(logits.size) { logits[it] * scale })
        val deferScore = clsDeferScore(probs, cov, lambdaCov = 0.3f)
        val classes = listOf("wake", "light", "deep", "rem")
        val threshold = policy.thresholdFor("E1", isClassification = true)

        return PredictionResult(
            group = "sleep",
            task = "E1",
            kind = "cls",
            labels = classes,
            probabilities = probs,
            predictedLabel = classes[probs.indices.maxBy { probs[it] }],
            units = emptyMap(),
            deferScore = deferScore,
            deferThreshold = threshold,
            deferred = policy.shouldDefer("E1", isClassification = true, deferScore, cov),
            coverage = cov,
            groupGate = groupGate,
            expertGate = GateDecision("expert_sleep (preview)", "E1", 0, listOf("E1", "E1eeg"), listOf(true, false), floatArrayOf(1.8f, -4.0f)),
            latencyMs = 1.4,
            simulatedFallback = true,
        )
    }

    private fun predictState(
        window: WindowTensor,
        stateTask: String,
        policy: DeferralPolicy,
        hint: String?,
    ): PredictionResult {
        val summary = MaskFeatureExtractor.coverageSummary(window.mask, window.steps, window.channels)
        val cov = summary[0]
        val rmssd = channelMean(window, 0) ?: 45f
        val rhr = channelMean(window, 1) ?: 72f
        val act = channelMean(window, 4) ?: 0.02f
        val scale = (0.3f + 0.7f * cov).coerceIn(0.15f, 1.0f)

        val (classes, rawLogits) = when (stateTask) {
            "E2act" -> {
                val dynBias = if (act > 0.08f || hint == "stress") 1.7f else -1.6f
                listOf("static", "dynamic") to floatArrayOf(-dynBias * scale, dynBias * scale)
            }
            "E2cap" -> {
                val logits = when {
                    act > 0.14f -> floatArrayOf(-1.8f, -0.4f, 0.5f, 2.0f)
                    act > 0.04f -> floatArrayOf(-1.2f, 0.4f, 1.7f, -0.3f)
                    rhr < 60f -> floatArrayOf(1.9f, 0.3f, -1.2f, -1.8f)
                    else -> floatArrayOf(-0.6f, 1.8f, 0.4f, -1.3f)
                }
                listOf("sleep", "sedentary", "light", "moderate-vigorous") to FloatArray(logits.size) { logits[it] * scale }
            }
            else -> {
                val stressBias = when (hint) {
                    "stress" -> 1.8f
                    "baseline" -> -1.7f
                    else -> if (rhr > 84f || rmssd < 28f) 1.5f else -1.3f
                }
                listOf("baseline", "stress") to floatArrayOf(-stressBias * scale, stressBias * scale)
            }
        }
        val probs = softmax(rawLogits)
        val deferScore = clsDeferScore(probs, cov, lambdaCov = 0.15f)
        val threshold = policy.thresholdFor(stateTask, isClassification = true)

        return PredictionResult(
            group = "state",
            task = stateTask,
            kind = "cls",
            labels = classes,
            probabilities = probs,
            predictedLabel = classes[probs.indices.maxBy { probs[it] }],
            units = emptyMap(),
            deferScore = deferScore,
            deferThreshold = threshold,
            deferred = policy.shouldDefer(stateTask, isClassification = true, deferScore, cov),
            coverage = cov,
            groupGate = null,
            expertGate = null, // State specialists are always pinned by user task selection
            latencyMs = 0.9,
            simulatedFallback = true,
        )
    }

    private fun predictTrends(
        window: WindowTensor,
        isFit: Boolean,
        policy: DeferralPolicy,
        groupGate: GateDecision,
    ): PredictionResult {
        val task = if (isFit) "E4fit" else "E4"
        val slots = HealthConnectSlotMap.PROFILE_E4FIT.slots
        val summary = MaskFeatureExtractor.coverageSummary(window.mask, window.steps, window.channels)
        val cov = summary[0]

        val means = FloatArray(slots.size) { c -> channelMean(window, c) ?: 0f }
        val stds = FloatArray(slots.size) { c ->
            val base = when (slots[c]) {
                "rmssd" -> 6.2f
                "rhr" -> 4.1f
                "sleep_duration" -> 0.08f
                "skin_temp" -> 0.35f
                "circadian" -> 0.12f
                "activity" -> if (isFit) 3.4f else 4.8f
                else -> 1.0f
            }
            base / cov.coerceAtLeast(0.2f)
        }
        val targetSlots = if (isFit) listOf(0, 2, 3, 5) else listOf(2, 5)
        val units = if (isFit) HealthConnectSlotMap.PROFILE_E4FIT.units else mapOf(
            "activity" to "mims_per_min",
            "sleep_duration" to "algo_hours",
        )
        val deferScore = (cov * 0.85f).coerceIn(0.05f, 0.95f)
        val threshold = policy.thresholdFor(task, isClassification = false)

        return PredictionResult(
            group = "trends",
            task = task,
            kind = "reg",
            labels = slots,
            mean = means,
            std = stds,
            targetSlots = targetSlots,
            units = units,
            deferScore = deferScore,
            deferThreshold = threshold,
            deferred = policy.shouldDefer(task, isClassification = false, deferScore, cov),
            coverage = cov,
            groupGate = groupGate,
            expertGate = GateDecision(
                "expert_trends (preview)",
                task,
                if (isFit) 1 else 0,
                listOf("E4", "E4fit"),
                listOf(!isFit, isFit),
                if (isFit) floatArrayOf(-3.0f, 2.1f) else floatArrayOf(2.1f, -3.0f),
            ),
            latencyMs = 1.8,
            simulatedFallback = true,
        )
    }

    private fun predictEcg(
        window: WindowTensor,
        policy: DeferralPolicy,
        abnormalHint: Boolean?,
        groupGate: GateDecision,
    ): PredictionResult {
        val summary = MaskFeatureExtractor.coverageSummary(window.mask, window.steps, window.channels)
        val cov = summary[0]
        val isAbn = abnormalHint ?: false
        val logits = if (isAbn) floatArrayOf(-1.6f, 2.2f) else floatArrayOf(2.3f, -1.7f)
        val scale = (0.3f + 0.7f * cov).coerceIn(0.2f, 1.0f)
        val probs = softmax(floatArrayOf(logits[0] * scale, logits[1] * scale))
        val deferScore = clsDeferScore(probs, cov, lambdaCov = 0.2f)
        val classes = listOf("normal", "abnormal")
        val threshold = policy.thresholdFor("ECG12", isClassification = true)

        return PredictionResult(
            group = "ecg",
            task = "ECG12",
            kind = "cls",
            labels = classes,
            probabilities = probs,
            predictedLabel = classes[probs.indices.maxBy { probs[it] }],
            units = emptyMap(),
            deferScore = deferScore,
            deferThreshold = threshold,
            deferred = policy.shouldDefer("ECG12", isClassification = true, deferScore, cov),
            coverage = cov,
            groupGate = groupGate,
            expertGate = GateDecision("expert_ecg (preview)", "ECG12", 0, listOf("ECG12"), listOf(true), floatArrayOf(2.5f)),
            latencyMs = 3.1,
            simulatedFallback = true,
        )
    }

    private fun channelMean(window: WindowTensor, channel: Int): Float? {
        var sum = 0.0
        var count = 0
        for (t in 0 until window.steps) {
            if (window.maskAt(t, channel) > 0.5f) {
                sum += window.valueAt(t, channel)
                count++
            }
        }
        return if (count > 0) (sum / count).toFloat() else null
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val max = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size) { exp((logits[it] - max).toDouble()).toFloat() }
        val sum = exps.sum().coerceAtLeast(1e-12f)
        return FloatArray(logits.size) { exps[it] / sum }
    }

    /** Matches `export_v2.py` line 156 selective score formula. */
    private fun clsDeferScore(probs: FloatArray, coverage: Float, lambdaCov: Float): Float {
        var ent = 0.0
        var maxP = 0f
        val logK = ln(probs.size.toDouble())
        for (p in probs) {
            val clamped = p.coerceIn(1e-12f, 1.0f)
            if (clamped > maxP) maxP = clamped
            ent -= clamped * ln(clamped.toDouble())
        }
        val normEnt = (ent / logK).toFloat()
        val covWeight = Math.pow(coverage.coerceIn(1e-4f, 1.0f).toDouble(), lambdaCov.toDouble()).toFloat()
        return (0.5f * maxP + 0.5f * (1f - normEnt)) * covWeight
    }
}
