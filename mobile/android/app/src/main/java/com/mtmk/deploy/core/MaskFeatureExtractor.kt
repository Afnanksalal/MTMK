package com.mtmk.deploy.core

import kotlin.math.max

/**
 * Float32 Kotlin counterpart of Python `mtmk.deploy.features` and `mtmk.moe.features`.
 *
 * SYNC WITH Python:
 *   - `src/mtmk/deploy/features.py`
 *   - `src/mtmk/moe/features.py`
 *   - Golden fixtures (when exported): `tests/fixtures/deploy_features.json`
 *
 * Router features depend strictly on the observation mask (never raw sensor values),
 * so tiny gates route on sensor presence and coverage rather than physiological values.
 */
object MaskFeatureExtractor {

    const val SUMMARY_DIM = 4

    /**
     * Maps a single-window `[steps, channels]` observation mask (row-major FloatArray) to 4 floats:
     *   `[coverage, step_coverage, channel_presence, tail_coverage]`
     *
     * Matches Python:
     * ```python
     * m = (np.asarray(M, np.float32) > 0.5).astype(np.float32)
     * tail = m[:, -max(1, m.shape[1] // 4) :]
     * return np.stack((m.mean((1, 2)), m.max(2).mean(1), m.max(1).mean(1), tail.mean((1, 2))), axis=1)
     * ```
     */
    fun coverageSummary(mask: FloatArray, steps: Int, channels: Int): FloatArray {
        require(steps > 0 && channels > 0) { "Invalid mask shape [$steps, $channels]" }
        require(mask.size == steps * channels) {
            "Mask length ${mask.size} does not match [$steps, $channels]"
        }

        val tailLen = max(1, steps / 4)
        val tailStart = steps - tailLen

        var totalObs = 0
        var stepsWithAnyObs = 0
        val channelSeen = BooleanArray(channels)
        var tailObs = 0

        for (t in 0 until steps) {
            val rowOffset = t * channels
            var rowAny = false
            for (c in 0 until channels) {
                if (mask[rowOffset + c] > 0.5f) {
                    totalObs++
                    rowAny = true
                    channelSeen[c] = true
                    if (t >= tailStart) {
                        tailObs++
                    }
                }
            }
            if (rowAny) {
                stepsWithAnyObs++
            }
        }

        var channelsWithAnyObs = 0
        for (seen in channelSeen) {
            if (seen) channelsWithAnyObs++
        }

        val totalCells = (steps * channels).toFloat()
        val tailCells = (tailLen * channels).toFloat()

        return floatArrayOf(
            totalObs.toFloat() / totalCells,
            stepsWithAnyObs.toFloat() / steps.toFloat(),
            channelsWithAnyObs.toFloat() / channels.toFloat(),
            tailObs.toFloat() / tailCells,
        )
    }

    /**
     * Per-channel observed fraction over time: `(mask > 0.5).mean(axis=0)` -> `[channels]`.
     */
    fun channelCoverage(mask: FloatArray, steps: Int, channels: Int): FloatArray {
        require(steps > 0 && channels > 0) { "Invalid mask shape [$steps, $channels]" }
        require(mask.size == steps * channels) {
            "Mask length ${mask.size} does not match [$steps, $channels]"
        }
        val counts = IntArray(channels)
        for (t in 0 until steps) {
            val rowOffset = t * channels
            for (c in 0 until channels) {
                if (mask[rowOffset + c] > 0.5f) {
                    counts[c]++
                }
            }
        }
        val denom = steps.toFloat()
        return FloatArray(channels) { c -> counts[c].toFloat() / denom }
    }

    /**
     * Group-router feature vector of length `inputOrder.size * (SUMMARY_DIM + 1)`.
     *
     * For each name in `inputOrder`:
     *   - emits `coverageSummary(mask)` (4 floats) if `name != null && name in inputsByName`, else 4 zeros
     * Followed by modality presence flags (1.0f if present, 0.0f if absent or null).
     *
     * Note: `manifest.json["input_order"]` contains `null` placeholders for unshipped research
     * inputs (e.g. `["E1", "E1eeg", "E2", "E4", "ECG12", null, null]`) to keep the 35-float width.
     */
    fun groupFeatures(
        inputsByName: Map<String, WindowTensor>,
        inputOrder: List<String?> = DEFAULT_SHIP_INPUT_ORDER,
    ): FloatArray {
        require(inputsByName.isNotEmpty()) { "no inputs given" }
        val out = FloatArray(inputOrder.size * (SUMMARY_DIM + 1))
        var cursor = 0

        for (name in inputOrder) {
            val window = if (name != null) inputsByName[name] else null
            if (window != null) {
                val summary = coverageSummary(window.mask, window.steps, window.channels)
                System.arraycopy(summary, 0, out, cursor, SUMMARY_DIM)
            }
            cursor += SUMMARY_DIM
        }

        for (name in inputOrder) {
            out[cursor++] = if (name != null && name in inputsByName) 1.0f else 0.0f
        }

        return out
    }

    /**
     * Expert-router feature vector for `spec`:
     *   - for each `inputName` in `spec.inputs`:
     *       `coverageSummary` (4) + `channelCoverage` (`channelCounts[inputName]`), or zeros if absent
     *   - modality flags (`spec.inputs.size`)
     *   - task request one-hot (`spec.tasks.size`, all zeros for free routing)
     */
    fun expertFeatures(
        spec: GroupSpec,
        inputsByName: Map<String, WindowTensor>,
        channelCounts: Map<String, Int>,
        requestedTask: String? = null,
    ): FloatArray {
        require(inputsByName.isNotEmpty()) { "no inputs given" }
        val dim = expertFeatureDim(spec, channelCounts)
        val out = FloatArray(dim)
        var cursor = 0

        for (inputName in spec.inputs) {
            val nChannels = channelCounts[inputName]
                ?: throw IllegalArgumentException("Missing channel count for input '$inputName'")
            val window = inputsByName[inputName]
            if (window != null) {
                require(window.channels == nChannels) {
                    "$inputName: expected $nChannels channels, got ${window.channels}"
                }
                val summary = coverageSummary(window.mask, window.steps, window.channels)
                val perChannel = channelCoverage(window.mask, window.steps, window.channels)
                System.arraycopy(summary, 0, out, cursor, SUMMARY_DIM)
                cursor += SUMMARY_DIM
                System.arraycopy(perChannel, 0, out, cursor, nChannels)
                cursor += nChannels
            } else {
                cursor += SUMMARY_DIM + nChannels
            }
        }

        for (inputName in spec.inputs) {
            out[cursor++] = if (inputName in inputsByName) 1.0f else 0.0f
        }

        if (requestedTask != null) {
            val idx = spec.tasks.indexOf(requestedTask)
            require(idx >= 0) { "Requested task '$requestedTask' is not in group '${spec.name}' (${spec.tasks})" }
            out[cursor + idx] = 1.0f
        }

        return out
    }

    fun groupFeatureDim(inputOrder: List<String?> = DEFAULT_SHIP_INPUT_ORDER): Int =
        inputOrder.size * (SUMMARY_DIM + 1)

    fun expertFeatureDim(spec: GroupSpec, channelCounts: Map<String, Int>): Int {
        var total = 0
        for (inputName in spec.inputs) {
            val c = channelCounts[inputName]
                ?: throw IllegalArgumentException("Missing channel count for input '$inputName'")
            total += SUMMARY_DIM + c + 1
        }
        return total + spec.tasks.size
    }
}
