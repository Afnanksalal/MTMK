package com.mtmk.deploy.replay

import android.content.res.AssetManager
import com.mtmk.deploy.core.WindowTensor
import kotlinx.serialization.json.Json
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

/**
 * Loads bundled sample scenarios from `assets/replay/scenarios.json` so the app can run
 * full end-to-end MoE inference without requiring a paired wearable or Health Connect data.
 */
class ReplayRepository(
    private val json: Json = Json { ignoreUnknownKeys = true },
) {
    fun loadFromAssets(
        assets: AssetManager,
        assetPath: String = DEFAULT_ASSET_PATH,
    ): List<ReplayScenario> {
        val text = assets.open(assetPath).bufferedReader(Charsets.UTF_8).use { it.readText() }
        return parseCatalog(text)
    }

    fun parseCatalog(jsonText: String): List<ReplayScenario> {
        val catalog = json.decodeFromString<ReplayCatalogJson>(jsonText)
        return catalog.scenarios.map(::materializeScenario)
    }

    private fun materializeScenario(spec: ReplayScenarioJson): ReplayScenario {
        val windows = LinkedHashMap<String, WindowTensor>()
        val slotsMap = LinkedHashMap<String, List<String>>()

        for ((bufferKey, winSpec) in spec.windows) {
            windows[bufferKey] = materializeWindow(winSpec)
            slotsMap[bufferKey] = winSpec.slots
        }

        return ReplayScenario(
            id = spec.id,
            title = spec.title,
            subtitle = spec.subtitle,
            badge = spec.badge,
            description = spec.description,
            sleepHint = spec.sleepHint,
            stateHint = spec.stateHint,
            ecgAbnormal = spec.ecgAbnormal,
            windows = windows,
            slotsByBufferKey = slotsMap,
        )
    }

    private fun materializeWindow(spec: ReplayWindowSpecJson): WindowTensor {
        val steps = spec.steps
        val channels = spec.nChannels
        val values = FloatArray(steps * channels)
        val mask = FloatArray(steps * channels)

        if (spec.denseValues != null && spec.denseMask != null) {
            for (t in 0 until minOf(steps, spec.denseValues.size)) {
                val vRow = spec.denseValues[t]
                val mRow = spec.denseMask[t]
                for (c in 0 until minOf(channels, vRow.size)) {
                    val idx = t * channels + c
                    val obs = vRow[c].isFinite() && mRow.getOrElse(c) { 0f } > 0.5f
                    values[idx] = if (obs) vRow[c] else 0f
                    mask[idx] = if (obs) 1f else 0f
                }
            }
            return WindowTensor(spec.inputName, steps, channels, values, mask)
        }

        val ecg = spec.ecgPattern
        if (ecg != null) {
            synthesizeEcg(ecg, steps, channels, values, mask)
            return WindowTensor(spec.inputName, steps, channels, values, mask)
        }

        for (c in 0 until channels) {
            val slotName = spec.slots.getOrNull(c) ?: continue
            val ch = spec.channels[slotName] ?: continue
            val dropStartStep = (ch.dropoutStart * steps).toInt().coerceIn(0, steps)
            val dropEndStep = (ch.dropoutEnd * steps).toInt().coerceIn(dropStartStep, steps)
            val obsCutoff = (ch.observedFrac * steps).toInt().coerceIn(0, steps)

            for (t in 0 until steps) {
                val frac = if (steps > 1) t.toFloat() / (steps - 1).toFloat() else 0f
                val inBlockDropout = t in dropStartStep until dropEndStep
                // Deterministic strided subsampling when observedFrac < 1
                val keptByRate = if (ch.observedFrac >= 0.999f) {
                    true
                } else if (ch.observedFrac <= 0.001f) {
                    false
                } else {
                    val hash = ((t * 2654435761L + c * 97L) ushr 16) % 1000L
                    hash < (ch.observedFrac * 1000f).toLong() && t < maxOf(obsCutoff, steps / 2)
                }

                if (!inBlockDropout && keptByRate) {
                    val wave = sin(2.0 * PI * ch.cycles * frac + ch.phaseRad).toFloat()
                    val v = ch.baseline + ch.trend * frac + ch.amplitude * wave
                    val idx = t * channels + c
                    values[idx] = v
                    mask[idx] = 1f
                }
            }
        }

        return WindowTensor(spec.inputName, steps, channels, values, mask)
    }

    /**
     * Synthesizes a 100 Hz 12-lead ECG waveform (mV) with realistic P-QRS-T morphology.
     * Normal: regular sinus rhythm, narrow QRS, upright T.
     * Abnormal: irregular RR intervals, widened notched QRS, ST depression / inverted T in precordial leads.
     */
    private fun synthesizeEcg(
        pattern: ReplayEcgPatternJson,
        steps: Int,
        channels: Int,
        values: FloatArray,
        mask: FloatArray,
    ) {
        val fs = 100.0
        val basePeriodS = 60.0 / pattern.heartRateBpm.coerceIn(35f, 180f)
        val leadScales = floatArrayOf(0.8f, 1.15f, 0.45f, -0.9f, 0.35f, 0.8f, -0.55f, 0.25f, 0.85f, 1.25f, 1.1f, 0.9f)
        val validSteps = ((1f - pattern.dropoutTailFrac.coerceIn(0f, 0.95f)) * steps).toInt()

        for (t in 0 until validSteps) {
            val sec = t / fs
            // Slight RR irregularity when abnormal
            val periodS = if (pattern.abnormal) {
                basePeriodS * (1.0 + 0.16 * sin(sec * 1.9))
            } else {
                basePeriodS
            }
            val phase = ((sec % periodS) / periodS) // [0, 1)

            val pWave = if (pattern.abnormal) {
                // Absent/fibrillatory P waves
                0.03 * sin(2.0 * PI * 6.5 * sec)
            } else {
                0.14 * gaussian(phase, center = 0.16, sigma = 0.025)
            }
            val qWave = -0.15 * gaussian(phase, center = 0.27, sigma = 0.008)
            val rWave = if (pattern.abnormal) {
                1.05 * gaussian(phase, center = 0.30, sigma = 0.022) +
                    0.40 * gaussian(phase, center = 0.34, sigma = 0.018)
            } else {
                1.20 * gaussian(phase, center = 0.30, sigma = 0.010)
            }
            val sWave = -0.25 * gaussian(phase, center = 0.33, sigma = 0.010)
            val stShift = if (pattern.abnormal) {
                -0.18 * gaussian(phase, center = 0.42, sigma = 0.05)
            } else {
                0.0
            }
            val tWave = if (pattern.abnormal) {
                -0.28 * gaussian(phase, center = 0.56, sigma = 0.045)
            } else {
                0.30 * gaussian(phase, center = 0.56, sigma = 0.045)
            }
            val beatMv = (pWave + qWave + rWave + sWave + stShift + tWave).toFloat()

            for (c in 0 until channels) {
                if (c >= pattern.activeLeads) continue
                val scale = leadScales.getOrElse(c) { 1f }
                val idx = t * channels + c
                values[idx] = beatMv * scale
                mask[idx] = 1f
            }
        }
    }

    private fun gaussian(x: Double, center: Double, sigma: Double): Double {
        val d = (x - center) / sigma
        return exp(-0.5 * d * d)
    }

    companion object {
        const val DEFAULT_ASSET_PATH = "replay/scenarios.json"
    }
}
