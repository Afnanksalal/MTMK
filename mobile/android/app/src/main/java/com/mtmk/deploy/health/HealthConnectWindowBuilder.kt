package com.mtmk.deploy.health

import com.mtmk.deploy.core.WindowTensor
import java.time.Instant
import java.time.ZoneId
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin timestamped samples read from Health Connect (or synthetic tests),
 * decoupled from Android framework types so window binning is 100% JVM unit-testable.
 */
data class PointSample(
    val time: Instant,
    val value: Double,
)

data class IntervalCountSample(
    val startTime: Instant,
    val endTime: Instant,
    val count: Double,
)

data class SleepIntervalSample(
    val startTime: Instant,
    val endTime: Instant,
    val isAsleep: Boolean,
)

data class SkinTempSample(
    val time: Instant,
    val deltaCelsius: Double,
    val baselineCelsius: Double? = null,
) {
    val absoluteCelsius: Double?
        get() = baselineCelsius?.let { it + deltaCelsius }
}

data class HealthSamplesSnapshot(
    val fetchedAt: Instant,
    val heartRateBpm: List<PointSample> = emptyList(),
    val hrvRmssdMs: List<PointSample> = emptyList(),
    val steps: List<IntervalCountSample> = emptyList(),
    val spo2Percent: List<PointSample> = emptyList(),
    val skinTemp: List<SkinTempSample> = emptyList(),
    val sleepIntervals: List<SleepIntervalSample> = emptyList(),
    val respiratoryRateBrpm: List<PointSample> = emptyList(),
) {
    val totalSampleCount: Int
        get() = heartRateBpm.size + hrvRmssdMs.size + steps.size + spo2Percent.size +
            skinTemp.size + sleepIntervals.size + respiratoryRateBrpm.size

    fun channelCounts(): Map<String, Int> = linkedMapOf(
        "HeartRate -> rhr" to heartRateBpm.size,
        "HRV RMSSD -> rmssd" to hrvRmssdMs.size,
        "Steps -> activity (E4fit)" to steps.size,
        "SpO₂ -> spo2" to spo2Percent.size,
        "SkinTemp -> skin_temp" to skinTemp.size,
        "SleepSession -> sleep_duration" to sleepIntervals.size,
        "RespiratoryRate -> resp_proxy" to respiratoryRateBrpm.size,
    )
}

/**
 * Builds MTMK contract `(values, mask)` windows (`E1`, `E2`, `E4fit`) from a [HealthSamplesSnapshot].
 *
 * Enforces every schema & ingest rule:
 * - Only slots in `profile.trainedSlots` with matching units are populated.
 * - Out-of-range values are clipped to `NaN` (`mask = 0`), never imputed.
 * - Clock slots (`tod_sin`, `circadian`) are populated from local wall-clock time when `zoneId != null`.
 */
object HealthConnectWindowBuilder {

    fun buildConsumerWindows(
        snapshot: HealthSamplesSnapshot,
        zoneId: ZoneId? = ZoneId.systemDefault(),
        fallbackSkinTempBaselineC: Double? = null,
    ): Map<String, WindowTensor> {
        val out = LinkedHashMap<String, WindowTensor>()
        for (profile in HealthConnectSlotMap.CONSUMER_PROFILES) {
            val window = buildWindow(
                profile = profile,
                snapshot = snapshot,
                zoneId = zoneId,
                fallbackSkinTempBaselineC = fallbackSkinTempBaselineC,
            )
            // Only emit windows that contain at least one physiological observation (not clock-only)
            if (hasPhysiologicalObservations(window, profile)) {
                out[profile.bufferKey] = window
            }
        }
        return out
    }

    fun buildWindow(
        profile: HealthConnectSlotMap.DeployProfile,
        snapshot: HealthSamplesSnapshot,
        zoneId: ZoneId? = ZoneId.systemDefault(),
        fallbackSkinTempBaselineC: Double? = null,
    ): WindowTensor {
        val steps = profile.steps
        val channels = profile.channels
        val stepSec = profile.stepS.toLong()
        val endEpochSec = alignGridEnd(snapshot.fetchedAt.epochSecond, stepSec)
        val startEpochSec = endEpochSec - steps * stepSec

        val sums = DoubleArray(steps * channels)
        val counts = IntArray(steps * channels)
        val intervalAccum = DoubleArray(steps * channels)
        val intervalTouched = BooleanArray(steps * channels)

        fun slotIndex(slot: String): Int = profile.slots.indexOf(slot)

        fun accumulatePoints(metricName: String, samples: List<PointSample>) {
            val res = HealthConnectSlotMap.resolve(metricName, profile)
            val mapping = res.mapping ?: return
            val slot = mapping.slot ?: return
            val c = slotIndex(slot)
            if (c < 0) return
            for (s in samples) {
                val bin = binIndex(s.time.epochSecond, startEpochSec, stepSec, steps) ?: continue
                val converted = s.value * mapping.scale + mapping.offset
                val idx = bin * channels + c
                sums[idx] += converted
                counts[idx]++
            }
        }

        // 1. Point metrics: HR, RMSSD, SpO2, Respiratory Rate
        accumulatePoints("HeartRate", snapshot.heartRateBpm)
        accumulatePoints("HeartRateVariabilityRmssd", snapshot.hrvRmssdMs)
        accumulatePoints("OxygenSaturation", snapshot.spo2Percent)
        accumulatePoints("RespiratoryRate", snapshot.respiratoryRateBrpm)

        // 2. Skin temperature (relative degC_rel for E4fit; absolute degC for E2 when baseline present)
        val skinSlotIdx = slotIndex("skin_temp")
        if (skinSlotIdx >= 0 && "skin_temp" in profile.trainedSlots) {
            val wantUnit = profile.unitFor("skin_temp")
            for (sample in snapshot.skinTemp) {
                val bin = binIndex(sample.time.epochSecond, startEpochSec, stepSec, steps) ?: continue
                val value = when (wantUnit) {
                    "degC_rel" -> sample.deltaCelsius
                    HealthConnectSlotMap.REGISTRY_UNIT -> {
                        sample.absoluteCelsius ?: fallbackSkinTempBaselineC?.let { it + sample.deltaCelsius }
                    }
                    else -> null
                } ?: continue
                val idx = bin * channels + skinSlotIdx
                sums[idx] += value
                counts[idx]++
            }
        }

        // 3. Pro-rata rate interval: StepsRecord -> activity (steps_per_min for E4fit)
        val stepsRes = HealthConnectSlotMap.resolve("Steps", profile)
        if (stepsRes.ok && stepsRes.mapping?.slot == "activity") {
            val c = slotIndex("activity")
            if (c >= 0) {
                val binMinutes = profile.stepS / 60.0
                for (interval in snapshot.steps) {
                    val s0 = interval.startTime.epochSecond.toDouble()
                    val s1 = interval.endTime.epochSecond.toDouble()
                    val dur = s1 - s0
                    if (dur <= 0.0 || !interval.count.isFinite() || interval.count < 0.0) continue
                    spreadOverBins(startEpochSec, stepSec, steps, s0, s1) { bin, overlapSec ->
                        val frac = overlapSec / dur
                        val idx = bin * channels + c
                        intervalAccum[idx] += (interval.count * frac) / binMinutes
                        intervalTouched[idx] = true
                    }
                }
            }
        }

        // 4. Pro-rata asleep interval: SleepSessionRecord -> sleep_duration (fitbit_hours in 0..1 h/h)
        val sleepRes = HealthConnectSlotMap.resolve("SleepSession", profile)
        if (sleepRes.ok && sleepRes.mapping?.slot == "sleep_duration") {
            val c = slotIndex("sleep_duration")
            if (c >= 0) {
                for (seg in snapshot.sleepIntervals) {
                    if (!seg.isAsleep) continue
                    val s0 = seg.startTime.epochSecond.toDouble()
                    val s1 = seg.endTime.epochSecond.toDouble()
                    if (s1 <= s0) continue
                    spreadOverBins(startEpochSec, stepSec, steps, s0, s1) { bin, overlapSec ->
                        val idx = bin * channels + c
                        intervalAccum[idx] += overlapSec / 3600.0
                        intervalTouched[idx] = true
                    }
                }
            }
        }

        // Assemble final [steps, channels] values & mask arrays with schema range clipping
        val values = FloatArray(steps * channels)
        val mask = FloatArray(steps * channels)

        for (t in 0 until steps) {
            val binStartUtc = startEpochSec + t * stepSec
            for (c in 0 until channels) {
                val slot = profile.slots[c]
                val idx = t * channels + c
                val unit = profile.unitFor(slot)

                if (slot in HealthConnectSlotMap.CLOCK_SLOTS) {
                    if (zoneId != null && slot in profile.trainedSlots) {
                        val instant = Instant.ofEpochSecond(binStartUtc)
                        val offsetSec = zoneId.rules.getOffset(instant).totalSeconds.toLong()
                        val hour = HealthConnectSlotMap.clockHour(binStartUtc + offsetSec, profile.stepS)
                        val v = if (slot == "tod_sin") {
                            HealthConnectSlotMap.todSin(hour)
                        } else {
                            HealthConnectSlotMap.circadian(hour)
                        }
                        values[idx] = v
                        mask[idx] = 1.0f
                    }
                    continue
                }

                val raw: Double? = when {
                    counts[idx] > 0 -> sums[idx] / counts[idx].toDouble()
                    intervalTouched[idx] -> intervalAccum[idx]
                    else -> null
                }

                if (raw != null) {
                    val clipped = HealthConnectSlotMap.clipToValidRange(slot, raw, unit)
                    if (clipped.isFinite()) {
                        values[idx] = clipped
                        mask[idx] = 1.0f
                    }
                }
            }
        }

        return WindowTensor(
            inputName = profile.inputName,
            steps = steps,
            channels = channels,
            values = values,
            mask = mask,
        )
    }

    private fun hasPhysiologicalObservations(
        window: WindowTensor,
        profile: HealthConnectSlotMap.DeployProfile,
    ): Boolean {
        for (c in 0 until profile.channels) {
            if (profile.slots[c] in HealthConnectSlotMap.CLOCK_SLOTS) continue
            for (t in 0 until profile.steps) {
                if (window.maskAt(t, c) > 0.5f) return true
            }
        }
        return false
    }

    private fun alignGridEnd(epochSec: Long, stepSec: Long): Long =
        ((epochSec / stepSec) + 1L) * stepSec

    private fun binIndex(epochSec: Long, startEpochSec: Long, stepSec: Long, steps: Int): Int? {
        if (epochSec < startEpochSec) return null
        val bin = ((epochSec - startEpochSec) / stepSec).toInt()
        return if (bin in 0 until steps) bin else null
    }

    private inline fun spreadOverBins(
        startEpochSec: Long,
        stepSec: Long,
        steps: Int,
        intervalStartSec: Double,
        intervalEndSec: Double,
        onOverlap: (bin: Int, overlapSec: Double) -> Unit,
    ) {
        val gridStart = startEpochSec.toDouble()
        val gridEnd = (startEpochSec + steps * stepSec).toDouble()
        val clampedStart = max(intervalStartSec, gridStart)
        val clampedEnd = min(intervalEndSec, gridEnd)
        if (clampedEnd <= clampedStart) return

        val firstBin = max(0, floor((clampedStart - gridStart) / stepSec.toDouble()).toInt())
        val lastBin = min(steps - 1, floor((clampedEnd - gridStart - 1e-9) / stepSec.toDouble()).toInt())
        for (bin in firstBin..lastBin) {
            val b0 = gridStart + bin * stepSec.toDouble()
            val b1 = b0 + stepSec.toDouble()
            val overlap = min(clampedEnd, b1) - max(clampedStart, b0)
            if (overlap > 0.0) {
                onOverlap(bin, overlap)
            }
        }
    }
}
