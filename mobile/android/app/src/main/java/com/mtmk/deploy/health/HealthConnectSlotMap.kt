package com.mtmk.deploy.health

import kotlin.math.PI
import kotlin.math.sin

/**
 * Metric-name mapping table and deploy input profiles mapping Android Health Connect records
 * to MTMK canonical schema slots.
 *
 * SYNC WITH Python:
 *   - `src/mtmk/deploy/ingest/health_connect_map.py`
 *   - `src/mtmk/deploy/ingest/slots.py`
 *   - `configs/schema.json`
 *
 * Policy invariant (D37 / schema v2):
 *   - Every entry either maps to one canonical slot with explicit unit conversion
 *     (`slotValue = value * scale + offset`) or resolves as `Unsupported` with a reason.
 *   - Slots outside `TRAINED_SLOTS[task]` were never observed in training and are kept absent
 *     (mask = 0). Nothing is ever imputed.
 *   - Values outside the registered valid range in `configs/schema.json` become `Float.NaN`
 *     (mask = 0).
 */
object HealthConnectSlotMap {

    const val REGISTRY_UNIT = "registry"
    val CLOCK_SLOTS = setOf("tod_sin", "circadian")

    enum class MetricKind {
        POINT,           // instantaneous value -> mean per bin
        RATE_INTERVAL,   // total count over [t0, t1] -> spread pro rata over bins (steps/min)
        ASLEEP_INTERVAL, // sleep stage intervals over [t0, t1] -> hours asleep per bin (0..1 h/h)
        ACCEL,           // raw 3-axis accelerometer -> activity (ENMO, g) & movement_var (g^2)
        UNSUPPORTED,     // explicitly rejected with reason
    }

    data class MetricMap(
        val source: String,
        val slot: String?,
        val kind: MetricKind,
        val sourceUnit: String,
        val targetUnit: String = REGISTRY_UNIT,
        val scale: Double = 1.0,
        val offset: Double = 0.0,
        val family: String = "health_connect",
        val aliases: List<String> = emptyList(),
        val reason: String = "",
        val absoluteTemp: Boolean = false,
    )

    data class UnsupportedMetric(
        val source: String,
        val reason: String,
    )

    data class MetricResolution(
        val source: String,
        val mapping: MetricMap?,
        val unsupported: UnsupportedMetric? = null,
        val needsBaseline: Boolean = false,
    ) {
        val ok: Boolean get() = mapping != null
    }

    data class DeployProfile(
        val task: String,
        val inputName: String,
        val bufferKey: String,
        val steps: Int,
        val stepS: Double,
        val slots: List<String>,
        val units: Map<String, String>,
        val trainedSlots: Set<String>,
        /** SYNC WITH Python: configs/tasks.json window.context_bins (rows before T-context stay masked). */
        val contextBins: Int,
    ) {
        val channels: Int get() = slots.size
        fun unitFor(slot: String): String = units[slot] ?: REGISTRY_UNIT
    }

    data class ValidRange(val lo: Double, val hi: Double)

    // SYNC WITH Python: configs/schema.json -> registry
    private val REGISTRY_RANGES: Map<String, ValidRange> = mapOf(
        "rmssd" to ValidRange(5.0, 250.0),
        "sdnn" to ValidRange(5.0, 300.0),
        "rhr" to ValidRange(30.0, 200.0),
        "skin_temp" to ValidRange(28.0, 40.0),
        "spo2" to ValidRange(70.0, 100.0),
        "activity" to ValidRange(0.0, 8.0),
        "circadian" to ValidRange(0.0, 1.0),
        "sleep_duration" to ValidRange(0.0, 16.0),
        "movement_var" to ValidRange(0.0, 64.0),
        "resp_proxy" to ValidRange(4.0, 40.0),
        "tod_sin" to ValidRange(-1.0, 1.0),
    )

    // SYNC WITH Python: configs/schema.json -> registry[*].alt_units
    private val ALT_UNIT_RANGES: Map<Pair<String, String>, ValidRange> = mapOf(
        ("skin_temp" to "degC_rel") to ValidRange(-12.0, 8.0),
        ("activity" to "mims_per_min") to ValidRange(0.0, 200.0),
        ("activity" to "steps_per_min") to ValidRange(0.0, 250.0),
        ("sleep_duration" to "algo_hours") to ValidRange(0.0, 1.0),
        ("sleep_duration" to "fitbit_hours") to ValidRange(0.0, 1.0),
    )

    // SYNC WITH Python: src/mtmk/deploy/ingest/slots.py -> TRAINED_SLOTS & CONSUMER_TASKS
    val PROFILE_E1 = DeployProfile(
        task = "E1",
        inputName = "E1",
        bufferKey = "E1",
        steps = 120,
        stepS = 300.0,
        slots = listOf("rhr", "rmssd", "sdnn", "activity", "movement_var", "skin_temp", "resp_proxy", "tod_sin"),
        units = emptyMap(),
        trainedSlots = setOf("rhr", "rmssd", "sdnn", "activity", "movement_var", "resp_proxy", "tod_sin"),
        contextBins = 24,
    )

    val PROFILE_E2 = DeployProfile(
        task = "E2",
        inputName = "E2",
        bufferKey = "E2",
        steps = 24,
        stepS = 300.0,
        slots = listOf("rmssd", "rhr", "skin_temp", "spo2", "activity", "circadian", "sleep_duration"),
        units = emptyMap(),
        trainedSlots = setOf("rmssd", "rhr", "skin_temp", "activity"),
        contextBins = 3,
    )

    val PROFILE_E4FIT = DeployProfile(
        task = "E4fit",
        inputName = "E4",
        bufferKey = "E4fit",
        steps = 168,
        stepS = 3600.0,
        slots = listOf("rmssd", "rhr", "sleep_duration", "skin_temp", "circadian", "activity"),
        units = mapOf(
            "activity" to "steps_per_min",
            "sleep_duration" to "fitbit_hours",
            "skin_temp" to "degC_rel",
        ),
        trainedSlots = setOf("rmssd", "sleep_duration", "skin_temp", "circadian", "activity"),
        contextBins = 168,
    )

    val CONSUMER_PROFILES: List<DeployProfile> = listOf(PROFILE_E1, PROFILE_E2, PROFILE_E4FIT)

    // SYNC WITH Python: src/mtmk/deploy/ingest/health_connect_map.py -> MAPPED
    val MAPPED: List<MetricMap> = listOf(
        MetricMap(
            source = "HeartRate",
            slot = "rhr",
            kind = MetricKind.POINT,
            sourceUnit = "bpm",
            aliases = listOf("HeartRateRecord", "heart_rate", "hr", "bpm", "heartrate"),
            reason = "mean heart rate over the bin; not the daily resting value",
        ),
        MetricMap(
            source = "HeartRateVariabilityRmssd",
            slot = "rmssd",
            kind = MetricKind.POINT,
            sourceUnit = "ms",
            aliases = listOf("HeartRateVariabilityRmssdRecord", "hrv_rmssd", "rmssd", "hrv.rmssd"),
        ),
        MetricMap(
            source = "OxygenSaturation",
            slot = "spo2",
            kind = MetricKind.POINT,
            sourceUnit = "percent",
            aliases = listOf("OxygenSaturationRecord", "spo2", "oxygen_saturation"),
        ),
        MetricMap(
            source = "RespiratoryRate",
            slot = "resp_proxy",
            kind = MetricKind.POINT,
            sourceUnit = "brpm",
            aliases = listOf("RespiratoryRateRecord", "breathing_rate", "br", "respiration_rate"),
        ),
        MetricMap(
            source = "SkinTemperature",
            slot = "skin_temp",
            kind = MetricKind.POINT,
            sourceUnit = "degC delta from baseline",
            targetUnit = "degC_rel",
            aliases = listOf("SkinTemperatureRecord", "skin_temp_delta", "wrist_temperature_delta"),
            reason = "deviation from the wearer's baseline; absolute degC requires record.baseline",
            absoluteTemp = false,
        ),
        MetricMap(
            source = "BodyTemperature",
            slot = "skin_temp",
            kind = MetricKind.POINT,
            sourceUnit = "degC",
            targetUnit = REGISTRY_UNIT,
            aliases = listOf("BodyTemperatureRecord", "body_temperature", "skin_temperature", "temp_skin"),
            reason = "only skin sites (armpit, finger, forehead, toe, wrist)",
            absoluteTemp = true,
        ),
        MetricMap(
            source = "Steps",
            slot = "activity",
            kind = MetricKind.RATE_INTERVAL,
            sourceUnit = "count per interval",
            targetUnit = "steps_per_min",
            aliases = listOf("StepsRecord", "step_count"),
            reason = "steps per minute feeds E4fit; E1/E2 expect wrist acceleration in g",
        ),
        MetricMap(
            source = "StepsCadence",
            slot = "activity",
            kind = MetricKind.POINT,
            sourceUnit = "steps per minute",
            targetUnit = "steps_per_min",
            aliases = listOf("StepsCadenceRecord", "steps_per_min", "cadence"),
        ),
        MetricMap(
            source = "SleepSession",
            slot = "sleep_duration",
            kind = MetricKind.ASLEEP_INTERVAL,
            sourceUnit = "stage intervals",
            targetUnit = "fitbit_hours",
            aliases = listOf("SleepSessionRecord", "sleep", "sleep_stage", "sleep_log"),
            reason = "hours asleep per clock hour (0..1); whole session counts as asleep if stages absent",
        ),
        MetricMap(
            source = "Accelerometer",
            slot = "activity",
            kind = MetricKind.ACCEL,
            sourceUnit = "g per axis",
            targetUnit = REGISTRY_UNIT,
            family = "sensor",
            aliases = listOf("accel", "acceleration", "imu_acc", "accel_xyz"),
            reason = "mean ENMO (g) -> activity; variance of norm (g^2) -> movement_var",
        ),
    )

    // SYNC WITH Python: src/mtmk/deploy/ingest/health_connect_map.py -> UNSUPPORTED
    val UNSUPPORTED: List<MetricMap> = listOf(
        MetricMap(
            source = "RestingHeartRate",
            slot = null,
            kind = MetricKind.UNSUPPORTED,
            sourceUnit = "",
            aliases = listOf("RestingHeartRateRecord", "resting_heart_rate", "rhr_daily"),
            reason = "daily resting value; rhr is the mean HR of a 5-minute bin (E1/E2) or unobserved (E4fit)",
        ),
        MetricMap(
            source = "ActiveCaloriesBurned",
            slot = null,
            kind = MetricKind.UNSUPPORTED,
            sourceUnit = "",
            aliases = listOf("ActiveCaloriesBurnedRecord", "active_calories", "calories"),
            reason = "no registry slot and no trained model input",
        ),
        MetricMap(
            source = "ExerciseSession",
            slot = null,
            kind = MetricKind.UNSUPPORTED,
            sourceUnit = "",
            aliases = listOf("ExerciseSessionRecord", "exercise", "workout"),
            reason = "session label, not a physiological signal; activity needs steps or acceleration",
        ),
        MetricMap(
            source = "BloodPressure",
            slot = null,
            kind = MetricKind.UNSUPPORTED,
            sourceUnit = "",
            aliases = listOf("BloodPressureRecord", "blood_pressure"),
            reason = "no registry slot and no trained model input",
        ),
        MetricMap(
            source = "BloodGlucose",
            slot = null,
            kind = MetricKind.UNSUPPORTED,
            sourceUnit = "",
            aliases = listOf("BloodGlucoseRecord", "blood_glucose", "glucose"),
            reason = "no registry slot and no trained model input",
        ),
        MetricMap(
            source = "Electrocardiogram",
            slot = null,
            kind = MetricKind.UNSUPPORTED,
            sourceUnit = "",
            family = "healthkit",
            aliases = listOf("ecg", "ecg_waveform"),
            reason = "ECG waveforms go through ECG12 waveform contract, not slot metrics",
        ),
    )

    private val BY_SOURCE: Map<String, MetricMap> = buildMap {
        for (entry in MAPPED + UNSUPPORTED) {
            put(norm(entry.source), entry)
            for (alias in entry.aliases) {
                put(norm(alias), entry)
            }
        }
    }

    /** Case-, separator-, and `Record`-suffix-insensitive key matching Python `health_connect_map.norm`. */
    fun norm(name: String): String {
        var k = name.lowercase().replace(Regex("[^a-z0-9]"), "")
        for (prefix in listOf("hkquantitytypeidentifier", "hkcategorytypeidentifier", "hkcategorytype")) {
            if (k.startsWith(prefix)) {
                k = k.removePrefix(prefix)
                break
            }
        }
        return k.removeSuffix("record")
    }

    fun validRange(slot: String, unit: String = REGISTRY_UNIT): ValidRange {
        if (unit != REGISTRY_UNIT) {
            ALT_UNIT_RANGES[slot to unit]?.let { return it }
        }
        return REGISTRY_RANGES[slot]
            ?: throw IllegalArgumentException("Unknown canonical channel '$slot'")
    }

    /** Returns `Float.NaN` if `value` is non-finite or outside the registered range (never imputes). */
    fun clipToValidRange(slot: String, value: Double, unit: String = REGISTRY_UNIT): Float {
        if (!value.isFinite()) return Float.NaN
        val range = validRange(slot, unit)
        return if (value < range.lo || value > range.hi) Float.NaN else value.toFloat()
    }

    /**
     * Resolves a Health Connect record/metric name against a target [DeployProfile].
     * Mirrors `src/mtmk/deploy/ingest/health_connect_map.py:resolve`.
     */
    fun resolve(
        name: String,
        profile: DeployProfile,
        baselineAvailable: Boolean = false,
    ): MetricResolution {
        val m = BY_SOURCE[norm(name)]
            ?: return MetricResolution(name, null, UnsupportedMetric(name, "unknown metric"))
        val slot = m.slot
            ?: return MetricResolution(name, null, UnsupportedMetric(m.source, m.reason))
        if (slot !in profile.slots) {
            return MetricResolution(
                name,
                null,
                UnsupportedMetric(m.source, "$slot is not an input of ${profile.inputName}"),
            )
        }
        if (slot !in profile.trainedSlots) {
            return MetricResolution(
                name,
                null,
                UnsupportedMetric(m.source, "$slot was never observed in training of ${profile.task}"),
            )
        }
        val want = profile.unitFor(slot)
        if (m.targetUnit == want) {
            return MetricResolution(name, m)
        }
        if (slot == "skin_temp" && m.kind == MetricKind.POINT) {
            val wantRel = want == "degC_rel"
            if (m.absoluteTemp == wantRel) {
                return if (baselineAvailable) {
                    MetricResolution(name, m, needsBaseline = true)
                } else {
                    MetricResolution(
                        name,
                        null,
                        UnsupportedMetric(
                            m.source,
                            "${m.targetUnit} vs $want: needs skin_temp baseline (°C) to convert",
                        ),
                    )
                }
            }
        }
        return MetricResolution(
            name,
            null,
            UnsupportedMetric(m.source, "$slot: wearable value is ${m.targetUnit}, ${profile.task} expects $want"),
        )
    }

    /**
     * Local clock hour in `[0, 24)` matching `src/mtmk/deploy/ingest/slots.py:clock_hours`.
     * Training used hour start for hourly rows (`stepS >= 3600`) and bin centre for 5-min rows.
     */
    fun clockHour(binEpochSecondsLocal: Long, stepS: Double): Double {
        val off = if (stepS >= 3600.0) 0.0 else stepS / 2.0
        val mod = ((binEpochSecondsLocal.toDouble() + off) / 3600.0) % 24.0
        return if (mod < 0.0) mod + 24.0 else mod
    }

    fun todSin(clockHour: Double): Float = sin(2.0 * PI * clockHour / 24.0).toFloat()

    fun circadian(clockHour: Double): Float = ((1.0 + sin(2.0 * PI * clockHour / 24.0)) / 2.0).toFloat()
}
