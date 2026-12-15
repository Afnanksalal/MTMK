"""Metric-name tables: Health Connect, Fitbit, HealthKit and generic names -> registry slots.

Every entry either maps a source metric to one registry slot with an explicit unit conversion
(``slot_value = value * scale + offset``, expressed in ``target_unit``) or is ``Unsupported``
with a reason. A source name that appears nowhere resolves to ``Unsupported("unknown metric")``;
the model then sees that slot as absent (NaN, mask 0). Nothing is imputed.

``target_unit`` is the unit the converted value is in: ``"registry"`` (the unit in
``configs/schema.json``) or an alternate-unit key (``steps_per_min``, ``fitbit_hours``,
``degC_rel``). ``resolve`` matches it against the profile's unit for that slot; a mismatch is
Unsupported, except skin temperature, which converts between absolute and relative when the
caller supplies the wearer's baseline.

Units of the sources (what the numbers in the wire format mean):

=========================  ==========================  =========================================
Health Connect record      source unit                 slot and unit
=========================  ==========================  =========================================
HeartRateRecord            beatsPerMinute              rhr (bpm), mean heart rate over the bin
HeartRateVariabilityRmssd  milliseconds                rmssd (ms)
OxygenSaturationRecord     percent 0-100               spo2 (percent)
RespiratoryRateRecord      breaths per minute          resp_proxy (brpm)
BodyTemperatureRecord      Celsius (skin sites only)   skin_temp (degC) or degC_rel via baseline
SkinTemperatureRecord      Celsius delta from baseline skin_temp (degC_rel)
StepsRecord                count over [start, end]     activity (steps_per_min)
StepsCadenceRecord         steps per minute            activity (steps_per_min)
SleepSessionRecord         stages over [start, end]    sleep_duration (fitbit_hours, 0..1 h/h)
=========================  ==========================  =========================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from ... import schema
from .slots import CLOCK_SLOTS, REGISTRY_UNIT, Profile


class Kind(Enum):
    POINT = "point"  # instantaneous value, mean per bin
    RATE_INTERVAL = "rate_interval"  # total count over [t0, t1], spread pro rata over bins
    ASLEEP_INTERVAL = "asleep_interval"  # stage over [t0, t1], hours asleep per bin
    ACCEL = "accel"  # 3-axis acceleration -> activity (ENMO, g) and movement_var (g^2)
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class MetricMap:
    source: str  # canonical name, also the first alias
    slot: str | None
    kind: Kind
    unit: str  # unit of the source value, for the docs
    target_unit: str = REGISTRY_UNIT
    scale: float = 1.0
    offset: float = 0.0
    family: str = "generic"
    aliases: tuple[str, ...] = ()
    reason: str = ""  # why Unsupported, or a caveat for a mapped metric
    absolute_temp: bool = False  # skin_temp only: the value is absolute degC, not a delta


@dataclass(frozen=True)
class Unsupported:
    source: str
    reason: str


@dataclass(frozen=True)
class Resolution:
    source: str
    mapping: MetricMap | None  # set when the metric reaches a slot
    unsupported: Unsupported | None = None
    needs_baseline: bool = False  # skin temperature: convert with the wearer's baseline

    @property
    def ok(self) -> bool:
        return self.mapping is not None


def norm(name: str) -> str:
    """Case, separator and ``Record`` suffix insensitive key."""
    return re.sub(r"[^a-z0-9]", "", name.lower()).removesuffix("record")


def _m(source, slot, kind, unit, *aliases, family="generic", **kw) -> MetricMap:
    return MetricMap(source, slot, kind, unit, family=family, aliases=tuple(aliases), **kw)


def _u(source, reason, *aliases, family="generic") -> MetricMap:
    return MetricMap(source, None, Kind.UNSUPPORTED, "", family=family, aliases=tuple(aliases), reason=reason)


_DAILY = "daily aggregate with no intra-day timestamps; the model reads hourly or 5-minute bins"
_NO_SLOT = "no registry slot and no trained model input"

MAPPED: tuple[MetricMap, ...] = (
    # ---- heart rate -> rhr (mean HR over the bin; E1/E2 computed it from inter-beat intervals)
    _m(
        "HeartRate",
        "rhr",
        Kind.POINT,
        "bpm",
        "heart_rate",
        "hr",
        "bpm",
        "heartrate",
        "activities-heart-intraday",
        "fitbit.heart_rate",
        family="health_connect",
        reason="mean heart rate over the bin; not the daily resting value",
    ),
    _m("HKQuantityTypeIdentifierHeartRate", "rhr", Kind.POINT, "bpm", family="healthkit"),
    # ---- HRV
    _m(
        "HeartRateVariabilityRmssd",
        "rmssd",
        Kind.POINT,
        "ms",
        "hrv_rmssd",
        "rmssd",
        "hrv.rmssd",
        "fitbit.hrv.rmssd",
        "Heart Rate Variability Details",
        "hrv_details",
        family="health_connect",
    ),
    _m(
        "HeartRateVariabilitySDNN",
        "sdnn",
        Kind.POINT,
        "ms",
        "sdnn",
        "hrv_sdnn",
        "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
        family="healthkit",
        reason="Health Connect has no SDNN record; HealthKit and some vendors do",
    ),
    # ---- oxygen saturation
    _m(
        "OxygenSaturation",
        "spo2",
        Kind.POINT,
        "percent",
        "spo2",
        "oxygen_saturation",
        "fitbit.spo2",
        family="health_connect",
    ),
    _m("HKQuantityTypeIdentifierOxygenSaturation", "spo2", Kind.POINT, "fraction 0-1", scale=100.0, family="healthkit"),
    # ---- respiration
    _m(
        "RespiratoryRate",
        "resp_proxy",
        Kind.POINT,
        "brpm",
        "breathing_rate",
        "br",
        "respiration_rate",
        "fitbit.breathing_rate",
        "breathingRate",
        family="health_connect",
    ),
    # ---- skin temperature
    _m(
        "SkinTemperature",
        "skin_temp",
        Kind.POINT,
        "degC delta from baseline",
        "skin_temp_delta",
        "nightlyRelative",
        "temp_skin_relative",
        "wrist_temperature_delta",
        "temperature",
        target_unit="degC_rel",
        family="health_connect",
        reason="deviation from the wearer's baseline; 'temperature' is the LifeSnaps/Fitbit hourly export column",
    ),
    _m(
        "BodyTemperature",
        "skin_temp",
        Kind.POINT,
        "degC",
        "body_temperature",
        "skin_temperature_c",
        "temp_skin",
        absolute_temp=True,
        family="health_connect",
        reason="only skin sites (armpit, finger, forehead, toe, wrist); core sites are rejected by the parser",
    ),
    _m(
        "BodyTemperatureFahrenheit",
        "skin_temp",
        Kind.POINT,
        "degF",
        "body_temperature_f",
        "skin_temperature_f",
        scale=5.0 / 9.0,
        offset=-160.0 / 9.0,
        absolute_temp=True,
        family="generic",
    ),
    _m(
        "HKQuantityTypeIdentifierAppleSleepingWristTemperature",
        "skin_temp",
        Kind.POINT,
        "degC",
        absolute_temp=True,
        family="healthkit",
    ),
    # ---- steps -> activity (steps per minute, the E4fit unit; not g, not MIMS)
    _m(
        "Steps",
        "activity",
        Kind.RATE_INTERVAL,
        "count per interval",
        "step_count",
        "fitbit.steps",
        "activities-steps-intraday",
        target_unit="steps_per_min",
        family="health_connect",
    ),
    _m(
        "HKQuantityTypeIdentifierStepCount",
        "activity",
        Kind.RATE_INTERVAL,
        "count per interval",
        target_unit="steps_per_min",
        family="healthkit",
    ),
    _m(
        "StepsCadence",
        "activity",
        Kind.POINT,
        "steps per minute",
        "steps_per_min",
        "cadence",
        target_unit="steps_per_min",
        family="health_connect",
    ),
    # ---- sleep -> hours asleep inside the bin (fitbit_hours)
    _m(
        "SleepSession",
        "sleep_duration",
        Kind.ASLEEP_INTERVAL,
        "stage intervals",
        "sleep",
        "sleep_stage",
        "sleep_log",
        "fitbit.sleep",
        "HKCategoryTypeIdentifierSleepAnalysis",
        "SleepAnalysis",
        target_unit="fitbit_hours",
        family="health_connect",
        reason="never a PSG label; whole session counts as asleep when it carries no stages",
    ),
    # ---- raw accelerometer (sensor stream, not a Health Connect record)
    _m(
        "Accelerometer",
        "activity",
        Kind.ACCEL,
        "g, mg or m/s^2 per axis",
        "accel",
        "acceleration",
        "imu_acc",
        "accel_xyz",
        family="sensor",
        reason="mean ENMO (g) -> activity; variance of the norm (g^2) -> movement_var",
    ),
)

UNSUPPORTED: tuple[MetricMap, ...] = (
    _u(
        "RestingHeartRate",
        "daily resting value; rhr is the mean HR of a 5-minute bin (E1/E2) or unobserved (E4fit)",
        "resting_heart_rate",
        "restingHeartRate",
        "rhr_daily",
        "HKQuantityTypeIdentifierRestingHeartRate",
        "activities-heart-resting",
        family="health_connect",
    ),
    _u("DailyRmssd", _DAILY, "dailyRmssd", "deepRmssd", "hrv_daily", family="fitbit"),
    _u(
        "MinutesAsleep",
        _DAILY,
        "minutesAsleep",
        "timeInBed",
        "sleep_efficiency",
        "sleep_score",
        "sleepScore",
        family="fitbit",
    ),
    _u(
        "ActiveCaloriesBurned",
        _NO_SLOT,
        "active_calories",
        "calories",
        "caloriesOut",
        "calories_out",
        family="health_connect",
    ),
    _u("TotalCaloriesBurned", _NO_SLOT, "total_calories", family="health_connect"),
    _u("BasalMetabolicRate", _NO_SLOT, "bmr", family="health_connect"),
    _u("Distance", _NO_SLOT, "distance_m", "distance_km", family="health_connect"),
    _u("ElevationGained", _NO_SLOT, "elevation", family="health_connect"),
    _u("FloorsClimbed", _NO_SLOT, "floors", family="health_connect"),
    _u("Speed", _NO_SLOT, "speed_mps", family="health_connect"),
    _u("Power", _NO_SLOT, family="health_connect"),
    _u("Vo2Max", _NO_SLOT, "vo2max", "cardio_fitness_score", family="health_connect"),
    _u("CyclingPedalingCadence", _NO_SLOT, family="health_connect"),
    _u("WheelchairPushes", _NO_SLOT, family="health_connect"),
    _u(
        "ExerciseSession",
        "session label, not a physiological signal; activity needs steps or acceleration",
        "exercise",
        "workout",
        "active_zone_minutes",
        "azm",
        family="health_connect",
    ),
    _u("Weight", _NO_SLOT, "body_weight", family="health_connect"),
    _u("Height", _NO_SLOT, family="health_connect"),
    _u("BodyFat", _NO_SLOT, "body_fat_percentage", family="health_connect"),
    _u("LeanBodyMass", _NO_SLOT, family="health_connect"),
    _u("BoneMass", _NO_SLOT, family="health_connect"),
    _u("BodyWaterMass", _NO_SLOT, family="health_connect"),
    _u("BloodPressure", _NO_SLOT, "blood_pressure", family="health_connect"),
    _u("BloodGlucose", _NO_SLOT, "blood_glucose", "glucose", family="health_connect"),
    _u("Hydration", _NO_SLOT, family="health_connect"),
    _u("Nutrition", _NO_SLOT, family="health_connect"),
    _u(
        "MenstruationFlow",
        _NO_SLOT,
        "menstruation",
        "cervical_mucus",
        "ovulation_test",
        "sexual_activity",
        family="health_connect",
    ),
    _u(
        "StressScore",
        "vendor score, not a registry signal; the model predicts stress, it does not take it as input",
        "stress_score",
        "readiness",
        family="fitbit",
    ),
    _u(
        "Electrocardiogram",
        "wearable single-lead ECG waveforms go through EcgFileAdapter, not slot metrics",
        "ecg",
        "ecg_waveform",
        family="healthkit",
    ),
    _u(
        "Eeg",
        "no consumer source for EEG band powers or EMG",
        "eeg",
        "emg",
        "eeg_delta",
        "eeg_theta",
        "eeg_alpha",
        "eeg_sigma",
        "eeg_beta",
        "emg_log",
        family="generic",
    ),
    _u(
        "TimeZone",
        "pass tz_offset_s to the adapter; tod_sin and circadian are derived from it",
        "tz",
        "timezone",
        "tod_sin",
        "circadian",
        family="generic",
    ),
)

ALL_MAPS: tuple[MetricMap, ...] = MAPPED + UNSUPPORTED


def _index() -> dict[str, MetricMap]:
    out: dict[str, MetricMap] = {}
    for m in ALL_MAPS:
        for name in (m.source, *m.aliases):
            k = norm(name)
            if k in out and out[k] is not m:
                raise schema.SchemaError(f"metric name {name!r} is mapped twice ({out[k].source}, {m.source})")
            out[k] = m
    return out


BY_SOURCE: dict[str, MetricMap] = _index()


def _check_tables() -> None:
    for m in MAPPED:
        if m.slot is None:
            raise schema.SchemaError(f"{m.source}: mapped entry without a slot")
        ch = schema.channel(m.slot)
        if m.target_unit != REGISTRY_UNIT and m.target_unit not in ch.alt_units:
            raise schema.SchemaError(f"{m.source}: unit {m.target_unit!r} not registered for {m.slot}")
    for m in UNSUPPORTED:
        if not m.reason:
            raise schema.SchemaError(f"{m.source}: Unsupported entry needs a reason")


_check_tables()


def resolve(name: str, profile: Profile, *, baseline_available: bool = False) -> Resolution:
    """Map a source metric name to a slot for this profile, or say why it does not."""
    m = BY_SOURCE.get(norm(name))
    if m is None:
        return Resolution(name, None, Unsupported(name, "unknown metric"))
    if m.slot is None:
        return Resolution(name, None, Unsupported(m.source, m.reason))
    slot = m.slot
    if slot not in profile.spec.slots:
        return Resolution(name, None, Unsupported(m.source, f"{slot} is not an input of {profile.input_name}"))
    if slot not in profile.trained:
        return Resolution(name, None, Unsupported(m.source, f"{slot} was never observed in training of {profile.task}"))
    want = profile.unit(slot)
    if m.target_unit == want:
        return Resolution(name, m)
    if slot == "skin_temp" and m.kind is Kind.POINT:
        want_rel = want == "degC_rel"
        if m.absolute_temp == want_rel:  # absolute source for a relative task, or the reverse
            if baseline_available:
                return Resolution(name, m, needs_baseline=True)
            return Resolution(
                name, None, Unsupported(m.source, f"{m.target_unit} vs {want}: needs skin_temp_baseline_c to convert")
            )
    return Resolution(
        name,
        None,
        Unsupported(m.source, f"{slot}: wearable value is {m.target_unit}, {profile.task} expects {want}"),
    )


@dataclass(frozen=True)
class SlotSupport:
    slot: str
    status: str  # "mapped" | "derived" | "ecg_file" | "unsupported"
    via: tuple[str, ...] = ()
    reason: str = ""


def support_matrix(profile: Profile) -> dict[str, SlotSupport]:
    """One entry per slot of the profile's input: a real source, a derivation, or Unsupported."""
    out: dict[str, SlotSupport] = {}
    for slot in profile.spec.slots:
        out[slot] = _support(profile, slot)
    return out


def _support(profile: Profile, slot: str) -> SlotSupport:
    spec = profile.spec
    if spec.fs is not None:
        return SlotSupport(slot, "ecg_file", ("EcgFileAdapter",))
    if slot not in profile.trained:
        return SlotSupport(slot, "unsupported", reason=f"never observed in training of {profile.task}; kept absent")
    if slot in CLOCK_SLOTS:
        return SlotSupport(slot, "derived", ("tz_offset_s",), "local clock of the bin; absent without tz_offset_s")
    if slot == "movement_var":
        return SlotSupport(slot, "derived", ("Accelerometer",), "variance of the acceleration norm (g^2)")
    via: list[str] = []
    mismatch: list[str] = []
    for m in MAPPED:
        if m.slot != slot:
            continue
        r = resolve(m.source, profile, baseline_available=True)
        if r.ok:
            via.append(m.source)
        elif r.unsupported is not None:
            mismatch.append(r.unsupported.reason)
    if via:
        return SlotSupport(slot, "mapped", tuple(via))
    if mismatch:
        return SlotSupport(slot, "unsupported", reason=mismatch[0])
    return SlotSupport(slot, "unsupported", reason="no consumer-wearable source (EEG/EMG need a lab recorder)")
