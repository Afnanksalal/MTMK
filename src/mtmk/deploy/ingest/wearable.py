"""Consumer-wearable adapter: Health Connect / Fitbit / HealthKit style metrics -> slot windows.

``WearableAdapter("E4fit")`` is the default for weekly trends; ``"E2"`` and ``"E1"`` serve
state and sleep windows. A metric the profile cannot take (unknown name, unit mismatch, slot not
trained) is counted in ``unmapped`` and never reaches a slot, so the slot stays absent.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ... import binning, schema
from . import health_connect_map as hcm
from .base import SlotWindowAdapter
from .slots import Profile, profile

# Health Connect SleepSessionRecord.StageType ints and the names Fitbit / HealthKit use
_HC_STAGE_INT = {
    0: "unknown",
    1: "awake",
    2: "sleeping",
    3: "outofbed",
    4: "light",
    5: "deep",
    6: "rem",
    7: "awakeinbed",
}
_ASLEEP = frozenset(
    {"sleeping", "light", "deep", "rem", "asleep", "core", "asleepunspecified", "asleepcore", "asleepdeep", "asleeprem"}
)
# BodyTemperatureMeasurementLocation: armpit, finger, forehead, toe, wrist read skin; the rest read core
_HC_SKIN_SITES = frozenset({1, 2, 3, 7, 9, "armpit", "finger", "forehead", "toe", "wrist"})
_HC_CORE_SITES = frozenset({4, 5, 6, 8, 10, "mouth", "rectum", "temporal_artery", "ear", "vagina"})

_G = 9.80665


def parse_time(x: Any) -> tuple[float, float | None]:
    """(epoch seconds, UTC offset seconds when the value carries one). Naive ISO strings are UTC."""
    if isinstance(x, datetime):
        dt = x
    elif isinstance(x, (int, float, np.integer, np.floating)):
        v = float(x)
        return (v / 1000.0 if v > 1e11 else v), None
    else:
        dt = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    off = dt.utcoffset()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp(), (off.total_seconds() if off is not None else None)


def _offset_s(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    m = re.fullmatch(r"([+-])(\d{1,2}):?(\d{2})?", str(x).strip())
    if not m:
        return None
    sign = -1.0 if m.group(1) == "-" else 1.0
    return sign * (int(m.group(2)) * 3600 + int(m.group(3) or 0) * 60)


def _scalar(x: Any, *keys: str) -> float | None:
    """A number, or a Health Connect unit object like ``{"inCelsius": 36.4}`` / ``{"value": 97}``."""
    if isinstance(x, Mapping):
        for k in (*keys, "value"):
            if k in x:
                return _scalar(x[k])
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _temp_c(x: Any) -> float | None:
    if isinstance(x, Mapping) and "inFahrenheit" in x and "inCelsius" not in x and "celsius" not in x:
        f = _scalar(x["inFahrenheit"])
        return None if f is None else (f - 32.0) * 5.0 / 9.0
    return _scalar(x, "inCelsius", "celsius")


def _stage_name(stage: Any) -> str:
    if isinstance(stage, (int, np.integer)):
        return _HC_STAGE_INT.get(int(stage), "unknown")
    return re.sub(r"[^a-z]", "", str(stage).lower())


class WearableAdapter(SlotWindowAdapter):
    def __init__(
        self,
        task: str | Profile = "E4fit",
        *,
        tz_offset_s: float | None = None,
        skin_temp_baseline_c: float | None = None,
        **kw,
    ) -> None:
        prof = task if isinstance(task, Profile) else profile(task)
        super().__init__(prof, tz_offset_s=tz_offset_s, **kw)
        self.skin_temp_baseline_c = skin_temp_baseline_c
        self.unmapped: Counter[str] = Counter()
        self._tz_explicit = tz_offset_s is not None

    def reset(self) -> None:
        super().reset()
        self.unmapped = Counter()

    def resolve(self, name: str) -> hcm.Resolution:
        return hcm.resolve(name, self.profile, baseline_available=self.skin_temp_baseline_c is not None)

    def support(self) -> dict[str, hcm.SlotSupport]:
        return hcm.support_matrix(self.profile)

    # ------------------------------------------------------------------ one metric
    def _convert(self, r: hcm.Resolution, v: np.ndarray) -> np.ndarray:
        m = r.mapping
        assert m is not None
        out = np.asarray(v, dtype=np.float64) * m.scale + m.offset
        if r.needs_baseline:
            base = float(self.skin_temp_baseline_c)  # type: ignore[arg-type]
            out = out - base if m.absolute_temp else out + base
        return out

    def push_metric(self, name: str, t_s: float, value: float, *, t_end_s: float | None = None) -> bool:
        """One value of a named metric in its source unit. Interval metrics need ``t_end_s``;
        sleep takes a stage (name or Health Connect int) as ``value``."""
        r = self.resolve(name)
        if not r.ok:
            self.unmapped[name] += 1
            return False
        m = r.mapping
        assert m is not None and m.slot is not None
        if m.kind is hcm.Kind.POINT:
            return self.push_array(m.slot, [t_s], self._convert(r, np.array([value]))) == 1
        if t_end_s is None:
            raise ValueError(f"{name}: interval metric needs t_end_s")
        if m.kind is hcm.Kind.RATE_INTERVAL:
            return self.push_rate(m.slot, t_s, t_end_s, float(self._convert(r, np.array([value]))[0])) == 1
        if m.kind is hcm.Kind.ASLEEP_INTERVAL:
            return self.push_sleep(m.slot, t_s, t_end_s, _stage_name(value) in _ASLEEP) == 1
        raise ValueError(f"{name}: use push_accel for acceleration")

    def push_points(self, name: str, t_s, values) -> int:
        """Many point samples of one metric."""
        r = self.resolve(name)
        if not r.ok or r.mapping is None or r.mapping.kind is not hcm.Kind.POINT or r.mapping.slot is None:
            self.unmapped[name] += int(np.size(values)) or 1
            return 0
        return self.push_array(r.mapping.slot, t_s, self._convert(r, np.asarray(values, dtype=np.float64)))

    # ------------------------------------------------------------------ accelerometer
    def push_accel(self, t_s, xyz, unit: str = "g") -> int:
        """Raw 3-axis samples [N, 3] -> activity (ENMO, g) and movement_var (norm variance, g^2)."""
        scale = {"g": 1.0, "mg": 1e-3, "m/s2": 1.0 / _G, "ms2": 1.0 / _G}.get(unit)
        if scale is None:
            raise ValueError(f"unit must be g, mg or m/s2, got {unit!r}")
        acc = np.asarray(xyz, dtype=np.float64) * scale
        t = np.asarray(t_s, dtype=np.float64)
        if acc.ndim != 2 or acc.shape[1] != 3 or len(acc) != len(t):
            raise ValueError(f"accel needs [N, 3] samples for N timestamps, got {acc.shape} for {t.shape}")
        if self.profile.unit("activity") != "registry":  # steps_per_min / mims_per_min tasks take no g
            self.unmapped["Accelerometer"] += len(acc)
            return 0
        ok = np.isfinite(acc).all(axis=1) & np.isfinite(t)
        acc, t = acc[ok], t[ok]
        if len(acc) >= 10:
            binning.check_g(acc, schema.acc_g_bounds(), "accelerometer")  # wrong unit: fail loudly, not quietly
        n = self.push_array("activity", t, binning.enmo(acc))
        if "movement_var" in self.spec.slots:
            self.push_array("movement_var", t, np.linalg.norm(acc, axis=1))
        return n

    # ------------------------------------------------------------------ Health Connect JSON
    def push_health_connect(self, records: Iterable[Mapping[str, Any]]) -> int:
        """Health Connect records as dicts (``type`` plus the Kotlin field names). Returns kept samples."""
        kept = 0
        for rec in records:
            kind = str(rec.get("type") or rec.get("recordType") or "")
            if not kind:
                raise ValueError(f"Health Connect record without type: {sorted(rec)}")
            kept += self._hc_record(kind, rec)
        return kept

    def _note_tz(self, off: float | None) -> None:
        if off is not None and self.tz_offset_s is None and not self._tz_explicit:
            self.tz_offset_s = off

    def _time(self, x: Any, zone: Any = None) -> float:
        t, off = parse_time(x)
        self._note_tz(_offset_s(zone) if _offset_s(zone) is not None else off)
        return t

    def _hc_record(self, kind: str, rec: Mapping[str, Any]) -> int:
        r = self.resolve(kind)
        if not r.ok or r.mapping is None:
            self.unmapped[kind] += 1
            return 0
        m = r.mapping
        key = hcm.norm(m.source)
        zone = rec.get("zoneOffset") or rec.get("startZoneOffset")
        if m.kind is hcm.Kind.ASLEEP_INTERVAL:
            return self._hc_sleep(kind, rec, zone)
        if m.kind is hcm.Kind.RATE_INTERVAL:
            t0, t1 = self._time(rec["startTime"], zone), self._time(rec["endTime"])
            return int(self.push_metric(kind, t0, float(rec["count"]), t_end_s=t1))
        pts: list[tuple[float, float]] = []
        for tt, raw in self._hc_points(key, rec):
            if key.startswith("bodytemperature") and not self._skin_site(rec):
                self.unmapped[kind] += 1
                return 0
            v = _temp_c(raw) if key in ("bodytemperature", "skintemperature") else _scalar(raw)
            if v is not None:
                pts.append((self._time(tt, zone), v))
        if not pts:
            return 0
        t, v = zip(*pts)
        return self.push_points(kind, t, v)

    @staticmethod
    def _skin_site(rec: Mapping[str, Any]) -> bool:
        loc = rec.get("measurementLocation", rec.get("location"))
        return loc not in _HC_CORE_SITES

    @staticmethod
    def _hc_points(key: str, rec: Mapping[str, Any]):
        """(time, raw value) pairs for the point-in-time record types."""
        if key == "heartrate":
            if "samples" in rec:
                return [(s["time"], s["beatsPerMinute"]) for s in rec["samples"]]
            return [(rec["time"], rec["beatsPerMinute"])]
        if key == "stepscadence":
            if "samples" in rec:
                return [(s["time"], s["rate"]) for s in rec["samples"]]
            return [(rec["time"], rec["rate"])]
        if key == "skintemperature":
            return [(d["time"], d["delta"]) for d in rec.get("deltas", [])]
        field = {
            "heartratevariabilityrmssd": "heartRateVariabilityMillis",
            "oxygensaturation": "percentage",
            "respiratoryrate": "rate",
            "bodytemperature": "temperature",
        }.get(key)
        if field is None or field not in rec:
            raise ValueError(f"{key}: record has no {field or 'known'} field")
        return [(rec["time"], rec[field])]

    def _hc_sleep(self, kind: str, rec: Mapping[str, Any], zone: Any) -> int:
        stages = rec.get("stages") or [{"startTime": rec["startTime"], "endTime": rec["endTime"], "stage": "sleeping"}]
        n = 0
        for s in stages:
            n += int(
                self.push_metric(
                    kind, self._time(s["startTime"], zone), s.get("stage", "sleeping"), t_end_s=self._time(s["endTime"])
                )
            )
        return n
