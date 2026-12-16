"""Task configuration from configs/tasks.json, merged over the defaults and validated."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from functools import cache, lru_cache

from . import schema
from .paths import CONFIGS

KINDS = ("cls", "reg")
PROTOCOLS = ("cv", "holdout")
CHANNEL_SCENARIOS = ("chan75", "chan50", "chan25")
BASE_SCENARIOS = ("full", *CHANNEL_SCENARIOS, "block", "stale", "quant")
CCD2_SCENARIOS = ("mix", "heldout_mix", "flatline0", "clip", "stale_noise", "swap", "polarity")
TASK_KEYS = {
    "description",
    "title",
    "input",
    "kind",
    "classes",
    "datasets",
    "external",
    "window",
    "protocol",
    "scenarios",
    "train_scenarios",
    "scenario_params",
    "model",
    "train",
    "bootstrap",
    "named_keep",
    "units",
    "aggregate",
    "stratify_label",
}
AGGREGATES = ("none", "record")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Protocol:
    kind: str
    folds: int
    seeds: tuple[int, ...]
    inner_val_frac: float
    split_seed: int


@dataclass(frozen=True)
class ModelCfg:
    hidden: int
    levels: int
    kernel: int
    stem_stride: int
    dropout: float


@dataclass(frozen=True)
class TrainCfg:
    epochs: int
    batch: int
    lr: float
    weight_decay: float
    patience: int
    ccd_target_coverage: float


@dataclass(frozen=True)
class TaskConfig:
    name: str
    description: str
    input: str
    kind: str
    classes: tuple[str, ...]
    datasets: tuple[str, ...]
    external: tuple[str, ...]
    window: dict
    protocol: Protocol
    scenarios: tuple[str, ...]
    train_scenarios: tuple[str, ...]
    block_frac: float
    meta_draws: int
    model: ModelCfg
    train: TrainCfg
    bootstrap_resamples: int
    bootstrap_seed: int
    primary_resamples: int
    title: str = ""
    named_keep: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    aggregate: str = "none"
    stratify_label: bool = False

    @property
    def spec(self) -> schema.InputSpec:
        return schema.input_spec(self.input)

    @property
    def n_out(self) -> int:
        return len(self.classes) if self.kind == "cls" else self.spec.n_channels

    @property
    def label(self) -> str:
        """Short human title, falling back to the machine id."""
        return self.title or self.name


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@lru_cache(maxsize=1)
def _raw() -> dict:
    return json.loads((CONFIGS / "tasks.json").read_text())


def task_names() -> list[str]:
    return list(_raw()["tasks"])


@cache
def load(name: str) -> TaskConfig:
    raw = _raw()
    if name not in raw["tasks"]:
        raise ConfigError(f"unknown task {name!r}; known: {', '.join(raw['tasks'])}")
    t = raw["tasks"][name]
    unknown = set(t) - TASK_KEYS
    if unknown:
        raise ConfigError(f"{name}: unknown keys {sorted(unknown)}")
    m = _merge(raw["defaults"], t)
    if m["kind"] not in KINDS:
        raise ConfigError(f"{name}: kind must be one of {KINDS}")
    if m["kind"] == "cls" and len(m.get("classes", [])) < 2:
        raise ConfigError(f"{name}: classification needs >= 2 classes")
    p = m["protocol"]
    if p["kind"] not in PROTOCOLS:
        raise ConfigError(f"{name}: protocol must be one of {PROTOCOLS}")
    spec = schema.input_spec(m["input"])
    named = m.get("named_keep", {})
    for scen, keep in named.items():
        bad = set(keep) - set(spec.slots)
        if bad:
            raise ConfigError(f"{name}: named scenario {scen} keeps unknown slots {sorted(bad)}")
    allowed = set(BASE_SCENARIOS) | set(named)
    for key in ("scenarios", "train_scenarios"):
        bad = set(m[key]) - allowed
        if bad:
            raise ConfigError(f"{name}: unknown {key} {sorted(bad)}")
    if "full" not in m["scenarios"]:
        raise ConfigError(f"{name}: scenarios must include 'full'")
    if set(m["train_scenarios"]) & {"stale", "quant"}:
        raise ConfigError(f"{name}: stale and quant are test-only scenarios")
    if m.get("aggregate", "none") not in AGGREGATES:
        raise ConfigError(f"{name}: aggregate must be one of {AGGREGATES}")
    for slot, unit in m.get("units", {}).items():
        if slot not in spec.slots:
            raise ConfigError(f"{name}: units given for unknown slot {slot}")
        schema.valid_range(slot, unit)
    mc = ModelCfg(**m["model"])
    tc = TrainCfg(**m["train"])
    if not 0 < tc.ccd_target_coverage <= 1:
        raise ConfigError(f"{name}: ccd_target_coverage must be in (0, 1]")
    title = str(m.get("title") or "").strip()
    if not title:
        raise ConfigError(f"{name}: title is required (short human-readable name)")
    return TaskConfig(
        name=name,
        description=m["description"],
        title=title,
        input=m["input"],
        kind=m["kind"],
        classes=tuple(m.get("classes", ())),
        datasets=tuple(m["datasets"]),
        external=tuple(m.get("external", ())),
        window=dict(m.get("window", {})),
        protocol=Protocol(
            p["kind"], int(p.get("folds", 5)), tuple(p["seeds"]), float(p["inner_val_frac"]), int(p["split_seed"])
        ),
        scenarios=tuple(m["scenarios"]),
        train_scenarios=tuple(m["train_scenarios"]),
        block_frac=float(m["scenario_params"]["block_frac"]),
        meta_draws=int(m["scenario_params"]["meta_draws"]),
        model=mc,
        train=tc,
        bootstrap_resamples=int(m["bootstrap"]["resamples"]),
        bootstrap_seed=int(m["bootstrap"]["seed"]),
        primary_resamples=int(m["bootstrap"]["primary_resamples"]),
        named_keep={k: tuple(v) for k, v in named.items()},
        units=dict(m.get("units", {})),
        aggregate=m.get("aggregate", "none"),
        stratify_label=bool(m.get("stratify_label", False)),
    )


def task_label(name: str) -> str:
    """Human title for plots and docs; ``Name (E3)`` style when a title exists."""
    task = load(name)
    return f"{task.label} ({name})" if task.title else name


def primary_family_tasks() -> list[str]:
    """Tasks of the frozen CCD v1 primary family (Holm over these only). Tasks added later
    (E1multi, E2multi, E4fit) report the same test per task but never enter the family."""
    return list(_raw()["primary_family_tasks"])


def ccd2_settings() -> dict:
    """The frozen CCD v2 study settings (configs/tasks.json, key 'ccd2')."""
    return dict(_raw()["ccd2"])
