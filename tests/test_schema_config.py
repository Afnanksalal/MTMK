import pytest

from mtmk import config, schema


def test_four_heads_and_shapes():
    assert set(schema.heads()) == {"E1", "E1eeg", "E2", "E3", "E4"}
    shapes = {h: (schema.input_spec(h).steps, schema.input_spec(h).n_channels) for h in ("E1", "E2", "E3", "E4")}
    assert shapes == {"E1": (120, 8), "E2": (24, 7), "E3": (30, 1), "E4": (168, 6)}
    assert schema.input_spec("E1eeg").steps == 120


def test_thyroid_is_forbidden():
    assert "thyroid" in schema.forbidden_heads()
    with pytest.raises(schema.SchemaError):
        schema.input_spec("thyroid")


def test_every_slot_is_registered():
    for h in schema.heads():
        spec = schema.input_spec(h)
        for s in spec.slots:
            schema.channel_for_slot(spec, s)


def test_clip_to_range_sets_nan_and_keeps_inputs():
    v = [10.0, 400.0, 60.0]
    out = schema.clip_to_range("rhr", v)
    assert out[0] != out[0] and out[1] != out[1] and out[2] == 60.0
    assert v == [10.0, 400.0, 60.0]


def test_alt_units():
    assert schema.valid_range("activity", "mims_per_min") == (0.0, 200.0)
    with pytest.raises(schema.SchemaError):
        schema.valid_range("activity", "furlongs")


@pytest.mark.parametrize("name", config.task_names())
def test_every_task_config_loads(name):
    t = config.load(name)
    assert t.n_out >= 2 or t.kind == "reg"
    assert "full" in t.scenarios
    assert not set(t.train_scenarios) & {"stale", "quant"}


def test_unknown_task_raises():
    with pytest.raises(config.ConfigError):
        config.load("nope")
