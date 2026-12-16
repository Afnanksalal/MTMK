"""Figures are drawn from results JSON only: every figure renders from the committed results,
and a figure whose source is missing is skipped instead of drawn from partial numbers."""

import pytest

from mtmk import plots

pytest.importorskip("matplotlib")


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "OUT", tmp_path)
    return tmp_path


def test_every_figure_renders_from_committed_results(out):
    res = plots.render()
    assert set(res) == set(plots.FIGURES)
    for name, path in res.items():
        if name.startswith("v2_") and path is None:
            continue  # v2 figures are exercised with paired results in test_pipeline_v2
        assert path is not None, name
        assert (out / f"{name}.png").stat().st_size > 10_000


def test_missing_results_skip_the_figure(out, tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RESULTS", tmp_path / "no-results")
    for name in (
        "ccd1_primary_family",
        "ccd2_primary",
        "ccd2_real_faults",
        "pooling",
        "edge_export",
        "v2_edge_specs",
        "v2_edge_by_group",
        "v2_accuracy_by_group",
        "v2_int8_comparison",
    ):
        assert plots.render([name]) == {name: None}
    assert not list(out.glob("*.png"))


def test_scenario_order_is_canonical():
    assert plots._scenario_order(["stale", "full", "block", "chan50", "x"]) == ["full", "chan50", "block", "stale", "x"]
