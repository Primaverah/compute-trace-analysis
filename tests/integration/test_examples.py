"""Runs the scripts in ``examples/``."""

from __future__ import annotations

import pathlib
import runpy
import shutil

import polars as pl
import pytest
from typer import testing

import cta
from cta.cli import app as cli_app

_EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _run(script: str, out_dir: pathlib.Path) -> cta.Report:
    report = runpy.run_path(str(_EXAMPLES / script))["main"](out_dir)
    assert (out_dir / "plot.png").stat().st_size > 0
    assert isinstance(report, cta.Report)
    return report


def _metrics(report: cta.Report, aspect: str, column: str) -> dict[str, float]:
    summary = report.to_polars(aspect)
    return dict(zip(summary["metric"], summary[column], strict=True))


def test_script_example_shows_what_the_set_saves_and_costs(
    tmp_path: pathlib.Path,
) -> None:
    report = _run("python_script/compare_script.py", tmp_path)

    changes = report.to_polars("cpu", table="by_function").with_columns(
        pl.col("name").str.split(":").list.last()
    )
    delta = dict(zip(changes["name"], changes["delta"], strict=True))
    assert delta["count_known"] < 0 < delta["make_lookup"]


def test_gpt2_example_waits_equally_long_at_both_batch_sizes(
    tmp_path: pathlib.Path,
) -> None:
    report = _run("gpt2_batch_size/compare_batch_sizes.py", tmp_path)

    gpus_times_steps = 2 * 3
    for column, step_ms, wait_ms in (
        ("baseline", 317, 14),
        ("candidate", 95, 13),
    ):
        steps = _metrics(report, "latency", column)
        waits = _metrics(report, "overlap", column)
        assert steps["median_step_ms"] == pytest.approx(step_ms)
        assert waits["exposed_comm_ms"] == pytest.approx(
            wait_ms * gpus_times_steps
        )


def test_resnet_example_shows_layers_and_runs_from_its_manifest(
    tmp_path: pathlib.Path,
) -> None:
    report = _run("resnet50_precision/compare_precisions.py", tmp_path / "out")
    manifest = tmp_path / "compare.yaml"
    shutil.copy(_EXAMPLES / "resnet50_precision" / "compare.yaml", manifest)

    result = testing.CliRunner().invoke(
        cli_app.app,
        ["compare", "--manifest", str(manifest)],
        env={"COLUMNS": "200"},
    )

    layers = report.to_polars("layer_fusion", table="by_layer")
    saved = dict(zip(layers["name"], layers["delta"], strict=True))
    assert saved["layer4"] == pytest.approx(-0.39)
    assert saved["copies between layers"] == 0
    assert _metrics(report, "latency", "speedup")[
        "median_step_ms"
    ] == pytest.approx(1.92 / 0.61)
    assert result.exit_code == 0, result.output
    assert "FP32 vs FP16" in result.output


def test_chakra_goal_example_differs_only_in_who_sends_to_whom(
    tmp_path: pathlib.Path,
) -> None:
    report = _run("chakra_goal/compare_schedules.py", tmp_path)

    for ring in ("0123", "0213"):
        assert cta.verify_chakra_goal_equivalence(
            tmp_path / "chakra",
            tmp_path / f"ring_{ring}.goal",
            cache_dir=tmp_path / "cache",
        ).equivalent
    links = report.to_polars("traffic_matrix", table="links")
    used = {
        label: set(links.filter(pl.col(label) > 0)["link"])
        for label in ("Chakra", "GOAL ring 0-1-2-3", "GOAL ring 0-2-1-3")
    }
    assert used["Chakra"] == {"0->1", "1->2", "2->3", "3->0"}
    assert used["GOAL ring 0-1-2-3"] == used["Chakra"]
    assert used["GOAL ring 0-2-1-3"] == {"0->2", "2->1", "1->3", "3->0"}
