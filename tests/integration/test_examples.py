"""Runs the scripts in ``examples/``."""

from __future__ import annotations

import pathlib
import runpy

import polars as pl

import cta

_EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _run(script: str, out_dir: pathlib.Path) -> cta.Report:
    report = runpy.run_path(str(_EXAMPLES / script))["main"](out_dir)
    assert (out_dir / "plot.png").stat().st_size > 0
    assert isinstance(report, cta.Report)
    return report


def test_script_example_shows_what_the_set_saves_and_costs(
    tmp_path: pathlib.Path,
) -> None:
    report = _run("python_script/compare_script.py", tmp_path)

    changes = report.to_polars("cpu", table="by_function").with_columns(
        pl.col("name").str.split(":").list.last()
    )
    delta = dict(zip(changes["name"], changes["delta"], strict=True))
    assert delta["count_known"] < 0 < delta["make_lookup"]
