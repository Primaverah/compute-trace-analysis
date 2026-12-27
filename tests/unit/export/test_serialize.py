"""Tests for strict JSON report output."""

from __future__ import annotations

import math
import pathlib
from typing import Any

import numpy as np
import orjson
import polars as pl

from cta import models
from cta.analysis import stats
from cta.export import serialize


def test_constant_trials_export_null_effect_size(
    tmp_path: pathlib.Path,
) -> None:
    labels = ["baseline", "candidate"]
    summary = stats.compare_scalar_metrics(
        [("steps", "count", True)],
        labels,
        [{"steps": [1.0, 1.0]}, {"steps": [2.0, 2.0]}],
    )
    report = models.Report(
        mode="pair",
        groups=(
            models.TrialGroup("a", labels[0], ()),
            models.TrialGroup("b", labels[1], ()),
        ),
        aspects={"steps": models.AspectResult("steps", "Steps", summary)},
    )
    paths = serialize.write_json(report, tmp_path)
    exported = orjson.loads(paths["json"].read_bytes())
    row = exported["aspects"]["steps"][0]
    assert row["cohens_d"] is None
    assert row["delta_pct"] == 100.0
    assert row["significant"] is True
    assert math.isinf(summary["cohens_d"][0])


def test_nonfinite_details_and_scalars_leave_the_report_intact() -> None:
    detail = pl.DataFrame(
        {"samples": [[math.inf, -math.inf, math.nan, 0.0]], "label": ["NaN"]}
    )
    scalars = {"base": {"missing": math.nan, "valid": -2.5}}
    aspect = models.AspectResult(
        "timing", "Timing", pl.DataFrame(), {"events": detail}, scalars
    )
    report = models.Report(
        mode="single",
        groups=(models.TrialGroup("g0", "base", ()),),
        aspects={"timing": aspect},
    )
    exported = orjson.loads(serialize.report_to_json(report))
    assert exported["details"]["timing"]["events"] == [
        {"samples": [None, None, None, 0.0], "label": "NaN"}
    ]
    assert exported["scalars"]["timing"]["base"] == {
        "missing": None,
        "valid": -2.5,
    }
    assert math.isnan(scalars["base"]["missing"])


def test_failed_gates_are_exported_as_messages_and_with_every_field() -> None:
    numbers: dict[str, Any] = {
        "cost_per_gpu_hour": np.float32(2.5),
        "gpus": np.int64(64),
        "hours_per_month": np.int64(720),
    }
    violation = models.GateViolation(
        metric="mean_step_ms",
        aspect="latency",
        observed_pct=8.0,
        threshold_pct=5.0,
        message="Gate failed",
        candidate="slow",
        lower_is_better=True,
        cost=models.CostEstimate(9_216.0, 8.0, models.CostInputs(**numbers)),
        cost_message="Estimated cost",
    )
    report = models.Report(
        mode="pair", groups=(), aspects={}, violations=[violation]
    )
    exported = orjson.loads(serialize.report_to_json(report))
    assert exported["violations"] == ["Gate failed"]
    assert exported["gate_violations"] == [
        {
            "metric": "mean_step_ms",
            "aspect": "latency",
            "observed_pct": 8.0,
            "threshold_pct": 5.0,
            "message": "Gate failed",
            "candidate": "slow",
            "lower_is_better": True,
            "p_value": None,
            "cost": {
                "monthly_cost": 9_216.0,
                "extra_time_pct": 8.0,
                "inputs": {
                    "cost_per_gpu_hour": 2.5,
                    "gpus": 64,
                    "hours_per_month": 720.0,
                    "currency": "$",
                },
            },
            "cost_message": "Estimated cost",
        }
    ]
