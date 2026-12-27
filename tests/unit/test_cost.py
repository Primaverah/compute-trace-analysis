"""Tests for the cost estimate of a failed gate."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
import math
import pathlib
from typing import Any

import numpy as np
import polars as pl
import pytest

import cta
from cta import cost
from cta import gating
from cta import models
from cta import plugins
from cta.analysis import stats

_REAL_TRTEXEC_DIR = (
    pathlib.Path(__file__).resolve().parents[1] / "data_real" / "k" / "trtexec"
)

# The example of issue #59: $115,200 a month.
_INPUTS = models.CostInputs(
    cost_per_gpu_hour=2.5, gpus=64, hours_per_month=720.0
)


def _failed_gates(
    aspect: str,
    metric: str,
    means: list[float],
    *,
    lower_is_better: bool = True,
) -> list[models.GateViolation]:
    """Gates one metric of an aspect at 5%, with one mean per group."""
    labels = [f"g{i}" for i in range(len(means))]
    summary = stats.compare_scalar_metrics(
        [(metric, "", lower_is_better)],
        labels,
        [{metric: [mean]} for mean in means],
    )
    aspects = {aspect: models.AspectResult(aspect, aspect, summary)}
    return gating.evaluate_gates(aspects, {metric: 5.0}, labels)


@pytest.mark.parametrize(
    ("metric", "lower_is_better", "candidate", "extra_time_pct", "cost_usd"),
    [
        ("mean_step_ms", True, 108.0, 8.0, 9_216.0),
        ("mean_step_ms", True, 250.0, 150.0, 172_800.0),
        ("throughput_per_s", False, 80.0, 25.0, 28_800.0),
        ("throughput_per_s", False, 50.0, 100.0, 115_200.0),
    ],
)
def test_cost_of_a_failed_gate_follows_the_extra_run_time(
    metric: str,
    lower_is_better: bool,
    candidate: float,
    extra_time_pct: float,
    cost_usd: float,
) -> None:
    (violation,) = _failed_gates(
        "latency", metric, [100.0, candidate], lower_is_better=lower_is_better
    )
    estimate = cost.estimate(violation, _INPUTS)
    assert estimate is not None
    assert estimate.extra_time_pct == pytest.approx(extra_time_pct)
    assert estimate.monthly_cost == pytest.approx(cost_usd)
    assert estimate.inputs == _INPUTS


def test_every_candidate_has_its_own_cost() -> None:
    violations = _failed_gates("latency", "mean_step_ms", [100.0, 110.0, 120.0])
    estimates = [cost.estimate(v, _INPUTS) for v in violations]
    assert [e.monthly_cost for e in estimates if e] == pytest.approx(
        [11_520.0, 23_040.0]
    )


def test_throughput_of_zero_has_no_estimate() -> None:
    (violation,) = _failed_gates(
        "latency", "throughput_per_s", [100.0, 0.0], lower_is_better=False
    )
    assert cost.estimate(violation, _INPUTS) is None


def test_unknown_direction_has_no_estimate() -> None:
    (violation,) = _failed_gates("latency", "mean_step_ms", [100.0, 108.0])
    unknown = dataclasses.replace(violation, lower_is_better=None)
    assert cost.estimate(unknown, _INPUTS) is None


def _costed_gates(
    trials: list[dict[str, list[float]]],
    *,
    aspect: str = "latency",
    scalars: dict[str, dict[str, float]] | None = None,
    alpha: float = 0.05,
    inputs: models.CostInputs | None = _INPUTS,
) -> list[models.GateViolation]:
    """Gates every metric at 5% and adds the costs.

    Args:
        trials: Per group, metric name -> one value per run.
        aspect: Aspect that reports the metrics.
        scalars: The scalars of the aspect.
        alpha: Significance level of the comparison.
        inputs: The price and run size.

    Returns:
        The failed gates of the groups ``g1``, ``g2`` and so on.
    """
    labels = [f"g{i}" for i in range(len(trials))]
    summary = stats.compare_scalar_metrics(
        [(name, "", name != "throughput_per_s") for name in trials[0]],
        labels,
        trials,
    )
    result = models.AspectResult(aspect, aspect, summary, scalars=scalars or {})
    aspects = {aspect: result}
    report = models.Report(
        mode="pair" if len(trials) == 2 else "multi",
        groups=tuple(models.TrialGroup(label, label, ()) for label in labels),
        aspects=aspects,
        violations=gating.evaluate_gates(
            aspects, dict.fromkeys(trials[0], 5.0), labels
        ),
        config=models.AnalysisConfig(cost=inputs, alpha=alpha),
    )
    return cost.with_costs(report)


def _measured(runs: float, steps: float, skipped: float) -> dict[str, float]:
    """Returns the scalars that ``latency`` reports for a group."""
    return {
        "runs": runs,
        "total_steps": steps,
        "warmup_steps_skipped": skipped,
    }


@pytest.mark.parametrize(
    ("baseline", "candidate", "basis"),
    [
        (
            _measured(1, 10, 0),
            _measured(1, 10, 0),
            "; 10 steps, no warm-up skipped, 1 run each",
        ),
        (
            _measured(3, 4_887, 1),
            _measured(3, 1_563, 1),
            "; 4,887 vs 1,563 steps, 1 warm-up step skipped, 3 runs each",
        ),
        (
            _measured(3, 4, 5),
            _measured(1, 4, 0),
            "; 4 steps, 5 vs 0 warm-up steps skipped, 3 vs 1 runs",
        ),
        (
            _measured(2, 6.5, 2.5),
            _measured(2, 1, 2.5),
            "; 6.5 vs 1 steps, 2.5 warm-up steps skipped, 2 runs each",
        ),
        (_measured(1, 10, 0), {"other": 1.0}, ""),
    ],
)
def test_message_shows_the_amount_and_what_was_measured(
    baseline: dict[str, float], candidate: dict[str, float], basis: str
) -> None:
    (violation,) = _costed_gates(
        [{"mean_step_ms": [100.0]}, {"mean_step_ms": [108.0]}],
        scalars={"g0": baseline, "g1": candidate},
    )
    assert violation.cost_message == (
        "Estimated cost: +$9,216/month if the same work is still done "
        f"(+8.00% run time × 64 GPUs × 720 h × $2.50{basis})"
    )


def test_a_violation_without_a_candidate_gets_an_estimate() -> None:
    violations = _failed_gates("latency", "mean_step_ms", [100.0, 108.0])
    report = models.Report(
        mode="multi",
        groups=tuple(models.TrialGroup(name, name, ()) for name in "abc"),
        aspects={"latency": models.AspectResult("", "", pl.DataFrame())},
        violations=[dataclasses.replace(violations[0], candidate=None)],
        config=models.AnalysisConfig(cost=_INPUTS),
    )
    (violation,) = cost.with_costs(report)
    assert violation.cost is not None


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"currency": "EUR"}, "+EUR 9,216/month if"),
        ({"currency": "EUR"}, "× 720 h × EUR 2.50)"),
        ({"currency": "US$"}, "+US$9,216/month if"),
        ({"currency": ""}, "+9,216/month if"),
        ({"gpus": 1}, "+$144/month if"),
        ({"gpus": 1}, "× 1 GPU × 720 h"),
        ({"gpus": 1, "hours_per_month": 100.5}, "+$20.10/month if"),
        ({"gpus": 1, "hours_per_month": 100.5}, "× 100.5 h ×"),
        ({"gpus": 16_384}, "+$2,359,296/month if"),
        ({"cost_per_gpu_hour": 1.006}, "× $1.006)"),
        ({"cost_per_gpu_hour": 0.004}, "× $0.004)"),
        ({"cost_per_gpu_hour": 0.1 + 0.2}, "× $0.30)"),
    ],
)
def test_amounts_are_formatted_for_reading(
    changes: dict[str, Any], expected: str
) -> None:
    (violation,) = _costed_gates(
        [{"mean_step_ms": [100.0]}, {"mean_step_ms": [108.0]}],
        inputs=dataclasses.replace(_INPUTS, **changes),
    )
    assert violation.cost_message is not None
    assert expected in violation.cost_message


def test_only_a_second_estimate_of_a_candidate_warns_about_adding() -> None:
    violations = _costed_gates(
        [
            {"mean_step_ms": [100.0], "throughput_per_s": [10.0]},
            {"mean_step_ms": [125.0], "throughput_per_s": [8.0]},
            {"mean_step_ms": [100.0], "throughput_per_s": [5.0]},
        ]
    )
    warns = [
        (v.metric, v.candidate, "Don't add it" in (v.cost_message or ""))
        for v in violations
    ]
    assert warns == [
        ("mean_step_ms", "g1", False),
        ("throughput_per_s", "g1", True),
        ("throughput_per_s", "g2", False),
    ]
    assert violations[1].cost_message is not None
    assert "to the mean_step_ms estimate" in violations[1].cost_message


@pytest.mark.parametrize(
    ("alpha", "message"),
    [
        (0.05, "Estimated cost: +$6,912/month"),
        (0.01, "the change is not significant (p = 0.0196, alpha = 0.01)"),
    ],
)
def test_an_insignificant_change_has_no_amount(
    alpha: float, message: str
) -> None:
    (violation,) = _costed_gates(
        [
            {"mean_step_ms": [99.0, 100.0, 101.0]},
            {"mean_step_ms": [104.0, 106.0, 108.0]},
        ],
        alpha=alpha,
    )
    assert violation.cost_message is not None
    assert message in violation.cost_message
    assert (violation.cost is None) == (alpha == 0.01)


@pytest.mark.parametrize(
    ("aspect", "metric", "candidate", "reason"),
    [
        (
            "latency",
            "p99_step_ms",
            2.0,
            "it needs a metric of the whole run's time (mean_step_ms, "
            "throughput_per_s)",
        ),
        (
            "critical_path",
            "critical_path_us",
            2.0,
            "it needs a metric of the whole run's time, and this report has "
            "none",
        ),
        ("latency", "throughput_per_s", 0.0, "throughput_per_s dropped to 0"),
    ],
)
def test_message_says_why_there_is_no_estimate(
    aspect: str, metric: str, candidate: float, reason: str
) -> None:
    (violation,) = _costed_gates(
        [{metric: [1.0]}, {metric: [candidate]}], aspect=aspect
    )
    assert violation.cost is None
    assert violation.cost_message == f"No cost estimate: {reason}"


def test_no_message_without_cost_inputs() -> None:
    (violation,) = _costed_gates(
        [{"mean_step_ms": [100.0]}, {"mean_step_ms": [108.0]}], inputs=None
    )
    assert (violation.cost, violation.cost_message) == (None, None)


@pytest.mark.parametrize(
    ("aspect", "metric"),
    [
        ("latency", "p99_step_ms"),
        ("overlap", "exposed_comm_ms"),
        ("no_such_aspect", "mean_step_ms"),
    ],
)
def test_other_metrics_have_no_estimate(aspect: str, metric: str) -> None:
    (violation,) = _failed_gates(aspect, metric, [100.0, 108.0])
    assert cost.estimate(violation, _INPUTS) is None


def test_only_latency_metrics_measure_the_run_time() -> None:
    declared = {
        name: aspect.run_time_metrics
        for name, aspect in plugins.ASPECTS.items()
        if getattr(aspect, "run_time_metrics", ())
    }
    assert declared == {"latency": ("mean_step_ms", "throughput_per_s")}


class _PluginAspect:
    """An aspect of a third-party package."""

    def run(
        self,
        groups: tuple[models.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: models.AnalysisConfig,
    ) -> models.AspectResult:
        """Returns an empty result."""
        return models.AspectResult("zz_plugin", "Plugin", pl.DataFrame())


def test_plugin_aspects_declare_their_own_run_time_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    undeclared: Any = _PluginAspect()
    monkeypatch.setitem(plugins.ASPECTS._items, "zz_plugin", undeclared)
    (violation,) = _failed_gates("zz_plugin", "epoch_s", [100.0, 125.0])
    assert cost.estimate(violation, _INPUTS) is None

    plugins.register_aspect(
        "zz_plugin",
        title="Plugin",
        required_formats=(),
        run_time_metrics=("epoch_s",),
    )(_PluginAspect)
    estimate = cost.estimate(violation, _INPUTS)
    assert estimate is not None
    assert estimate.monthly_cost == pytest.approx(28_800.0)


def test_a_full_31_day_month_is_accepted() -> None:
    assert dataclasses.replace(_INPUTS, hours_per_month=744.0)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cost_per_gpu_hour", 0.0, "cost_per_gpu_hour must be a positive"),
        ("cost_per_gpu_hour", math.nan, "cost_per_gpu_hour must be a positive"),
        ("gpus", -1, "gpus must be a positive"),
        ("gpus", 1.5, "gpus must be a whole number, got 1.5"),
        ("gpus", True, "gpus must be a number, got True"),
        ("gpus", "64", "gpus must be a number, got '64'"),
        ("hours_per_month", [720], r"hours_per_month must be a number, got \["),
        ("currency", 5, "currency must be text, got 5"),
        ("hours_per_month", math.inf, "hours_per_month must be a positive"),
        ("hours_per_month", 46_080.0, "counted per GPU and must be at most"),
    ],
)
def test_invalid_inputs_are_rejected(
    field: str, value: object, message: str
) -> None:
    changes: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(_INPUTS, **changes)


def test_cost_inputs_are_given_by_name() -> None:
    make_inputs: Callable[..., models.CostInputs] = models.CostInputs
    with pytest.raises(TypeError, match="positional"):
        make_inputs(2.5, 720, 64)


_OPTIONS = {"cost_per_gpu_hour": 2.5, "gpus": 64, "hours_per_month": 720}


def test_options_that_are_not_given_make_no_inputs() -> None:
    assert cost.inputs_from_options({}) is None
    assert cost.inputs_from_options(dict.fromkeys(_OPTIONS)) is None


def test_options_make_inputs() -> None:
    assert cost.inputs_from_options(_OPTIONS | {"currency": None}) == _INPUTS


def test_gpus_are_stored_as_a_whole_number() -> None:
    inputs = cost.inputs_from_options(_OPTIONS | {"gpus": 64.0})
    assert inputs is not None
    assert repr(inputs.gpus) == "64"


def test_options_can_be_numbers_as_text() -> None:
    options = {"cost_per_gpu_hour": "2.50", "gpus": "64"}
    options |= {"hours_per_month": "7.2e2", "currency": "5"}
    inputs = cost.inputs_from_options(options)
    assert inputs == dataclasses.replace(_INPUTS, currency="5")
    assert isinstance(inputs.gpus, int)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"gpus": 64}, "missing: cost_per_gpu_hour, hours_per_month"),
        ({"currency": "EUR"}, "missing: cost_per_gpu_hour, gpus, hours_per"),
        (
            _OPTIONS | {"gpu_hours_per_month": 720},
            r"Unknown cost option\(s\): gpu_hours_per_month",
        ),
        ({1: 2}, r"Unknown cost option\(s\): 1"),
        (_OPTIONS | {"gpus": "many"}, "gpus must be a number, got 'many'"),
        (_OPTIONS | {"gpus": "1.5"}, "gpus must be a whole number, got 1.5"),
        (_OPTIONS | {"gpus": "nan"}, "gpus must be a positive number"),
    ],
)
def test_unknown_missing_and_invalid_options_are_rejected(
    options: dict[Any, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cost.inputs_from_options(options)


def test_real_cost_matches_the_recorded_query_times(
    tmp_path: pathlib.Path,
) -> None:
    runs = [
        _REAL_TRTEXEC_DIR / name for name in ("resnet50_fp16", "resnet50_fp32")
    ]
    if not all((run / "times.json").exists() for run in runs):
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py k)"
        )
    fp16_ms, fp32_ms = (
        np.mean(
            [
                query["latencyMs"]
                for query in json.loads((run / "times.json").read_text())
            ]
        )
        for run in runs
    )
    by_step_time, by_throughput = cta.compare(
        *runs,
        aspects=["latency"],
        gates={"mean_step_ms": 5.0, "throughput_per_s": 5.0},
        cache_dir=tmp_path,
        cost=_INPUTS,
    ).violations
    assert by_step_time.cost is not None
    assert by_step_time.cost.monthly_cost == pytest.approx(
        115_200 * (fp32_ms / fp16_ms - 1), rel=1e-3
    )
    assert by_throughput.cost is not None
    assert by_throughput.cost.monthly_cost == pytest.approx(
        by_step_time.cost.monthly_cost, rel=0.01
    )
    assert by_step_time.cost_message is not None
    assert "4,887 vs 1,563 steps" in by_step_time.cost_message
