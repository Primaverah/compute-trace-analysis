"""Estimates what a failed regression gate costs per month.

The estimate is ``price per GPU-hour x GPUs x hours per month x extra run
time``. All prices come from the user; CTA looks none up. It assumes that the
same work is still done and only takes longer.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import Any

from cta import models
from cta import plugins


def _from_text(value: Any) -> Any:
    """Returns the number in a text such as ``"64"``, else the value itself."""
    if not isinstance(value, str):
        return value
    try:
        return float(value)
    except ValueError:
        return value


def inputs_from_options(
    options: Mapping[str, Any],
) -> models.CostInputs | None:
    """Builds the cost inputs from command-line options or manifest keys.

    Args:
        options: ``CostInputs`` fields by name; None means not given. The
            numbers can be text, such as a quoted number in a manifest.

    Returns:
        The inputs; None when nothing is given.

    Raises:
        ValueError: An option is unknown, missing or invalid.
    """
    fields = dataclasses.fields(models.CostInputs)
    names = [field.name for field in fields]
    unknown = [str(name) for name in options if name not in names]
    if unknown:
        raise ValueError(
            f"Unknown cost option(s): {', '.join(unknown)}. "
            f"Available: {', '.join(names)}"
        )
    given = {k: value for k, value in options.items() if value is not None}
    if not given:
        return None
    required = [f.name for f in fields if f.default is dataclasses.MISSING]
    missing = [name for name in required if name not in given]
    if missing:
        raise ValueError(
            f"A cost estimate needs {', '.join(required)}; "
            f"missing: {', '.join(missing)}"
        )
    given |= {name: _from_text(given[name]) for name in required}
    return models.CostInputs(**given)


def _run_time_metrics(aspect: str) -> tuple[str, ...]:
    """Returns the metrics of an aspect that a cost can be based on."""
    return getattr(plugins.ASPECTS.get(aspect), "run_time_metrics", ())


def _extra_time_pct(violation: models.GateViolation) -> float | None:
    """Returns how much longer the same work takes, in percent."""
    regression_pct = violation.observed_pct
    if violation.lower_is_better:
        return regression_pct
    if violation.lower_is_better is None or regression_pct >= 100.0:
        return None
    return regression_pct / (100.0 - regression_pct) * 100.0


def estimate(
    violation: models.GateViolation, inputs: models.CostInputs
) -> models.CostEstimate | None:
    """Estimates the monthly cost of a failed gate.

    Args:
        violation: The failed gate.
        inputs: The price and run size.

    Returns:
        The estimate. None when the aspect does not list the metric in its
        ``run_time_metrics``, when the metric's direction is not known, or
        when a rate dropped to 0.
    """
    if violation.metric not in _run_time_metrics(violation.aspect):
        return None
    extra_time_pct = _extra_time_pct(violation)
    if extra_time_pct is None:
        return None
    monthly_bill = (
        inputs.cost_per_gpu_hour * inputs.gpus * inputs.hours_per_month
    )
    return models.CostEstimate(
        monthly_cost=monthly_bill * extra_time_pct / 100.0,
        extra_time_pct=extra_time_pct,
        inputs=inputs,
    )


def _why_no_estimate(
    violation: models.GateViolation, report: models.Report, alpha: float
) -> str | None:
    """Returns why a failed gate gets no estimate; None when it gets one."""
    if violation.metric not in _run_time_metrics(violation.aspect):
        usable = [m for name in report.aspects for m in _run_time_metrics(name)]
        if not usable:
            return (
                "it needs a metric of the whole run's time, and this report "
                "has none"
            )
        return (
            f"it needs a metric of the whole run's time ({', '.join(usable)})"
        )
    if violation.p_value is not None and violation.p_value >= alpha:
        return f"the change is not significant (p = {violation.p_value:.2g})"
    if _extra_time_pct(violation) is None:
        return f"{violation.metric} dropped to 0"
    return None


def _count(baseline: float, candidate: float, noun: str) -> str:
    """Formats a count of both groups: ``10 steps`` or ``20 vs 12 steps``."""
    counts = list(
        dict.fromkeys(f"{count:,.0f}" for count in (baseline, candidate))
    )
    return f"{' vs '.join(counts)} {noun}{'' if counts == ['1'] else 's'}"


def _basis(
    violation: models.GateViolation, report: models.Report, warmup_steps: int
) -> str:
    """Says how much was measured: steps, warm-up setting and runs."""
    baseline = report.groups[0]
    candidate = next(
        group
        for group in report.groups[1:]
        if group.label == violation.candidate
    )
    columns = (baseline.label, candidate.label)
    if report.mode == "pair":
        columns = ("baseline", "candidate")
    parts = []
    summary = report.aspects[violation.aspect].summary
    for row in summary.iter_rows(named=True):
        steps = [row[c] for c in columns if row.get(c) is not None]
        if row["metric"] == "total_steps" and len(steps) == 2:
            parts.append(_count(steps[0], steps[1], "step"))
    # The setting, because nothing is skipped when a run has too few steps.
    parts.append(
        f"--warmup-steps {warmup_steps}"
        if warmup_steps
        else "no warm-up skipped"
    )
    runs = (len(baseline.trials), len(candidate.trials))
    each = " each" if runs[0] == runs[1] else ""
    parts.append(_count(*runs, "run") + each)
    return ", ".join(parts)


def _describe(cost: models.CostEstimate, basis: str) -> str:
    """Returns the amount, how it was worked out and what it is based on."""
    inputs = cost.inputs
    label = inputs.currency
    if label[-1:].isalpha():
        label += " "
    price = inputs.cost_per_gpu_hour
    price_text = f"{price:,.2f}" if round(price, 2) == price else f"{price:,}"
    amount_text = (
        f"{cost.monthly_cost:,.{0 if cost.monthly_cost >= 100 else 2}f}"
    )
    return (
        f"Estimated cost: +{label}{amount_text}/month if the same work is "
        f"still done (+{cost.extra_time_pct:,.2f}% run time × "
        f"{inputs.gpus:,} GPU{'' if inputs.gpus == 1 else 's'} × "
        f"{inputs.hours_per_month:g} h × {label}{price_text}; {basis})"
    )


def with_costs(report: models.Report) -> list[models.GateViolation]:
    """Adds an estimate, or the reason there is none, to every failed gate.

    Args:
        report: A report with its config.

    Returns:
        The violations with ``cost`` and ``cost_message`` set; unchanged when
        the config has no cost inputs.
    """
    config = report.config
    if config is None or config.cost is None:
        return report.violations
    violations = []
    first_metrics: dict[str | None, str] = {}
    for violation in report.violations:
        reason = _why_no_estimate(violation, report, config.alpha)
        cost = None if reason else estimate(violation, config.cost)
        if cost is None:
            message = f"No cost estimate: {reason}"
        else:
            message = _describe(
                cost, _basis(violation, report, config.warmup_steps)
            )
            first = first_metrics.setdefault(
                violation.candidate, violation.metric
            )
            if first != violation.metric:
                message += (
                    f". Don't add it to the {first} estimate: both are the "
                    "same slowdown"
                )
        violations.append(
            dataclasses.replace(violation, cost=cost, cost_message=message)
        )
    return violations
