"""Tests for the roofline aspect."""

from __future__ import annotations

import polars as pl

from cta.aspects.device import roofline


def test_findings_with_equal_counts_are_sorted_by_rule() -> None:
    rules = [f"rule_{i:02d}" for i in range(60)]
    findings = pl.DataFrame(
        {
            "rule": [*reversed(rules), "rule_30"],
            "title": "t",
            "level": "warning",
            "speedup_pct": 1.0,
        }
    )
    table = roofline._findings_table([findings])
    assert table["rule"].to_list() == [
        "rule_30",
        *(rule for rule in rules if rule != "rule_30"),
    ]
