"""Tests for rendering terminal reports."""

import re

import polars as pl
from rich import console as rich_console

from cta import models
from cta.export import terminal


def test_report_preserves_bracketed_text_and_intentional_styles() -> None:
    report = models.Report(
        mode="pair",
        groups=(
            models.TrialGroup(group_id="base", label="run[/v1]", trials=()),
            models.TrialGroup(group_id="cand", label="run[red]", trials=()),
        ),
        aspects={
            "kernels": models.AspectResult(
                name="kernels[/gpu]",
                title="Kernel [bold] timings",
                summary=pl.DataFrame(
                    {
                        "metric": ["ForeignNode[/model/conv]"],
                        "base[red]_ms": [10.0],
                        "delta_pct": [20.0],
                    }
                ),
            )
        },
        diagnoses=[
            models.BottleneckShift(
                baseline_label="run[/v1]",
                candidate_label="run[red]",
                baseline_regime="Compute",
                candidate_regime="Memory",
                shares_baseline={},
                shares_candidate={},
                summary="Regime shifted [/yellow]",
            )
        ],
        violations=[
            models.GateViolation(
                metric="kernel_ms",
                aspect="kernels",
                observed_pct=20.0,
                threshold_pct=5.0,
                message="Gate failed [/bold red]",
            )
        ],
    )
    console = rich_console.Console(
        record=True, width=120, force_terminal=True, color_system="standard"
    )

    terminal.render_terminal_report(report, console=console)

    output = console.export_text(styles=True)
    assert "\x1b[1;36mrun[/v1]\x1b[0m" in output
    assert "\x1b[1;36mrun[red]\x1b[0m" in output
    assert "\x1b[33m• Regime shifted [/yellow]\x1b[0m" in output
    assert re.search(
        r"\x1b\[3m *Kernel \[bold\] timings \[kernels\[/gpu\]\] *\x1b\[0m",
        output,
    )
    assert "base[red]_ms" in output
    assert "ForeignNode[/model/conv]" in output
    assert re.search(r"\x1b\[31m *\+20\.00%\x1b\[0m", output)
    assert "\x1b[1;31m✗ Gate failed [/bold red]\x1b[0m" in output


def test_cost_message_is_literal_and_indented_below_its_gate() -> None:
    message = "Estimated cost: +[red]9,216/month " + "x " * 30 + "end"
    report = models.Report(
        mode="pair",
        groups=(),
        aspects={},
        violations=[
            models.GateViolation(
                "a", "latency", 8.0, 5.0, "Gate a", cost_message=message
            ),
            models.GateViolation("b", "latency", 8.0, 5.0, "Gate b"),
        ],
    )
    console = rich_console.Console(record=True, width=80)
    terminal.render_terminal_report(report, console=console)

    lines = [line.rstrip() for line in console.export_text().splitlines()]
    start = lines.index("✗ Gate a")
    assert lines[start + 1].startswith("  Estimated cost: +[red]9,216/month x")
    assert lines[start + 2].startswith("  x")
    assert lines[start + 2].endswith("end")
    assert lines[start + 3 :] == ["✗ Gate b"]
