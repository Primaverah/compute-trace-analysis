"""Profiles two versions of a script and compares them."""

from __future__ import annotations

import pathlib
import sys

import cta

_HERE = pathlib.Path(__file__).resolve().parent


def main(out_dir: pathlib.Path) -> cta.Report:
    """Records both versions and writes a plot of what changed.

    Args:
        out_dir: Folder for the recordings, the cache and the plot.

    Returns:
        The comparison of the two versions.
    """
    script = [sys.executable, str(_HERE / "count_orders.py")]
    for name, command in (("list", script), ("set", [*script, "--fast"])):
        cta.profile_command(
            "cprofile", command, out_dir=out_dir / name, overwrite=True
        )
    report = cta.compare(
        out_dir / "list", out_dir / "set", cache_dir=out_dir / "cache"
    )
    report.plot("topk", out_dir / "plot.png", top_k=2, style="web", dpi=110)
    return report


if __name__ == "__main__":
    main(_HERE / "out")
