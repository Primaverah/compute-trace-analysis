"""Compares a Chakra trace with two GOAL schedules of the same training run.

The trace and the schedules are made up, see the README next to this file.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import pathlib

import cta

_GPUS = 4
_STEPS = 2
_COMPUTE_MS = 300
_ALLREDUCE_MS = 15
_GRADIENT_BYTES = 496_000_000


def write_chakra(out_dir: pathlib.Path) -> pathlib.Path:
    """Writes one Chakra host trace per GPU and returns their folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = []
    for step in range(_STEPS):
        compute = 2 * step + 1
        nodes.append(
            {
                "id": compute,
                "name": f"aten::mm step {step}",
                "ctrl_deps": [compute - 1] if step else [],
                "dur_us": _COMPUTE_MS * 1000,
            }
        )
        nodes.append(
            {
                "id": compute + 1,
                "name": f"c10d::all_reduce step {step}",
                "ctrl_deps": [compute],
                "dur_us": _ALLREDUCE_MS * 1000,
                "comm_bytes": _GRADIENT_BYTES,
            }
        )
    trace = {"schema": "1.0.2-chakra.0.0.4", "nodes": nodes}
    for rank in range(_GPUS):
        path = out_dir / f"chakra_rank{rank}.json"
        path.write_text(json.dumps(trace), encoding="utf-8")
    return out_dir


def write_goal(path: pathlib.Path, ring: Sequence[int]) -> pathlib.Path:
    """Writes a GOAL schedule whose all-reduce goes around ``ring``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"num_ranks {_GPUS}"]
    for rank in range(_GPUS):
        place = ring.index(rank)
        after, before = ring[(place + 1) % _GPUS], ring[place - 1]
        lines += [f"rank {rank} {{", *_rank_schedule(after, before), "}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _rank_schedule(after: int, before: int) -> list[str]:
    chunk = _GRADIENT_BYTES // _GPUS
    lines = []
    label = previous = 0
    for step in range(_STEPS):
        label += 1
        lines.append(f"l{label}: calc {_COMPUTE_MS * 1_000_000} cpu 0")
        if previous:
            lines.append(f"l{label} requires l{previous}")
        previous = label
        for phase in range(2 * (_GPUS - 1)):
            send, receive = label + 1, label + 2
            label = receive
            tag = step * 100 + phase
            lines += [
                f"l{send}: send {chunk}b to {after} tag {tag} cpu 0 nic 0",
                f"l{receive}: recv {chunk}b from {before} tag {tag} "
                "cpu 0 nic 0",
                f"l{send} requires l{previous}",
                f"l{receive} requires l{previous}",
            ]
            previous = receive
    return lines


def main(out_dir: pathlib.Path) -> cta.Report:
    """Writes the trace, both schedules and a plot of who sends to whom.

    Args:
        out_dir: Folder for the traces, the cache and the plot.

    Returns:
        The comparison of the trace and the two schedules.
    """
    report = cta.compare(
        write_chakra(out_dir / "chakra"),
        write_goal(out_dir / "ring_0123.goal", ring=(0, 1, 2, 3)),
        write_goal(out_dir / "ring_0213.goal", ring=(0, 2, 1, 3)),
        labels=["Chakra", "GOAL ring 0-1-2-3", "GOAL ring 0-2-1-3"],
        cache_dir=out_dir / "cache",
    )
    report.plot(
        "traffic_delta",
        out_dir / "plot.png",
        width=11,
        height=3.4,
        style="web",
        dpi=110,
    )
    return report


if __name__ == "__main__":
    main(pathlib.Path(__file__).resolve().parent / "out")
