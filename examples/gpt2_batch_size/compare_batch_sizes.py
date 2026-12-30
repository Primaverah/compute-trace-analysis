"""Compares GPT-2 training on two GPUs at two batch sizes.

The traces are generated. Their times are rounded from real PyTorch traces, see
the README next to this file.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import cta

_STEPS = 4
_GPUS = 2
_STARTUP_MS = 1000.0
# Millions of parameters per all-reduce. The last one has the word embeddings.
_BUCKETS = (2.4, *(7.1,) * 11, 44.1)


@dataclasses.dataclass(frozen=True)
class Workload:
    """Milliseconds that one GPU spends on each part of a training step."""

    forward: float
    backward: float
    optimizer: float
    bucket: float
    last_bucket: float


BATCH_16 = Workload(
    forward=157.0, backward=137.0, optimizer=9.0, bucket=3.0, last_bucket=14.0
)
BATCH_8 = Workload(
    forward=39.0, backward=34.0, optimizer=9.0, bucket=2.3, last_bucket=13.0
)


class _Trace:
    """Collects the events of one GPU."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.events: list[dict[str, Any]] = []

    def add(
        self, category: str, name: str, start: float, length: float, **args: Any
    ) -> None:
        self.events.append(
            {
                "ph": "X",
                "cat": category,
                "name": name,
                "pid": self.rank,
                "tid": args.get("stream", 1),
                "ts": start * 1000,
                "dur": length * 1000,
                "args": args,
            }
        )

    def compute(self, name: str, start: float, length: float) -> None:
        self.add("kernel", name, start, length, device=self.rank, stream=7)

    def allreduce(self, parameters: float, start: float, length: float) -> None:
        elements = round(parameters * 1e6)
        self.add(
            "kernel",
            "ncclDevKernel_AllReduce_RING_LL",
            start,
            length,
            device=self.rank,
            stream=17,
            **{
                "Collective name": "allreduce",
                "In msg nelems": elements,
                "Out msg nelems": elements,
                "Group size": _GPUS,
                "dtype": "Float",
            },
        )


def _add_step(trace: _Trace, work: Workload, step: int, start: float) -> float:
    """Adds one training step and returns when it ends."""
    now = start + (_STARTUP_MS if step == 0 else 0.0)
    trace.compute("forward", now, work.forward)
    now += work.forward
    trace.compute("backward", now, work.backward)
    interval = work.backward / (len(_BUCKETS) - 1)
    for index, parameters in enumerate(_BUCKETS[:-1]):
        trace.allreduce(parameters, now + index * interval, work.bucket)
    now += work.backward
    trace.allreduce(_BUCKETS[-1], now, work.last_bucket)
    now += work.last_bucket
    trace.compute("optimizer", now, work.optimizer)
    now += work.optimizer
    trace.add("user_annotation", f"ProfilerStep#{step}", start, now - start)
    return now


def write_traces(out_dir: pathlib.Path, work: Workload) -> pathlib.Path:
    """Writes one PyTorch profiler trace per GPU and returns their folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for rank in range(_GPUS):
        trace = _Trace(rank)
        now = 0.0
        for step in range(_STEPS):
            now = _add_step(trace, work, step, now)
        content = {
            "schemaVersion": 1,
            "distributedInfo": {"rank": rank, "world_size": _GPUS},
            "traceEvents": trace.events,
        }
        path = out_dir / f"trace_rank{rank}.json"
        path.write_text(json.dumps(content), encoding="utf-8")
    return out_dir


def main(out_dir: pathlib.Path) -> cta.Report:
    """Writes both traces and a plot of one step on one GPU.

    Args:
        out_dir: Folder for the traces, the cache and the plot.

    Returns:
        The comparison of the two batch sizes.
    """
    report = cta.compare(
        write_traces(out_dir / "batch16", BATCH_16),
        write_traces(out_dir / "batch8", BATCH_8),
        labels=["batch 16", "batch 8"],
        warmup_steps=1,
        cache_dir=out_dir / "cache",
    )
    report.plot(
        "timeline",
        out_dir / "plot.png",
        rank=0,
        steps="0:1",
        height=3.4,
        style="web",
        dpi=110,
    )
    return report


if __name__ == "__main__":
    main(pathlib.Path(__file__).resolve().parent / "out")
