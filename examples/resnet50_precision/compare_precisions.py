"""Compares ResNet-50 inference in FP32 and FP16 on TensorRT.

The timings are generated. They are rounded from real trtexec runs, see the
README next to this file.
"""

from __future__ import annotations

import json
import pathlib

import cta

_QUERIES = 300
_SLOW_START = 20
_JITTER_MS = (0.0, 0.01, 0.0, -0.01, 0.0, 0.0, 0.01)
# Milliseconds per query in FP32 and FP16.
_LAYERS = {
    "conv1": (0.05, 0.03),
    "layer1": (0.31, 0.14),
    "layer2": (0.46, 0.17),
    "layer3": (0.64, 0.26),
    "layer4": (0.55, 0.16),
    "pooling and fc": (0.035, 0.025),
    "copies between layers": (0.19, 0.19),
}


def write_run(
    out_dir: pathlib.Path,
    query_ms: float,
    first_queries_ms: float,
    layers_ms: dict[str, float],
) -> pathlib.Path:
    """Writes the files of ``trtexec --exportTimes`` and ``--exportProfile``."""
    times = []
    start = 0.0
    for query in range(_QUERIES):
        length = first_queries_ms if query < _SLOW_START else query_ms
        length += _JITTER_MS[query % len(_JITTER_MS)]
        end = start + length
        times.append(
            {
                "startH2dMs": start,
                "endH2dMs": start,
                "startComputeMs": start,
                "endComputeMs": end,
                "startD2hMs": end,
                "endD2hMs": end,
                "h2dMs": 0.0,
                "computeMs": length,
                "d2hMs": 0.0,
                "latencyMs": length,
            }
        )
        start = end
    total_ms = sum(layers_ms.values())
    profile = [
        {"count": _QUERIES},
        *(
            {
                "name": name,
                "timeMs": layer_ms * _QUERIES,
                "averageMs": layer_ms,
                "medianMs": layer_ms,
                "percentage": 100 * layer_ms / total_ms,
            }
            for name, layer_ms in layers_ms.items()
        ),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "times.json").write_text(json.dumps(times), encoding="utf-8")
    (out_dir / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    return out_dir


def main(out_dir: pathlib.Path) -> cta.Report:
    """Writes both runs and a plot of the time saved per layer.

    Args:
        out_dir: Folder for the timings, the cache and the plot.

    Returns:
        The comparison of the two precisions.
    """
    fp32 = {name: times[0] for name, times in _LAYERS.items()}
    fp16 = {name: times[1] for name, times in _LAYERS.items()}
    report = cta.compare(
        write_run(out_dir / "fp32", 1.92, 2.0, fp32),
        write_run(out_dir / "fp16", 0.61, 0.64, fp16),
        labels=["FP32", "FP16"],
        cache_dir=out_dir / "cache",
    )
    report.plot(
        "topk", out_dir / "plot.png", table="by_layer", style="web", dpi=110
    )
    return report


if __name__ == "__main__":
    main(pathlib.Path(__file__).resolve().parent / "out")
