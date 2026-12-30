"""Tests for OS runtime call families and per-trial syscall costs."""

from __future__ import annotations

import pathlib

import cta
from cta.profiling import bundle
from cta.profiling import recorder


def _write_osrt(path: pathlib.Path, rows: list[tuple[str, int, int]]) -> None:
    """Writes one shard of (syscall name, duration in ms, calls) rows."""
    rec = recorder.TraceRecorder()
    for name, duration_ms, calls in rows:
        rec.add_osrt(name, duration_ms * 1_000_000, calls=calls)
    bundle.write_canonical_bundle(
        path,
        rec.to_tables(),
        label=path.name,
        profiler="nsys",
        sidecar=None,
        command=None,
        duration_s=1.0,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=path / "raw",
        keep_raw=False,
    )


def test_lock_waits_do_not_also_count_as_polls(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    _write_osrt(
        run,
        [
            ("pthread_cond_timedwait", 3, 1),
            ("sem_wait", 4, 2),
            ("futex_wait", 5, 1),
            ("epoll_wait", 6, 2),
            ("nanosleep", 7, 1),
            ("read", 8, 1),
        ],
    )
    report = cta.analyze(run, cache_dir=tmp_path / ".cache")
    summary = report.to_polars("os_runtime")
    values = {
        row["metric"]: row["run"] for row in summary.iter_rows(named=True)
    }
    assert values["total_osrt_ms"] == 33
    assert values["lock_sync_ms"] == 12
    assert values["sleep_poll_ms"] == 13


def test_syscall_means_sum_shards_and_include_trials_missing_a_call(
    tmp_path: pathlib.Path,
) -> None:
    cold = tmp_path / "cold"
    warm = tmp_path / "warm"
    _write_osrt(cold / "rank0", [("read", 2, 1), ("poll", 10, 3)])
    _write_osrt(cold / "rank1", [("read", 4, 2)])
    _write_osrt(warm, [("read", 8, 5)])
    report = cta.analyze(
        [cold, warm], label="run", cache_dir=tmp_path / ".cache"
    )
    rows = report.to_polars("os_runtime", table="by_syscall").sort("name")
    assert rows["name"].to_list() == ["poll", "read"]
    assert rows["run"].to_list() == [5, 7]
    assert rows["run_count"].to_list() == [1.5, 4]
