"""Tests for option types in YAML and TOML manifests."""

from __future__ import annotations

import pathlib

import pytest

from cta.ingest import manifest


@pytest.mark.parametrize(
    ("suffix", "contents"),
    [
        ("yaml", 'groups: []\nconfig: {allow_missing_gates: "false"}'),
        ("toml", 'groups = []\n[config]\nallow_missing_gates = "false"'),
        ("yaml", "groups: []\nconfig: {allow_missing_gates: 1}"),
    ],
)
def test_allow_missing_gates_rejects_non_booleans(
    tmp_path: pathlib.Path, suffix: str, contents: str
) -> None:
    path = tmp_path / f"sweep.{suffix}"
    path.write_text(contents)
    with pytest.raises(
        ValueError, match="allow_missing_gates must be a boolean, got"
    ):
        manifest.load_manifest(path)


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ("groups: []", False),
        ("groups: []\nconfig: {allow_missing_gates: null}", False),
        ("groups: []\nconfig: {allow_missing_gates: false}", False),
        ("groups: []\nconfig: {allow_missing_gates: true}", True),
    ],
)
def test_allow_missing_gates_keeps_boolean_values(
    tmp_path: pathlib.Path, contents: str, expected: bool
) -> None:
    path = tmp_path / "sweep.yaml"
    path.write_text(contents)
    _, config = manifest.load_manifest(path)
    assert config.allow_missing_gates is expected
