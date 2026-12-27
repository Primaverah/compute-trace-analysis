"""Tests of the plugin registries: lazy loading, overriding and lookups."""

from __future__ import annotations

import concurrent.futures
import pathlib
import sys
import threading
import types

import pytest

from cta import plugins


def test_registry_imports_its_builtins_on_first_lookup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry: plugins.Registry[str] = plugins.Registry(
        "thing", ("cta_test_builtin",)
    )
    holder = types.ModuleType("cta_test_holder")
    holder.__dict__["REGISTRY"] = registry
    monkeypatch.setitem(sys.modules, "cta_test_holder", holder)
    (tmp_path / "cta_test_builtin.py").write_text(
        "import cta_test_holder\n"
        "cta_test_holder.REGISTRY.register('builtin', 'v', aliases=['b'])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "cta_test_builtin", raising=False)

    assert "cta_test_builtin" not in sys.modules
    assert registry["b"] == "v"
    assert "cta_test_builtin" in sys.modules
    assert list(registry) == ["builtin"]


def test_first_registration_overrides_the_builtin_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: plugins.Registry[str] = plugins.Registry("thing", ("builtin",))

    def import_module(name: str) -> types.ModuleType:
        registry.register("first", "builtin", aliases=("alias",))
        registry.register("last", "other")
        return types.ModuleType(name)

    loader = types.SimpleNamespace(import_module=import_module)
    monkeypatch.setattr(plugins, "importlib", loader)
    registry.register("first", "custom")
    assert list(registry) == ["first", "last"]
    assert registry["first"] == registry["alias"] == "custom"


def test_failed_builtin_import_can_be_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: plugins.Registry[str] = plugins.Registry("thing", ("a", "b"))
    attempts = 0

    def import_module(name: str) -> types.ModuleType:
        nonlocal attempts
        if name == "a":
            if not attempts:
                registry.register("early", "cached")
            return types.ModuleType(name)
        attempts += 1
        if attempts == 1:
            registry.register("name", "partial", aliases=("stale",))
            raise ImportError("interrupted")
        registry.register("name", "complete")
        return types.ModuleType(name)

    loader = types.SimpleNamespace(import_module=import_module)
    monkeypatch.setattr(plugins, "importlib", loader)
    with pytest.raises(ImportError, match="interrupted"):
        registry.register("extra", "custom")
    assert registry["name"] == "complete"
    assert registry["early"] == "cached"
    assert registry["extra"] == "custom"
    assert list(registry) == ["early", "name", "extra"]
    assert "stale" not in registry
    assert attempts == 2


def test_failed_entry_point_is_retried_without_recursive_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: plugins.Registry[str] = plugins.Registry("thing", ())
    other: plugins.Registry[str] = plugins.Registry("other", ())
    attempts = 0

    def load() -> None:
        nonlocal attempts
        attempts += 1
        other.register("nested", "value")
        if attempts == 1:
            raise ImportError("interrupted")
        registry.register("name", "plugin")

    entry = types.SimpleNamespace(load=load)
    monkeypatch.setattr(plugins, "_entry_points_loaded", False)
    monkeypatch.setattr(
        plugins.metadata, "entry_points", lambda *, group: [entry]
    )
    with pytest.raises(ImportError, match="interrupted"):
        registry.load()
    assert registry["name"] == "plugin"
    assert other["nested"] == "value"
    assert attempts == 2


def test_concurrent_lookup_waits_for_all_builtins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: plugins.Registry[str] = plugins.Registry("thing", ("builtin",))
    started = threading.Event()
    lookup: concurrent.futures.Future[str]

    def read() -> str:
        started.set()
        return registry["last"]

    def import_module(name: str) -> types.ModuleType:
        nonlocal lookup
        registry.register("first", "one")
        lookup = pool.submit(read)
        assert started.wait(timeout=10)
        with pytest.raises(TimeoutError):
            lookup.result(timeout=0.05)
        registry.register("last", "two")
        return types.ModuleType(name)

    loader = types.SimpleNamespace(import_module=import_module)
    monkeypatch.setattr(plugins, "importlib", loader)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        registry.load()
        assert lookup.result(timeout=10) == "two"


def test_registering_after_the_builtins_overrides_them() -> None:
    registry: plugins.Registry[str] = plugins.Registry("thing", ())
    registry.register("name", "built-in", aliases=("alias",))
    registry.register("name", "plugin")
    assert registry["name"] == "plugin"
    assert registry["alias"] == "plugin"
    assert registry.resolve("alias") == "name"


def test_unknown_names_raise_with_the_closest_match() -> None:
    registry: plugins.Registry[str] = plugins.Registry("trace format", ())
    registry.register("kineto", "adapter")
    with pytest.raises(KeyError, match="Did you mean 'kineto'"):
        registry["kinetto"]
    assert "kinetto" not in registry
    assert "kineto" in registry


def test_builtin_registries_list_every_builtin_plugin() -> None:
    assert {"cta", "chakra", "goal", "kineto", "nsys"} <= set(plugins.ADAPTERS)
    assert {"latency", "kernels", "cpu", "critical_path"} <= set(
        plugins.ASPECTS
    )
    assert {
        "nsys",
        "ncu",
        "tensorrt",
        "jtop",
        "kineto",
        "jax",
        "chakra",
        "cprofile",
        "perf",
    } <= set(plugins.PROFILERS)
