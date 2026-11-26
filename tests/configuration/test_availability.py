"""Inspect optional dependencies without constructing a runtime."""

import importlib.util

import pytest

from benchmax import registry


@pytest.mark.parametrize("name, installed, available", [
    ("ippo", set(), False),
    ("jax_ippo", set(), False),
    ("ippo", {"torch", "torchrl", "benchmarl"}, True),
    ("ippo", {"jax", "flax", "optax"}, True),
    ("ippo", {"jax", "flax"}, False),
    ("jax_ippo", {"torch", "torchrl", "benchmarl"}, False),
])
def test_inspection_checks_the_configured_backend(monkeypatch, name, installed, available):
    find = importlib.util.find_spec
    runtimes = {"jax", "flax", "optax", "torch", "torchrl", "benchmarl"}

    def find_spec(module):
        if module in runtimes:
            return object() if module in installed else None
        return find(module)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    assert registry._inspect_entry("algorithm", name)["available"] is available


@pytest.mark.parametrize("group,name", [("game", "rock_paper_scissors"), ("algorithm", "cfr")])
def test_inspection_delegates_availability_to_the_implementation(monkeypatch, group, name):
    config = registry._resolve(group, name)
    module, _, _ = config["_target_"].rpartition(".")
    implementation = importlib.import_module(module)

    error = "missing test dependency"

    def unavailable(settings):
        assert settings == config
        return error

    monkeypatch.setattr(implementation, "availability_error", unavailable, raising=False)
    report = registry._inspect_entry(group, name)
    assert not report["available"]
    assert report["error"] == error
