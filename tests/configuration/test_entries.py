"""Entry values validate their data independently of provider resolution."""

import pytest

from benchmax.config import ResolvedEntry
from benchmax.execution import specs
from benchmax.execution.specs import EntrySpec, SpecError


@pytest.mark.parametrize("field,value", [
    ("group", ""), ("group", None), ("name", ""), ("name", 1),
    ("configuration", None), ("configuration", []), ("configuration", {"lr": float("nan")}),
    ("overrides", []), ("overrides", {"params": {"lr": float("inf")}}),
])
def test_resolved_entry_rejects_invalid_data(field, value):
    arguments = {"group": "algorithm", "name": "demo", "configuration": {"lr": 0.1}, "overrides": {}}
    arguments[field] = value
    with pytest.raises((TypeError, ValueError)):
        ResolvedEntry(**arguments)


@pytest.mark.parametrize("field,value", [
    ("name", ""), ("name", 1), ("resolved", []), ("resolved", {"lr": float("nan")}),
    ("overrides", []), ("overrides", {"params": {"lr": float("inf")}}),
])
def test_recorded_entry_uses_the_same_data_checks(field, value):
    arguments = {"name": "demo", "resolved": {"lr": 0.1}, "overrides": {}}
    arguments[field] = value
    with pytest.raises(SpecError):
        EntrySpec(**arguments)


def test_capture_and_loading_preserve_recorded_data_without_resolving(monkeypatch):
    def unavailable(*args, **kwargs):
        pytest.fail("reading recorded settings must not resolve a provider")

    monkeypatch.setattr(specs, "_resolve_entry", unavailable)
    settings = {"params": {"width": 8}}
    origin = ResolvedEntry("algorithm", "uninstalled.demo", settings, overrides=settings)
    saved = EntrySpec(origin)
    settings["params"]["width"] = 16
    document = saved.to_document()
    assert document == {"name": "uninstalled.demo", "overrides": {"params": {"width": 8}},
                        "resolved": {"params": {"width": 8}}}
    assert EntrySpec.from_document(document, label="algorithm") == saved
    with pytest.raises(SpecError, match="already contains"):
        EntrySpec(origin, overrides={})


def test_unresolved_requests_remain_readable_but_not_executable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ImportError("provider unavailable")

    monkeypatch.setattr(specs, "_resolve_entry", unavailable)
    saved = EntrySpec.create("algorithm", "uninstalled.demo", {"width": 8})
    assert saved.resolved is None
    assert EntrySpec.from_document(saved.to_document(), label="algorithm") == saved
    with pytest.raises(SpecError, match="not fully resolved"):
        saved.validate_resolution("algorithm")
