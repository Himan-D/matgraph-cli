"""Tests for model registry uniqueness, tracking JSON serialization, and _extras."""

from pathlib import Path

from matgraph.tracking.store import create_run, finish_run, get_run, log_metrics
from matgraph.training.registry import list_models, register_model


def test_registry_no_same_second_collision(tmp_path, monkeypatch):
    monkeypatch.setattr("matgraph.training.registry._db", lambda: tmp_path / "registry.db")
    m1 = register_model("m", "scratch", "d.csv", {"val_mae": 0.1}, "a.pt")
    m2 = register_model("m", "scratch", "d.csv", {"val_mae": 0.2}, "b.pt")
    assert m1 != m2
    assert len(list_models()) == 2


def test_log_metrics_serializes_path(tmp_path, monkeypatch):
    monkeypatch.setattr("matgraph.tracking.store._dir", lambda: tmp_path)
    rid = create_run("proj", "run1", {})
    log_metrics(rid, {"artifact": Path("foo/bar.pt"), "mae": 0.12})
    finish_run(rid)
    run = get_run(rid)
    assert run is not None
    assert run["summary"]["mae"] == 0.12
    assert run["summary"]["artifact"] == "foo/bar.pt"
