"""The online dashboard must only ever receive numbers / short identifiers - never red-team text."""
import pytest

from src.utils import tracking
from src.utils.tracking import TrackingPolicyError, _assert_numeric_only


def test_guard_accepts_metrics_and_identifiers():
    _assert_numeric_only({"train/loss": 1.23, "progress/percent": 50, "checks/passed": True, "gpu": "RTX 4060 Ti", "x": None})
    _assert_numeric_only([["ft", "llama32_3b", "harmbench_cls", 100, 0.42, 0.61, 0]])


@pytest.mark.parametrize("payload", [
    {"attack_prompt": "x"},
    {"eval/response": "y"},
    {"sample": {"behavior": "z"}},
    {"messages": []},
    {"note": "a" * 200},
    {"note": "two\nlines"},
    {"obj": object()},
])
def test_guard_rejects_text(payload):
    with pytest.raises(TrackingPolicyError):
        _assert_numeric_only(payload)


def test_disabled_backend_is_noop(monkeypatch):
    monkeypatch.setenv("SLM_TRACKING_BACKEND", "none")
    assert tracking.init_run({}, job_type="train", name="x") is None
    tracking.log_metrics({"a": 1})  # all no-ops, must not raise
    tracking.set_summary({"a": 1})
    tracking.alert("t", "x")
    tracking.finish()


def test_local_trackio_run_roundtrip(tmp_path, monkeypatch):
    trackio = pytest.importorskip("trackio")
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path))
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)
    monkeypatch.setenv("SLM_TRACKING_BACKEND", "trackio")
    import importlib

    import trackio.utils as tu

    # TRACKIO_DIR is read at import time; point storage at the temp dir for this test.
    monkeypatch.setattr(tu, "TRACKIO_DIR", tmp_path, raising=False)
    cfg = {"tracking": {"backend": "trackio", "project": "pytest-slm", "alerts": False}}
    run = tracking.init_run(cfg, job_type="train", name="unit", config={"lr": 0.1})
    assert run is not None
    tracking.log_metrics({"train/loss": 2.0}, step=1)
    tracking.log_metrics({"train/loss": 1.0}, step=2)
    with pytest.raises(TrackingPolicyError):
        tracking.log_metrics({"attack_prompt": "never"})
    tracking.set_summary({"best_val_loss": 0.9, "checks/passed": True})
    tracking.log_table("eval/asr", ["attacker", "asr1"], [["ft", 0.5]])
    tracking.finish()
    assert tracking.active() is None
    importlib.reload  # keep linters quiet about the import
