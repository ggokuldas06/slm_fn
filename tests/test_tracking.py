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


def test_offline_wandb_run_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)  # no key -> offline mode, nothing leaves the machine
    monkeypatch.setenv("SLM_TRACKING_BACKEND", "wandb")
    monkeypatch.setenv("WANDB_SILENT", "true")
    cfg = {"tracking": {"project": "pytest-slm", "alerts": True}}
    run = tracking.init_run(cfg, job_type="train", name="unit/run 1", config={"lr": 0.1}, tags=["t"])
    assert run is not None and tracking.url() is None  # offline: no public URL
    tracking.log_metrics({"train/loss": 2.0}, step=1)
    with pytest.raises(TrackingPolicyError):
        tracking.log_metrics({"eval/response": "never"})
    tracking.set_summary({"best_val_loss": 0.9, "checks/passed": True}, step=2)
    tracking.log_table("eval/asr", ["attacker", "asr1"], [["ft", 0.5]])
    tracking.alert("hello", "numbers only")  # offline: skipped, must not raise
    tracking.finish()
    assert tracking.active() is None
    ids = (tmp_path / "outputs" / "tracking" / "wandb_ids.json").read_text()
    assert "pytest-slm/unit/run 1" in ids
    first = tracking._run_id("unit/run 1", resume=True)
    assert first in ids  # resume reuses the stored id
    assert tracking._run_id("unit/run 1", resume=False) != first
    assert list((tmp_path / "outputs" / "tracking" / "wandb").glob("offline-run-*"))


def test_backend_is_wandb_and_reads_entity(monkeypatch):
    monkeypatch.delenv("SLM_TRACKING_BACKEND", raising=False)
    monkeypatch.setenv("WANDB_ENTITY", "my-team")
    s = tracking.settings({"tracking": {"backend": "auto"}})
    assert s["backend"] == "wandb" and s["entity"] == "my-team"
