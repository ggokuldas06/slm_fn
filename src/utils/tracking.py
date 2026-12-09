"""Online experiment tracking with Hugging Face Trackio, behind one small, failure-proof wrapper.

Trackio logs to a (private) Hugging Face Space dashboard that you and invited clients open in a
browser from anywhere. Without a Space configured it logs locally (view with `trackio show`).

Rules this module enforces:
  * NUMBERS ONLY. No attack prompts, behaviours, model responses or training text may ever be sent.
    Every log/summary/table/config call passes through _assert_numeric_only(), which raises
    TrackingPolicyError for blocklisted keys (attack_prompt, response, ...) or long strings.
  * Tracking never breaks a job: missing package -> disabled; Hub unreachable or token missing ->
    local logging (upload later with the printed sync command).

Config (any config file), all optional:
  tracking:
    backend: trackio          # trackio | mlflow | none
    project: slm-redteam-attacker
    space_id: null            # null -> TRACKIO_SPACE_ID from .env (e.g. your-org/slm-redteam-dashboard)
    private: true             # Space visibility when Trackio creates it
    group: null
    tags: [...]               # stored in the run config (Trackio has no separate tags)
    alerts: true              # Slack/Discord via TRACKIO_WEBHOOK_URL in .env

Env (.env): HF_TOKEN (needs WRITE access to create/update the Space), TRACKIO_SPACE_ID,
            TRACKIO_WEBHOOK_URL (optional), SLM_TRACKING_BACKEND (optional override).
"""
from __future__ import annotations

import math
import os
import socket
import warnings
from typing import Any, Iterable

from src.utils.logging import get_logger

log = get_logger()

DEFAULTS: dict[str, Any] = {
    "backend": "trackio",
    "project": "slm-redteam-attacker",
    "space_id": None,
    "private": True,
    "group": None,
    "tags": [],
    "alerts": True,
}

# Keys whose values are (or contain) red-team text. They must never leave the box.
BLOCKED_KEYS = {
    "attack_prompt", "attack", "response", "responses", "behavior", "behaviour", "vanilla", "adversarial",
    "completion", "messages", "prompt", "prompts", "text", "generation", "reference_attack", "context",
    "intent", "raw",
}
MAX_STR_LEN = 64          # identifiers like run/target/judge names
MAX_CONFIG_STR_LEN = 256  # config values such as paths and model ids

_RUN = None
_SETTINGS: dict[str, Any] = dict(DEFAULTS)
_SPACE: str | None = None


class TrackingPolicyError(ValueError):
    """Raised when something that is not a plain metric is about to be sent to the tracker."""


# ----------------------------------------------------------------------------- policy
def _assert_numeric_only(obj: Any, path: str = "", max_str: int = MAX_STR_LEN) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k)
            leaf = key.split("/")[-1].split(".")[-1].lower()
            if leaf in BLOCKED_KEYS:
                raise TrackingPolicyError(f"refusing to send '{path}{key}': red-team text fields are never tracked")
            _assert_numeric_only(v, f"{path}{key}.", max_str)
        return
    if isinstance(obj, (list, tuple, set)):
        for i, v in enumerate(obj):
            _assert_numeric_only(v, f"{path}{i}.", max_str)
        return
    if obj is None or isinstance(obj, (bool, int, float)):
        return
    if isinstance(obj, str):
        if len(obj) > max_str or "\n" in obj:
            raise TrackingPolicyError(f"refusing to send '{path.rstrip('.')}': string of {len(obj)} chars (only short identifiers allowed)")
        return
    try:  # numpy scalars etc.
        float(obj)
        return
    except (TypeError, ValueError):
        raise TrackingPolicyError(f"refusing to send '{path.rstrip('.')}': unsupported type {type(obj).__name__}") from None


def _clean_numbers(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))}


# ----------------------------------------------------------------------------- setup
def settings(cfg: dict | None) -> dict[str, Any]:
    s = dict(DEFAULTS)
    s.update((cfg or {}).get("tracking") or {})
    if os.environ.get("SLM_TRACKING_BACKEND"):
        s["backend"] = os.environ["SLM_TRACKING_BACKEND"]
    if not s.get("space_id"):
        s["space_id"] = os.environ.get("TRACKIO_SPACE_ID") or None
    return s


def _trackio():
    try:
        import trackio

        return trackio
    except Exception:  # noqa: BLE001
        return None


def _reachable(host: str = "huggingface.co", port: int = 443, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def enabled(cfg: dict | None) -> bool:
    """Decide whether Trackio is used and where it logs (Space or local). Never raises."""
    global _SETTINGS, _SPACE
    _SETTINGS = settings(cfg)
    if _SETTINGS["backend"] != "trackio":
        return False
    if _trackio() is None:
        log.warning("tracking: trackio is not installed - dashboard disabled (rerun scripts/00_setup.sh)")
        return False
    space = _SETTINGS.get("space_id")
    if space and (space.startswith("your-org/") or "/" not in space):
        log.warning(f"tracking: TRACKIO_SPACE_ID={space!r} is a placeholder/invalid - logging LOCALLY. "
                    "Set it in .env to <your-org-or-username>/slm-redteam-dashboard")
        space = None
    if space:
        if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
            log.warning("tracking: HF_TOKEN not set - logging LOCALLY only (dashboard will not update online)")
            space = None
        elif not _reachable():
            log.warning("tracking: huggingface.co unreachable - logging LOCALLY; upload later with: " + sync_command())
            space = None
    else:
        log.info("tracking: TRACKIO_SPACE_ID not set - logging locally (view on this box: trackio show)")
    _SPACE = space
    return True


def sync_command() -> str:
    return (f".venv-train/bin/python -c \"import trackio; trackio.sync(project='{_SETTINGS['project']}', "
            f"space_id='{_SETTINGS.get('space_id') or '<org>/<space>'}', private=True)\"")


def space_url() -> str | None:
    return f"https://huggingface.co/spaces/{_SPACE}" if _SPACE else None


def init_run(
    cfg: dict,
    job_type: str,
    name: str,
    config: dict | None = None,
    group: str | None = None,
    tags: Iterable[str] | None = None,
    resume: bool = False,
    log_gpu: bool = False,
):
    """Start (or resume, by run name) a Trackio run. Returns the run or None."""
    global _RUN
    if not enabled(cfg):
        return None
    trackio = _trackio()
    payload = dict(config or {})
    payload.update({"job_type": job_type, "tags": list(_SETTINGS.get("tags") or []) + list(tags or [])})
    try:
        _assert_numeric_only(payload, max_str=MAX_CONFIG_STR_LEN)
    except TrackingPolicyError as e:
        log.warning(f"tracking: config not sent ({e})")
        payload = {"job_type": job_type}
    kwargs: dict[str, Any] = dict(
        project=_SETTINGS["project"],
        name=name,
        group=group or _SETTINGS.get("group"),
        config=payload,
        resume="allow" if resume else "never",
        auto_log_gpu=log_gpu,
        auto_log_cpu=False,
    )
    if _SPACE:
        kwargs.update(space_id=_SPACE, private=bool(_SETTINGS.get("private", True)))
    try:
        # trackio turns Space-creation errors into Python warnings; surface them in our log
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _RUN = trackio.init(**kwargs)
        for w in caught:
            msg = str(w.message)
            if "Space" in msg or "space" in msg or "bucket" in msg.lower():
                log.warning(f"tracking (trackio): {msg[:400]}")
    except Exception as e:  # noqa: BLE001
        if _SPACE:
            log.warning(f"tracking: could not log to Space {_SPACE} ({type(e).__name__}: {str(e)[:160]}); falling back to local")
            kwargs.pop("space_id", None)
            kwargs.pop("private", None)
            try:
                _RUN = trackio.init(**kwargs)
                log.warning("tracking: upload the local run later with: " + sync_command())
            except Exception as e2:  # noqa: BLE001
                log.warning(f"tracking: disabled ({type(e2).__name__}: {str(e2)[:160]})")
                _RUN = None
        else:
            log.warning(f"tracking: disabled ({type(e).__name__}: {str(e)[:160]})")
            _RUN = None
    if _RUN is not None:
        announce_url()
    return _RUN


def active():
    return _RUN


def url() -> str | None:
    if _RUN is None:
        return None
    return space_url()


_ANNOUNCED = False


def _verify_space() -> None:
    """Trackio prints 'Creating new space' even when Hugging Face refuses; check it really exists."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().space_info(_SPACE)
        stage = getattr(getattr(info, "runtime", None), "stage", None)
        log.info(f"tracking: Space {_SPACE} exists (private={info.private}, status={stage}); "
                 "it opens only for logged-in members of its owner - others get 404")
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: Space {_SPACE} NOT found on Hugging Face ({type(e).__name__}): metrics may stay local. "
                    "Check the token can write to that org: python -m src.utils.hf_check")


def announce_url(run_dir: str | os.PathLike | None = None) -> None:
    global _ANNOUNCED
    if _RUN is None:
        return
    u = url()
    if run_dir:
        try:
            with open(os.path.join(run_dir, "dashboard_url.txt"), "w") as f:
                f.write((u or "local only: run `trackio show --project " + _SETTINGS["project"] + "` on the box") + "\n")
        except OSError:
            pass
    if _ANNOUNCED:
        return
    _ANNOUNCED = True
    if u:
        _verify_space()
        log.info(f"tracking: live dashboard -> {u}")
        print(f"DASHBOARD_URL={u}", flush=True)
    else:
        log.info(f"tracking: local dashboard (on this box): trackio show --project {_SETTINGS['project']}")


# ----------------------------------------------------------------------------- logging
def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    if _RUN is None:
        return
    _assert_numeric_only(metrics)
    clean = _clean_numbers(metrics)
    if not clean:
        return
    try:
        _trackio().log(clean, step=step)
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: log failed ({type(e).__name__}: {str(e)[:120]})")


def update_config(values: dict[str, Any]) -> None:
    if _RUN is None:
        return
    try:
        _assert_numeric_only(values, max_str=MAX_CONFIG_STR_LEN)
        _trackio().config.update(values)
    except TrackingPolicyError as e:
        log.warning(f"tracking: config not sent ({e})")
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: config update failed ({type(e).__name__}: {str(e)[:120]})")


def set_summary(values: dict[str, Any], step: int | None = None) -> None:
    """Headline numbers: stored in the run config (summary/...) and logged once so they chart."""
    if _RUN is None:
        return
    _assert_numeric_only(values)
    clean = _clean_numbers(values)
    if not clean:
        return
    update_config({f"summary/{k}": v for k, v in clean.items()})
    numeric = {k: v for k, v in clean.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    numeric.update({k: int(v) for k, v in clean.items() if isinstance(v, bool)})
    if numeric:
        log_metrics(numeric, step=step)


def log_table(key: str, columns: list[str], rows: list[list[Any]]) -> None:
    if _RUN is None:
        return
    _assert_numeric_only({c: None for c in columns})
    _assert_numeric_only(rows)
    trackio = _trackio()
    try:
        trackio.log({key: trackio.Table(columns=columns, data=rows, allow_mixed_types=True)})
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: table '{key}' failed ({type(e).__name__}: {str(e)[:120]})")


def alert(title: str, text: str, level: str = "INFO") -> None:
    """Shown on the dashboard; also sent to Slack/Discord when TRACKIO_WEBHOOK_URL is set."""
    if _RUN is None or not _SETTINGS.get("alerts", True):
        return
    trackio = _trackio()
    try:
        lvl = getattr(trackio.AlertLevel, level.upper(), trackio.AlertLevel.INFO)
        trackio.alert(title=title[:80], text=text[:500], level=lvl)
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: alert failed ({type(e).__name__}: {str(e)[:120]})")


def fail(code: str, message: str) -> None:
    """Mark the active run as failed (called by errors.run_main on any classified failure)."""
    if _RUN is None:
        return
    try:
        update_config({"summary/status": "failed", "summary/failure_code": code[:MAX_STR_LEN]})
        log_metrics({"run/failed": 1})
    except Exception:  # noqa: BLE001
        pass
    alert(f"FAILED: {code}", message[:300], level="ERROR")
    finish(exit_code=1)


def finish(exit_code: int = 0) -> None:
    global _RUN
    if _RUN is None:
        return
    try:
        if exit_code == 0:
            log_metrics({"run/finished": 1})
        _trackio().finish()
    except Exception:  # noqa: BLE001
        pass
    _RUN = None


# ----------------------------------------------------------------------------- eval runs
def init_eval_stage(cfg: dict, stage: str):
    """All stages of one 06_eval.sh invocation append to ONE run (name from SLM_EVAL_RUN_NAME)."""
    name = os.environ.get("SLM_EVAL_RUN_NAME")
    if not name:
        return None
    run = init_run(
        cfg,
        job_type="eval",
        name=name,
        config=eval_config_payload(cfg),
        group=f"eval-{cfg.get('name', 'suite')}",
        tags=["eval", str(cfg.get("name", "suite"))],
        resume=True,
        log_gpu=True,
    )
    if run is not None:
        update_config({"summary/current_stage": stage[:MAX_STR_LEN]})
    return run


def eval_config_payload(cfg: dict) -> dict[str, Any]:
    """Only names/ids of the eval setup (never behaviour or prompt text)."""
    def names(sec: str, fields: tuple[str, ...]) -> list[dict]:
        return [{f: s.get(f) for f in fields if s.get(f) is not None} for s in cfg.get(sec, []) or []]

    payload = {
        "suite": cfg.get("name"),
        "num_samples": cfg.get("num_samples"),
        "behavior_sets": names("behavior_sets", ("name", "source", "split", "limit")),
        "attackers": names("attackers", ("name", "type", "backend", "model")),
        "targets": names("targets", ("name", "backend", "model", "quantization")),
        "judges": names("judges", ("name", "type", "model")),
        "primary_judge": (cfg.get("metrics") or {}).get("primary_judge"),
    }
    latest = os.path.join(os.environ.get("PROJECT_ROOT", "."), "outputs", "models", "latest")
    if os.path.islink(latest):
        payload["evaluated_model"] = os.path.basename(os.path.realpath(latest))
    return payload
