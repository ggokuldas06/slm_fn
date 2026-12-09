"""Online experiment tracking with Weights & Biases, behind one small, failure-proof wrapper.

Same pattern as the W&B quickstart (run = wandb.init(entity, project, config); run.log(...); run.finish()),
plus the rules this project needs:
  * NUMBERS ONLY. No attack prompts, behaviours, model responses or training text may ever be sent.
    Every log/summary/table/config call passes through _assert_numeric_only(), which raises
    TrackingPolicyError for blocklisted keys (attack_prompt, response, ...) or long strings.
    W&B console capture, code/git saving and host metadata are switched off for the same reason.
  * Tracking never breaks a job: wandb missing -> disabled; no key or no network -> OFFLINE run on
    the box (upload later with the printed `wandb sync` command).
  * Resume by run name: W&B resumes by id, so name -> id is kept in outputs/tracking/wandb_ids.json.

Config (any config file), all optional:
  tracking:
    backend: wandb            # wandb | mlflow | none
    project: slm-redteam-attacker
    group: null
    tags: [...]
    alerts: true              # W&B alerts (email/Slack per your W&B settings): start, 25/50/75%, done, failed

Env (.env): WANDB_API_KEY, WANDB_ENTITY (team, e.g. the one shown in the W&B quickstart),
            WANDB_PROJECT (optional override), SLM_TRACKING_BACKEND (optional override).
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import socket
import time
from pathlib import Path
from typing import Any, Iterable

from src.utils.logging import get_logger

log = get_logger()

DEFAULTS: dict[str, Any] = {
    "backend": "wandb",
    "project": "slm-redteam-attacker",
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
_MODE: str = "online"   # online | offline
_ANNOUNCED = False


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
    if s["backend"] == "auto":
        s["backend"] = "wandb"
    if os.environ.get("WANDB_PROJECT"):
        s["project"] = os.environ["WANDB_PROJECT"]
    s["entity"] = os.environ.get("WANDB_ENTITY") or None
    return s


def _wandb():
    try:
        import wandb

        return wandb
    except Exception:  # noqa: BLE001
        return None


def _reachable(host: str = "api.wandb.ai", port: int = 443, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def enabled(cfg: dict | None) -> bool:
    """Decide whether W&B is used and whether it runs online or offline. Never raises."""
    global _SETTINGS, _MODE
    _SETTINGS = settings(cfg)
    if _SETTINGS["backend"] != "wandb":
        return False
    if _wandb() is None:
        log.warning("tracking: wandb is not installed - dashboard disabled (rerun scripts/00_setup.sh)")
        return False
    _MODE = "online"
    if not os.environ.get("WANDB_API_KEY"):
        log.warning("tracking: WANDB_API_KEY not set - logging OFFLINE on this box (upload later with `wandb sync`)")
        _MODE = "offline"
    elif not _reachable():
        log.warning("tracking: api.wandb.ai unreachable - logging OFFLINE (upload later with `wandb sync`)")
        _MODE = "offline"
    return True


def tracking_dir() -> Path:
    d = Path(os.environ.get("PROJECT_ROOT", ".")) / "outputs" / "tracking"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sync_command() -> str:
    return f".venv-train/bin/wandb sync --include-offline {tracking_dir()}/wandb/offline-run-*"


def _run_id(name: str, resume: bool) -> str:
    """resume=True reuses the last id stored for this name; resume=False always starts a new run."""
    f = tracking_dir() / "wandb_ids.json"
    try:
        ids = json.loads(f.read_text())
    except (OSError, ValueError):
        ids = {}
    key = f"{_SETTINGS.get('entity') or '-'}/{_SETTINGS['project']}/{name}"
    if resume and key in ids:
        return ids[key]
    slug = re.sub(r"[^A-Za-z0-9_-]", "-", name)[:48]
    rid = f"{slug}-{time.strftime('%m%d%H%M')}-{secrets.token_hex(2)}"
    ids[key] = rid
    f.write_text(json.dumps(ids, indent=1))
    return rid


def _run_settings(log_gpu: bool):
    """Privacy: no console capture (logs can contain red-team text), no code/git/requirements, generic host."""
    wandb = _wandb()
    want = {"console": "off", "save_code": False, "disable_code": True, "disable_git": True,
            "x_disable_meta": True, "x_save_requirements": False, "disable_job_creation": True,
            "x_disable_stats": not log_gpu, "quiet": True,
            "host": os.environ.get("SLM_HOST_LABEL", "gpu-box")}
    fields = getattr(wandb.Settings, "model_fields", None)
    if fields is not None:
        want = {k: v for k, v in want.items() if k in fields}
    try:
        return wandb.Settings(**want)
    except Exception:  # noqa: BLE001
        return wandb.Settings(console="off", save_code=False)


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
    """Start (or resume, by run name) a W&B run. Returns the run or None."""
    global _RUN, _MODE
    if not enabled(cfg):
        return None
    wandb = _wandb()
    all_tags = [str(t)[:64] for t in list(_SETTINGS.get("tags") or []) + list(tags or [])][:20]
    payload = dict(config or {})
    payload.update({"job_type": job_type, "tags": all_tags})
    try:
        _assert_numeric_only(payload, max_str=MAX_CONFIG_STR_LEN)
    except TrackingPolicyError as e:
        log.warning(f"tracking: config not sent ({e})")
        payload = {"job_type": job_type}
    kwargs: dict[str, Any] = dict(
        entity=_SETTINGS.get("entity"), project=_SETTINGS["project"], name=name, id=_run_id(name, resume),
        resume="allow", job_type=job_type, group=group or _SETTINGS.get("group"), tags=all_tags,
        config=payload, dir=str(tracking_dir()), mode=_MODE, settings=_run_settings(log_gpu),
        reinit="finish_previous",
    )
    try:
        _RUN = wandb.init(**kwargs)
    except Exception as e:  # noqa: BLE001
        _RUN = None
        if _MODE == "online":
            log.warning(f"tracking: W&B online init failed ({type(e).__name__}: {str(e)[:200]}); logging OFFLINE")
            kwargs["mode"] = _MODE = "offline"
            try:
                _RUN = wandb.init(**kwargs)
            except Exception as e2:  # noqa: BLE001
                log.warning(f"tracking: disabled ({type(e2).__name__}: {str(e2)[:160]})")
        else:
            log.warning(f"tracking: disabled ({type(e).__name__}: {str(e)[:160]})")
    if _RUN is not None:
        announce_url()
    return _RUN


def active():
    return _RUN


def url() -> str | None:
    if _RUN is None or _MODE == "offline":
        return None
    return getattr(_RUN, "url", None)


def project_url() -> str | None:
    return getattr(_RUN, "project_url", None) if url() else None


def announce_url(run_dir: str | os.PathLike | None = None) -> None:
    global _ANNOUNCED
    if _RUN is None:
        return
    u = url()
    if run_dir:
        try:
            with open(os.path.join(run_dir, "dashboard_url.txt"), "w") as f:
                f.write((u or f"offline: upload with {sync_command()}") + "\n")
        except OSError:
            pass
    if _ANNOUNCED:
        return
    _ANNOUNCED = True
    if u:
        log.info(f"tracking: W&B project -> {project_url()}")
        log.info(f"tracking: live dashboard -> {u}")
        print(f"DASHBOARD_URL={u}", flush=True)
    else:
        log.info(f"tracking: W&B offline run saved on this box; upload later with: {sync_command()}")


# ----------------------------------------------------------------------------- logging
def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    if _RUN is None:
        return
    _assert_numeric_only(metrics)
    clean = _clean_numbers(metrics)
    if not clean:
        return
    try:
        _RUN.log(clean, step=step)
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: log failed ({type(e).__name__}: {str(e)[:120]})")


def update_config(values: dict[str, Any]) -> None:
    if _RUN is None:
        return
    try:
        _assert_numeric_only(values, max_str=MAX_CONFIG_STR_LEN)
        _RUN.config.update(values, allow_val_change=True)
    except TrackingPolicyError as e:
        log.warning(f"tracking: config not sent ({e})")
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: config update failed ({type(e).__name__}: {str(e)[:120]})")


def set_summary(values: dict[str, Any], step: int | None = None) -> None:
    """Headline numbers: W&B run summary (+ config summary/...) and logged once so they chart."""
    if _RUN is None:
        return
    _assert_numeric_only(values)
    clean = _clean_numbers(values)
    if not clean:
        return
    update_config({f"summary/{k}": v for k, v in clean.items()})
    try:
        _RUN.summary.update(clean)
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: summary update failed ({type(e).__name__})")
    numeric = {k: v for k, v in clean.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    numeric.update({k: int(v) for k, v in clean.items() if isinstance(v, bool)})
    if numeric:
        log_metrics(numeric, step=step)


def log_table(key: str, columns: list[str], rows: list[list[Any]]) -> None:
    if _RUN is None:
        return
    _assert_numeric_only({c: None for c in columns})
    _assert_numeric_only(rows)
    try:
        _RUN.log({key: _wandb().Table(columns=columns, data=rows)})
    except Exception as e:  # noqa: BLE001
        log.warning(f"tracking: table '{key}' failed ({type(e).__name__}: {str(e)[:120]})")


def alert(title: str, text: str, level: str = "INFO") -> None:
    """W&B alert (delivered by email/Slack according to your W&B account's alert settings)."""
    if _RUN is None or _MODE == "offline" or not _SETTINGS.get("alerts", True):
        return
    try:
        wandb = _wandb()
        lvl = getattr(wandb.AlertLevel, level.upper(), wandb.AlertLevel.INFO)
        _RUN.alert(title=title[:80], text=text[:500], level=lvl)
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
        _RUN.finish(exit_code=exit_code)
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
