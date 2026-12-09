"""Check the W&B dashboard setup end to end. Prints no secrets.

    python -m src.utils.wandb_check            key, user, teams, target project
    python -m src.utils.wandb_check --test     also send one tiny numbers-only test run (name: connection-test)
"""
from __future__ import annotations

import os
import sys


def fail(code: str, msg: str, hint: str) -> int:
    print(f"ERROR_CODE={code}\nERROR_MESSAGE={msg}\nERROR_HINT={hint}")
    return 1


def main() -> int:
    key = os.environ.get("WANDB_API_KEY", "").strip()
    if not key:
        return fail("WANDB_KEY_MISSING", "WANDB_API_KEY is not set in .env", "copy your key from https://wandb.ai/authorize into .env as WANDB_API_KEY=...")
    print(f"key             : set ({len(key)} chars)")
    try:
        import wandb
    except ImportError:
        return fail("IMPORT_ERROR", "wandb is not installed in this venv", "rerun bash scripts/00_setup.sh")
    print(f"wandb version   : {wandb.__version__}")
    try:
        api = wandb.Api(api_key=key, timeout=30)
        viewer = api.viewer
    except Exception as e:  # noqa: BLE001
        msg = str(e)[:200]
        if "401" in msg or "nauthorized" in msg or "invalid" in msg.lower():
            return fail("WANDB_KEY_INVALID", f"W&B rejected the key ({type(e).__name__})", "create a new key at https://wandb.ai/authorize and update .env")
        return fail("WANDB_UNREACHABLE", f"cannot reach W&B ({type(e).__name__}: {msg})", "check internet/proxy: curl -sI https://api.wandb.ai")
    user = getattr(viewer, "username", None) or "?"
    teams = list(getattr(viewer, "teams", None) or [])
    entity = os.environ.get("WANDB_ENTITY") or getattr(viewer, "entity", None) or user
    project = os.environ.get("WANDB_PROJECT") or "slm-redteam-attacker"
    print(f"user            : {user}")
    print(f"teams           : {teams or 'none'}")
    print(f"logging to      : {entity}/{project}")
    if os.environ.get("WANDB_ENTITY") and entity not in teams and entity != user:
        return fail("WANDB_ENTITY", f"WANDB_ENTITY={entity} is not your user or one of your teams {teams}", "fix or remove WANDB_ENTITY in .env")
    print(f"project page    : https://wandb.ai/{entity}/{project}")

    if "--test" in sys.argv[1:]:
        from src.utils import tracking

        run = tracking.init_run({"tracking": {"backend": "wandb", "project": project}}, job_type="check",
                                name="connection-test", tags=["check"])
        if run is None or tracking.url() is None:
            tracking.finish()
            return fail("WANDB_INIT", "could not start an online W&B run (see warnings above)", "send this output to the developer")
        for i in range(1, 4):
            tracking.log_metrics({"check/value": float(i)}, step=i)
        print(f"test run        : {tracking.url()}")
        tracking.finish()
        print("test run        : OK (delete 'connection-test' in the W&B UI whenever you like)")
    print("visibility      : open the project page > Overview > set Project visibility = Private")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
