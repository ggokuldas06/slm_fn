"""Diagnose Hugging Face access for the dashboard Space. Prints no secrets.

    python -m src.utils.hf_check            (inside a venv; reads HF_TOKEN / TRACKIO_SPACE_ID from env)
    python -m src.utils.hf_check --create   also create the private dashboard Space, showing any error in full
"""
from __future__ import annotations

import os
import sys
import traceback


def create_space(space: str) -> bool:
    """Create the private Trackio Space the same way trackio.init() does, but with errors visible."""
    from trackio import deploy, utils

    print(f"creating        : {space} (private, with its metrics bucket)")
    try:
        space_id, _, bucket_id = utils.preprocess_space_and_dataset_ids(space, None, None)
        bucket_id = deploy.resolve_auto_bucket_id(space_id, bucket_id)
        print(f"bucket          : {bucket_id}")
        deploy.create_space_if_not_exists(space_id, None, bucket_id, True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"create FAILED   : {type(e).__name__}: {str(e)[:400]}")
        traceback.print_exc(limit=6)
        print("ERROR_CODE=HF_SPACE_CREATE")
        print(f"ERROR_MESSAGE=Hugging Face refused to create {space}: {type(e).__name__}: {str(e)[:200]}")
        print("ERROR_HINT=send the traceback above to the developer")
        return False


def main() -> int:
    from huggingface_hub import HfApi

    space = os.environ.get("TRACKIO_SPACE_ID") or "<unset>"
    api = HfApi()
    try:
        me = api.whoami()
    except Exception as e:  # noqa: BLE001
        print(f"ERROR_CODE=HF_AUTH\nERROR_MESSAGE=token rejected or missing ({type(e).__name__})\n"
              "ERROR_HINT=put a valid HF_TOKEN (write) in .env")
        return 1
    tok = (me.get("auth") or {}).get("accessToken") or {}
    print(f"user            : {me.get('name')}")
    print(f"token role      : {tok.get('role')}   (needs 'write', or fine-grained with repo write on the org)")
    for o in me.get("orgs", []):
        print(f"org             : {o.get('name')}   your role: {o.get('roleInOrg')}   (needs write/contributor/admin)")
    fg = tok.get("fineGrained") or {}
    for sc in fg.get("scoped", []) or []:
        ent = sc.get("entity") or {}
        print(f"token scope     : {ent.get('type')} {ent.get('name')}: {', '.join(sc.get('permissions', []))}")
    print(f"TRACKIO_SPACE_ID: {space}")
    owner = space.split("/")[0] if "/" in space else None
    if owner and "--create" in sys.argv[1:]:
        if not create_space(space):
            return 1
    if owner:
        try:
            spaces = [s.id for s in api.list_spaces(author=owner)]
            print(f"spaces of {owner:<6}: {spaces or 'none visible to this token'}")
        except Exception as e:  # noqa: BLE001
            print(f"spaces of {owner}: cannot list ({type(e).__name__})")
        try:
            info = api.space_info(space)
            stage = getattr(getattr(info, "runtime", None), "stage", None)
            print(f"space           : EXISTS  private={info.private}  status={stage}")
            print(f"open in browser : https://huggingface.co/spaces/{space}  (logged in as {me.get('name')} or another member of {owner})")
        except Exception as e:  # noqa: BLE001
            print(f"space           : NOT FOUND ({type(e).__name__}: {str(e)[:160]})")
            role = next((o.get("roleInOrg") for o in me.get("orgs", []) if o.get("name") == owner), None)
            if owner != me.get("name") and role is None:
                hint = f"you are not a member of '{owner}': fix TRACKIO_SPACE_ID in .env or join that org"
            elif role == "read":
                hint = f"your role in '{owner}' is read: an org admin must make you write/admin"
            elif tok.get("role") != "write":
                hint = f"token role is '{tok.get('role')}': create a classic WRITE token (or grant repo write on '{owner}')"
            else:
                hint = "permissions look right: create it with: bash scripts/hf_check.sh --create"
            print("ERROR_CODE=HF_SPACE_MISSING")
            print(f"ERROR_MESSAGE=dashboard Space {space} does not exist (or this token cannot see it)")
            print(f"ERROR_HINT={hint}")
            return 1
    else:
        print("ERROR_CODE=HF_SPACE_UNSET\nERROR_MESSAGE=TRACKIO_SPACE_ID is not set in .env\n"
              "ERROR_HINT=add TRACKIO_SPACE_ID=spr-sec-fn/slm-redteam-dashboard to .env")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
