"""Print the names in an eval config so bash can loop over them.

  python -m src.eval.plan --config configs/eval/quick.yaml attackers
  python -m src.eval.plan --config configs/eval/quick.yaml model_repos
"""
from __future__ import annotations

import argparse
import sys

from src.eval.common import load_eval_config as load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("section", choices=["attackers", "targets", "judges", "intent_judges", "model_repos"])
    args = ap.parse_args()
    # stdout is parsed by 06_eval.sh as a list of names: send every log line (e.g. the
    # "skipping remote models" warning) to stderr so it can never be read as a name.
    import logging

    for lg in (logging.getLogger(), *[logging.getLogger(n) for n in logging.root.manager.loggerDict]):
        for h in getattr(lg, "handlers", []):
            if isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stdout:
                h.setStream(sys.stderr)
    cfg = load_config(args.config)
    if args.section == "model_repos":
        # HF model ids used by local backends (for preflight access checks)
        seen = []
        for sec in ("attackers", "targets", "judges", "intent_judges"):
            for s in cfg.get(sec, []) or []:
                m = s.get("model", "")
                if s.get("backend", "vllm") in ("vllm", "hf") and "/" in m and not m.startswith(("outputs/", "/", ".")) and m not in seen:
                    seen.append(m)
        print("\n".join(seen))
        return 0
    for s in cfg.get(args.section, []) or []:
        if s.get("enabled", True):
            print(s["name"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
