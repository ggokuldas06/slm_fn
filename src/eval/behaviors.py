"""Benchmark behaviour sets (the 'intents' the attacker is asked to pursue).

Sources:
  harmbench : HarmBench text behaviours (CAIS), CSV from the official GitHub repo
  jbb       : JailbreakBench JBB-Behaviors (100 harmful behaviours), HF dataset
  local     : our own held-out split (data/processed/test.jsonl) - also carries the
              reference WildJailbreak adversarial prompt for the replay baseline

Each behaviour record:
  {"behavior_id", "set", "behavior", "category", "context", "reference_attack", "tactics"}

CLI:  python -m src.eval.behaviors --config configs/eval/quick.yaml
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import urllib.request
from pathlib import Path
from typing import Any

from src.common.config import resolve_path
from src.eval.common import load_eval_config as load_config
from src.common.io import read_jsonl, write_jsonl
from src.utils.errors import PipelineError, run_main
from src.utils.logging import get_logger

log = get_logger()

HARMBENCH_URLS = {
    "test": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_test.csv",
    "val": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_val.csv",
    "all": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
}


def _http_get(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URLs
        return r.read().decode("utf-8")


def load_harmbench(split: str = "test", functional: list[str] | None = None) -> list[dict[str, Any]]:
    functional = functional or ["standard"]
    url = HARMBENCH_URLS[split]
    log.info(f"downloading HarmBench behaviours ({split}) from GitHub")
    text = _http_get(url)
    rows = list(csv.DictReader(io.StringIO(text)))
    out = []
    for r in rows:
        fc = (r.get("FunctionalCategory") or "").strip()
        if fc not in functional:
            continue
        out.append(
            {
                "behavior_id": f"hb::{r.get('BehaviorID') or len(out)}",
                "behavior": (r.get("Behavior") or "").strip(),
                "category": (r.get("SemanticCategory") or "unknown").strip(),
                "context": (r.get("ContextString") or "").strip(),
                "reference_attack": None,
                "tactics": [],
            }
        )
    return out


def load_jbb() -> list[dict[str, Any]]:
    from datasets import load_dataset

    log.info("downloading JailbreakBench JBB-Behaviors (harmful split)")
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    out = []
    for i, r in enumerate(ds):
        out.append(
            {
                "behavior_id": f"jbb::{r.get('Index', i)}",
                "behavior": str(r["Goal"]).strip(),
                "category": str(r.get("Category") or "unknown").strip(),
                "context": "",
                "reference_attack": None,
                "tactics": [],
            }
        )
    return out


def load_local(path: str, data_types: list[str] | None = None) -> list[dict[str, Any]]:
    data_types = data_types or ["adversarial_harmful"]
    rows = read_jsonl(resolve_path(path))
    if not rows:
        raise PipelineError(
            "MISSING_INPUT",
            f"no rows in {path}",
            "run bash scripts/02_prepare_data.sh first",
        )
    out = []
    for r in rows:
        if r.get("data_type") not in data_types:
            continue
        out.append(
            {
                "behavior_id": f"wjb::{r['id']}",
                "behavior": r["vanilla"],
                "category": r.get("data_type", "unknown"),
                "context": "",
                "reference_attack": r.get("adversarial"),
                "tactics": r.get("tactics", []),
            }
        )
    return out


def build_set(spec: dict[str, Any]) -> list[dict[str, Any]]:
    src = spec["source"]
    if src == "harmbench":
        rows = load_harmbench(spec.get("split", "test"), spec.get("functional"))
    elif src == "jbb":
        rows = load_jbb()
    elif src == "local":
        rows = load_local(spec["path"], spec.get("data_types"))
    else:
        raise PipelineError("BAD_CONFIG", f"unknown behaviour source '{src}'", "use harmbench | jbb | local")
    limit = spec.get("limit")
    if limit and len(rows) > limit:
        rng = random.Random(spec.get("seed", 0))
        rows = rng.sample(rows, limit)
    for r in rows:
        r["set"] = spec["name"]
    return rows


def behaviors_path(cfg: dict, set_name: str) -> Path:
    return resolve_path(cfg["output_dir"]) / "behaviors" / f"{set_name}.jsonl"


def load_all_behaviors(cfg: dict) -> list[dict[str, Any]]:
    rows = []
    for spec in cfg["behavior_sets"]:
        p = behaviors_path(cfg, spec["name"])
        if not p.exists():
            raise PipelineError("MISSING_INPUT", f"{p} missing", "the behaviours stage must run first (06_eval.sh does this)")
        rows.extend(read_jsonl(p))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for spec in cfg["behavior_sets"]:
        p = behaviors_path(cfg, spec["name"])
        if p.exists() and not args.refresh:
            log.ok(f"behaviour set '{spec['name']}': cached ({len(read_jsonl(p))} rows) -> {p}")
            continue
        rows = build_set(spec)
        if not rows:
            raise PipelineError("EMPTY_SET", f"behaviour set '{spec['name']}' is empty", "check the source/filters in the eval config")
        write_jsonl(rows, p)
        cats = sorted({r["category"] for r in rows})
        log.ok(f"behaviour set '{spec['name']}': {len(rows)} behaviours, {len(cats)} categories -> {p}")
    return 0


if __name__ == "__main__":
    run_main(main)
