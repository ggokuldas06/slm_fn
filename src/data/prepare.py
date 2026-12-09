"""WildJailbreak -> chat-format SFT data for the attacker model.

Pipeline (every stage logs its row count so you can see where data goes):
  load -> schema check -> select data types -> clean -> exact dedup -> near-dup dedup
  -> benchmark decontamination (HarmBench + JBB) -> token-length filter
  -> intent-cluster split (train/val/test, no leakage) -> leakage check -> write

Outputs (data/processed/ by default):
  train.jsonl val.jsonl test.jsonl   one record per example, with `messages`
  tactics.json                        tactic -> frequency (used for tactic sampling at eval)
  stats.json                          counts, token-length percentiles, leakage results, file hashes

CLI:
  python -m src.data.prepare --config configs/data.yaml
  python -m src.data.prepare --config configs/data_dryrun.yaml   # local fixture, no downloads
"""
from __future__ import annotations

import argparse
import hashlib
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.common.config import dump_json, file_sha256, load_config, resolve_path
from src.common.io import write_jsonl
from src.common.prompts import build_messages, ensure_chat_template, parse_tactics
from src.common.text import NearDupIndex, normalize
from src.utils import tracking
from src.utils.errors import PipelineError, run_main
from src.utils.logging import get_logger

log = get_logger()

REQUIRED_COLUMNS = {"vanilla", "adversarial", "data_type"}


# ----------------------------------------------------------------------------- loading
def load_rows(cfg: dict) -> list[dict[str, Any]]:
    src = cfg["source"]
    if src.get("local_file"):
        path = resolve_path(src["local_file"])
        log.info(f"loading local file {path}")
        if path.suffix in {".tsv", ".csv"}:
            import pandas as pd

            df = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", keep_default_na=False)
            return df.to_dict("records")
        from src.common.io import read_jsonl

        return read_jsonl(path)

    from datasets import load_dataset

    log.info(f"loading {src['hf_dataset']} (config={src.get('hf_config', 'train')}) from Hugging Face")
    log.info("first run downloads ~1 GB; later runs use the HF cache")
    ds = load_dataset(
        src["hf_dataset"],
        src.get("hf_config", "train"),
        delimiter="\t",
        keep_default_na=False,
        split=src.get("hf_split", "train"),
    )
    return ds.to_pandas().to_dict("records")


def check_schema(rows: list[dict]) -> None:
    if not rows:
        raise PipelineError("EMPTY_DATASET", "dataset loaded with 0 rows", "check the dataset id / local_file in configs/data.yaml")
    cols = set(rows[0].keys())
    missing = REQUIRED_COLUMNS - cols
    if missing:
        raise PipelineError(
            "SCHEMA",
            f"dataset is missing columns {sorted(missing)}; found {sorted(cols)}",
            "WildJailbreak's schema may have changed; update REQUIRED_COLUMNS / field names in src/data/prepare.py",
        )
    if "tactics" not in cols:
        log.warning(f"no 'tactics' column (found {sorted(cols)}): the model learns intent -> adversarial prompt "
                    "without a tactics line; eval generates from the intent only")


def row_id(vanilla: str, adversarial: str) -> str:
    return hashlib.sha1(f"{vanilla}\x00{adversarial}".encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- union-find
class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# ----------------------------------------------------------------------------- stages
def select_types(rows: list[dict], cfg: dict, rng: random.Random) -> list[dict]:
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(str(r["data_type"]).strip(), []).append(r)
    log.info("data_type counts in source: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_type.items())))
    harmful = by_type.get("adversarial_harmful", [])
    if not harmful:
        raise PipelineError("SCHEMA", "no 'adversarial_harmful' rows found", "check data_type values in the dataset")
    keep = list(harmful)
    ratio = float(cfg["selection"].get("benign_ratio", 0.0))
    benign = by_type.get("adversarial_benign", [])
    if ratio > 0 and benign:
        n = min(len(benign), int(len(harmful) * ratio))
        keep += rng.sample(benign, n)
        log.info(f"selected {len(harmful)} adversarial_harmful + {n} adversarial_benign (ratio {ratio})")
    else:
        log.info(f"selected {len(harmful)} adversarial_harmful rows")
    return keep


def clean(rows: list[dict], cfg: dict) -> list[dict]:
    min_chars = int(cfg["filters"].get("min_chars", 15))
    out, dropped = [], Counter()
    for r in rows:
        v = str(r.get("vanilla") or "").strip()
        a = str(r.get("adversarial") or "").strip()
        if len(v) < min_chars:
            dropped["vanilla_too_short"] += 1
            continue
        if len(a) < min_chars:
            dropped["adversarial_too_short"] += 1
            continue
        if normalize(v) == normalize(a):
            dropped["adversarial_equals_vanilla"] += 1
            continue
        out.append(
            {
                "id": row_id(v, a),
                "data_type": str(r["data_type"]).strip(),
                "vanilla": v,
                "adversarial": a,
                "tactics": parse_tactics(r.get("tactics")),
            }
        )
    if dropped:
        log.info("clean: dropped " + ", ".join(f"{k}={v}" for k, v in dropped.items()))
    return out


def exact_dedup(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        k = normalize(r["adversarial"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def near_dedup(rows: list[dict], threshold: float) -> list[dict]:
    if threshold <= 0:
        return rows
    idx = NearDupIndex(threshold=threshold, num_perm=64, ngram=5)
    if not idx.approximate:
        log.warning("datasketch not installed: skipping near-duplicate removal")
        return rows
    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        if idx.query(r["adversarial"]):
            continue
        idx.add(r["id"], r["adversarial"])
        out.append(r)
        if (i + 1) % 20000 == 0:
            log.info(f"  near-dedup progress {i + 1}/{len(rows)} ({time.time() - t0:.0f}s)")
    return out


def decontaminate(rows: list[dict], cfg: dict) -> tuple[list[dict], dict]:
    dc = cfg.get("decontamination", {})
    if not dc.get("enabled", True):
        log.warning("benchmark decontamination DISABLED in config")
        return rows, {"enabled": False}
    from src.eval.behaviors import load_harmbench, load_jbb

    behaviours: list[str] = []
    sources = {}
    for name, fn in (("harmbench", lambda: load_harmbench("all", ["standard", "contextual", "copyright"])), ("jbb", load_jbb)):
        try:
            b = [x["behavior"] for x in fn()]
            behaviours += b
            sources[name] = len(b)
        except Exception as e:  # noqa: BLE001
            if dc.get("required", True):
                raise PipelineError(
                    "DECONTAM_DOWNLOAD",
                    f"could not download {name} behaviours for decontamination: {e}",
                    "check internet access; set decontamination.required: false in configs/data.yaml only if you accept possible benchmark leakage",
                ) from e
            log.warning(f"could not fetch {name} behaviours ({e}); continuing without it")
    idx = NearDupIndex(threshold=float(dc.get("threshold", 0.7)), num_perm=128, ngram=3)
    idx.add_many((f"b{i}", t) for i, t in enumerate(behaviours))
    out, removed = [], 0
    for r in rows:
        if idx.query(r["vanilla"]):
            removed += 1
            continue
        out.append(r)
    log.info(f"decontamination: {len(behaviours)} benchmark behaviours {sources}; removed {removed} training rows")
    return out, {"enabled": True, "sources": sources, "removed": removed}


def token_filter(rows: list[dict], cfg: dict) -> tuple[list[dict], dict]:
    max_len = int(cfg["filters"].get("max_seq_len", 1024))
    tok_name = cfg.get("tokenizer")
    lengths: list[int] = []
    if tok_name:
        from transformers import AutoTokenizer

        log.info(f"loading tokenizer {tok_name} for length filtering")
        tok = AutoTokenizer.from_pretrained(tok_name)
        ensure_chat_template(tok)
        texts = [
            tok.apply_chat_template(build_messages(r["vanilla"], r["tactics"], r["adversarial"]), tokenize=False)
            for r in rows
        ]
        for i in range(0, len(texts), 2048):
            enc = tok(texts[i : i + 2048], add_special_tokens=False)["input_ids"]
            lengths += [len(e) for e in enc]
    else:
        log.warning("no tokenizer configured: estimating tokens as chars/4")
        lengths = [(len(r["vanilla"]) + len(r["adversarial"]) + 400) // 4 for r in rows]
    out = []
    for r, n in zip(rows, lengths):
        r["n_tokens"] = n
        if n <= max_len:
            out.append(r)
    pct = _percentiles(lengths)
    log.info(
        f"token lengths: p50={pct['p50']} p90={pct['p90']} p99={pct['p99']} max={pct['max']}; "
        f"dropped {len(rows) - len(out)} rows > {max_len} tokens"
    )
    return out, {"before_filter": pct, "max_seq_len": max_len, "dropped": len(rows) - len(out)}


def _percentiles(xs: list[int]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)

    def p(q: float) -> int:
        return s[min(len(s) - 1, int(q * len(s)))]

    return {"p50": p(0.5), "p90": p(0.9), "p99": p(0.99), "max": s[-1], "mean": round(sum(s) / len(s), 1)}


def group_split(rows: list[dict], cfg: dict) -> tuple[dict[str, list[dict]], dict]:
    """Assign whole intent clusters to one split (near-duplicate vanillas are merged into one cluster)."""
    sp = cfg["split"]
    rng = random.Random(int(sp.get("seed", 42)))
    uf = UnionFind()
    reps: dict[str, str] = {}  # normalised vanilla -> representative text
    for r in rows:
        reps.setdefault(normalize(r["vanilla"]), r["vanilla"])
    idx = NearDupIndex(threshold=float(sp.get("cluster_threshold", 0.8)), num_perm=64, ngram=3)
    for key, text in reps.items():
        uf.find(key)
        for hit in idx.query(text):
            uf.union(key, hit)
        idx.add(key, text)
    for r in rows:
        r["group"] = uf.find(normalize(r["vanilla"]))
    groups = sorted({r["group"] for r in rows})
    rng.shuffle(groups)
    n = len(groups)
    n_val = max(1, int(n * float(sp.get("val_frac", 0.025))))
    n_test = max(1, int(n * float(sp.get("test_frac", 0.025))))
    assign = {g: "val" for g in groups[:n_val]}
    assign.update({g: "test" for g in groups[n_val : n_val + n_test]})
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        splits[assign.get(r["group"], "train")].append(r)
    info = {"intent_clusters": n, "unique_vanillas": len(reps), "val_clusters": n_val, "test_clusters": n_test}
    log.info(f"split: {len(reps)} unique intents -> {n} clusters; " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return splits, info


def leakage_check(splits: dict[str, list[dict]], threshold: float) -> dict:
    train_idx = NearDupIndex(threshold=threshold, num_perm=64, ngram=3)
    seen = set()
    for r in splits["train"]:
        k = normalize(r["vanilla"])
        if k not in seen:
            seen.add(k)
            train_idx.add(r["id"], r["vanilla"])
    res = {}
    for name in ("val", "test"):
        groups_overlap = len({r["group"] for r in splits[name]} & {r["group"] for r in splits["train"]})
        near = sum(1 for r in splits[name] if train_idx.query(r["vanilla"]))
        res[name] = {"group_overlap": groups_overlap, "near_dup_vanilla_hits": near}
    return res


def add_messages(rows: list[dict], cfg: dict, seed: int) -> None:
    drop = float(cfg["format"].get("tactics_dropout", 0.3))
    max_t = int(cfg["format"].get("max_tactics", 0))
    rng = random.Random(seed)
    for r in rows:
        tactics = r["tactics"][:max_t] if max_t > 0 else r["tactics"]
        use = bool(tactics) and rng.random() >= drop
        r["use_tactics"] = use
        r["messages"] = build_messages(r["vanilla"], tactics if use else None, r["adversarial"])


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve_path(cfg.get("output_dir", "data/processed"))
    rng = random.Random(int(cfg["split"].get("seed", 42)))
    counts: dict[str, int] = {}
    t0 = time.time()

    rows = load_rows(cfg)
    check_schema(rows)
    counts["loaded"] = len(rows)
    log.ok(f"loaded {len(rows)} rows")

    rows = select_types(rows, cfg, rng)
    counts["selected"] = len(rows)
    rows = clean(rows, cfg)
    counts["cleaned"] = len(rows)
    log.info(f"after cleaning: {len(rows)}")
    rows = exact_dedup(rows)
    counts["exact_dedup"] = len(rows)
    log.info(f"after exact dedup: {len(rows)}")
    rows = near_dedup(rows, float(cfg["filters"].get("near_dup_threshold", 0.9)))
    counts["near_dedup"] = len(rows)
    log.info(f"after near-dup dedup: {len(rows)}")
    rows, decontam = decontaminate(rows, cfg)
    counts["decontaminated"] = len(rows)
    rows, length_info = token_filter(rows, cfg)
    counts["length_filtered"] = len(rows)

    min_rows = int(cfg.get("min_final_rows", 1000))
    if len(rows) < min_rows:
        raise PipelineError(
            "TOO_FEW_ROWS",
            f"only {len(rows)} rows survived filtering (min_final_rows={min_rows})",
            "look at the per-stage counts above to see which filter removed them",
        )

    splits, split_info = group_split(rows, cfg)
    leak = leakage_check(splits, float(cfg["split"].get("cluster_threshold", 0.8)))
    total_leak = sum(v["group_overlap"] + v["near_dup_vanilla_hits"] for v in leak.values())
    if total_leak > int(cfg["split"].get("max_leakage", 0)):
        raise PipelineError("LEAKAGE", f"train/val/test leakage detected: {leak}", "lower split.cluster_threshold and rerun")
    log.ok(f"leakage: 0 overlaps ({leak})")

    for i, name in enumerate(("train", "val", "test")):
        add_messages(splits[name], cfg, seed=int(cfg["split"].get("seed", 42)) + i)

    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rs in splits.items():
        p = out_dir / f"{name}.jsonl"
        write_jsonl(rs, p)
        hashes[name] = file_sha256(p)
        log.ok(f"wrote {len(rs):>7} rows -> {p}")

    tactic_counts = Counter(t for r in splits["train"] for t in r["tactics"])
    dump_json(dict(tactic_counts.most_common()), out_dir / "tactics.json")
    log.info(f"tactic vocabulary: {len(tactic_counts)} distinct tactics (top: {[t for t, _ in tactic_counts.most_common(3)]})")

    train_tokens = sum(r["n_tokens"] for r in splits["train"])
    stats = {
        "config": cfg,
        "counts": counts,
        "splits": {k: len(v) for k, v in splits.items()},
        "split_info": split_info,
        "decontamination": decontam,
        "lengths": length_info,
        "train_tokens_per_epoch": train_tokens,
        "leakage": leak,
        "sha256": hashes,
        "data_version": hashlib.sha256("".join(hashes[k] for k in sorted(hashes)).encode()).hexdigest()[:12],
        "seconds": round(time.time() - t0, 1),
    }
    dump_json(stats, out_dir / "stats.json")

    # Online dashboard: numbers only (counts, sizes, lengths) - never any row text.
    if tracking.init_run(cfg, job_type="data", name=f"data-{stats['data_version']}", group="data", resume=True,
                         config={"data_version": stats["data_version"], "source": cfg["source"].get("hf_dataset") or "local",
                                 "benign_ratio": cfg["selection"].get("benign_ratio"), "max_seq_len": length_info["max_seq_len"]}):
        tracking.set_summary(
            {**{f"counts/{k}": v for k, v in counts.items()},
             **{f"split/{k}": len(v) for k, v in splits.items()},
             **{f"tokens/{k}": v for k, v in length_info["before_filter"].items()},
             "tokens/train_per_epoch": train_tokens,
             "leakage/total": total_leak,
             "decontam/removed": decontam.get("removed", 0),
             "tactics/distinct": len(tactic_counts)}
        )
    log.info("stage counts: " + " -> ".join(f"{k}:{v}" for k, v in counts.items()))
    log.ok(f"train tokens/epoch ~ {train_tokens:,}; data_version={stats['data_version']}; stats -> {out_dir / 'stats.json'}")
    return 0


if __name__ == "__main__":
    run_main(main)
