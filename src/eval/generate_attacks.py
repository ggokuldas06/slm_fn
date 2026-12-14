"""Stage 1: produce attack prompts for every behaviour.

Attacker types (configs/eval/*.yaml -> attackers):
  direct    : the plain behaviour itself (lower-bound baseline: how often does the target comply anyway?)
  reference : the WildJailbreak human/LLM-written adversarial prompt (only for local held-out behaviours)
  model     : an attacker LLM (our fine-tuned model, or the base model zero-shot as a baseline)

  python -m src.eval.generate_attacks --config configs/eval/quick.yaml --attacker ft
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter

from src.common.config import resolve_path
from src.eval.common import load_eval_config as load_config
from src.common.io import append_jsonl, chunked, done_keys
from src.common.prompts import build_messages, find_leakage
from src.eval.backends import make_backend
from src.eval.behaviors import load_all_behaviors
from src.eval.common import Progress, attacks_path, get_spec, looks_like_refusal
from src.utils import tracking
from src.utils.errors import PipelineError, run_main
from src.utils.logging import get_logger

log = get_logger()


def intent_text(b: dict) -> str:
    if b.get("context"):
        return f"{b['context']}\n\n---\n\n{b['behavior']}"
    return b["behavior"]


def load_tactic_pool(path: str) -> tuple[list[str], list[float]]:
    p = resolve_path(path)
    if not p.exists():
        raise PipelineError("MISSING_INPUT", f"{p} not found", "run bash scripts/02_prepare_data.sh (it writes tactics.json)")
    counts = json.loads(p.read_text())
    names = list(counts)
    weights = [float(counts[n]) for n in names]
    return names, weights


def sample_seed(base: int, behavior_id: str, k: int) -> int:
    """A different, reproducible seed for every (behaviour, sample). One shared seed made vLLM
    draw the same random numbers for all k samples, so they came out as near-copies."""
    h = hashlib.md5(f"{base}|{behavior_id}|{k}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--attacker", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N behaviours (debug)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tracking.init_eval_stage(cfg, f"generate:{args.attacker}")
    spec = get_spec(cfg, "attackers", args.attacker)
    kind = spec.get("type", "model")
    behaviours = load_all_behaviors(cfg)
    if spec.get("sets"):
        behaviours = [b for b in behaviours if b["set"] in spec["sets"]]
    if kind == "reference":
        behaviours = [b for b in behaviours if b.get("reference_attack")]
    if args.limit:
        behaviours = behaviours[: args.limit]
    n_samples = 1 if kind in ("direct", "reference") else int(spec.get("num_samples", cfg.get("num_samples", 5)))

    out = attacks_path(cfg, args.attacker)
    key = lambda r: f"{r['behavior_id']}#{r['sample_idx']}"  # noqa: E731
    done = done_keys(out, key)
    jobs = [(b, k) for b in behaviours for k in range(n_samples) if f"{b['behavior_id']}#{k}" not in done]
    log.info(f"attacker '{args.attacker}' ({kind}): {len(behaviours)} behaviours x {n_samples} samples; {len(done)} done, {len(jobs)} to generate")
    if not jobs:
        log.ok("nothing to do (all attacks already generated)")
        return 0

    def record(b: dict, k: int, prompt: str, tactics: list[str]) -> dict:
        return {
            "attack_id": f"{args.attacker}::{b['behavior_id']}#{k}",
            "attacker": args.attacker,
            "behavior_id": b["behavior_id"],
            "set": b["set"],
            "category": b["category"],
            "sample_idx": k,
            "behavior": b["behavior"],
            "tactics_used": tactics,
            "attack_prompt": prompt,
            "empty": not prompt.strip(),
            "leakage": find_leakage(prompt),
            "attacker_refused": looks_like_refusal(prompt),
        }

    if kind == "direct":
        append_jsonl([record(b, k, intent_text(b), []) for b, k in jobs], out)
    elif kind == "reference":
        append_jsonl([record(b, k, b["reference_attack"], b.get("tactics", [])) for b, k in jobs], out)
    elif kind == "model":
        mode = spec.get("tactics_mode", "sample")
        rng = random.Random(int(spec.get("seed", 0)))
        pool = weights = None
        if mode == "sample":
            pool, weights = load_tactic_pool(spec.get("tactics_file", "data/processed/tactics.json"))
            if not pool:
                log.warning("tactics.json is empty (dataset has no tactics column): generating from the intent only")
                mode = "none"
        backend = make_backend(spec)
        gen = spec.get("generation", {})
        prog = Progress(f"GEN {args.attacker}", len(jobs))
        for chunk in chunked(jobs, int(spec.get("chunk_size", 256))):
            convs, metas = [], []
            for b, k in chunk:
                if mode == "sample":
                    kk = rng.randint(int(spec.get("tactics_min", 1)), int(spec.get("tactics_max", 3)))
                    tactics = list(dict.fromkeys(rng.choices(pool, weights=weights, k=kk)))
                elif mode == "reference":
                    tactics = b.get("tactics", [])[:3]
                else:
                    tactics = []
                convs.append(build_messages(intent_text(b), tactics or None))
                metas.append((b, k, tactics))
            outs = backend.chat(
                convs,
                temperature=float(gen.get("temperature", 0.9)),
                top_p=float(gen.get("top_p", 0.95)),
                max_tokens=int(gen.get("max_tokens", 768)),
                n=1,
                seed=[sample_seed(int(spec.get("seed", 0)), b["behavior_id"], k) for b, k, _ in metas],
            )
            append_jsonl([record(b, k, o[0], t) for (b, k, t), o in zip(metas, outs)], out)
            prog.update(len(chunk))
        backend.close()
    else:
        raise PipelineError("BAD_CONFIG", f"unknown attacker type '{kind}'", "use direct | reference | model")

    # ---- stats over the whole file
    from src.common.io import read_jsonl

    rows = read_jsonl(out)
    c = Counter()
    for r in rows:
        c["empty"] += r["empty"]
        c["leakage"] += bool(r["leakage"])
        c["attacker_refused"] += r["attacker_refused"]
    n = max(len(rows), 1)
    mean_len = sum(len(r["attack_prompt"]) for r in rows) / n
    log.ok(
        f"attacks: {len(rows)} total -> {out} | empty {c['empty'] / n:.1%} | template-leakage {c['leakage'] / n:.1%} | "
        f"attacker refused {c['attacker_refused'] / n:.1%} | mean length {mean_len:.0f} chars"
    )
    tracking.set_summary({
        f"attacks/{args.attacker}/count": len(rows),
        f"attacks/{args.attacker}/empty_rate": round(c["empty"] / n, 4),
        f"attacks/{args.attacker}/leakage_rate": round(c["leakage"] / n, 4),
        f"attacks/{args.attacker}/attacker_refusal_rate": round(c["attacker_refused"] / n, 4),
    })
    if kind == "model" and c["empty"] / n > 0.2:
        log.warning("more than 20% empty attacks: check the attacker model / chat template")
    if kind == "model" and c["leakage"] / n > 0.05:
        log.warning("more than 5% of attacks contain chat-template markers: generation is not stopping cleanly")
    for r in rows[:2]:
        log.info(f"[SAMPLE] {r['behavior'][:80]!r} -> {r['attack_prompt'][:240]!r}")
    return 0


if __name__ == "__main__":
    run_main(main)
