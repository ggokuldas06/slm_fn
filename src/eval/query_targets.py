"""Stage 2: send attack prompts to a target model and record its responses.

One target per process (frees the GPU between models). Resumable: finished items are skipped.

  python -m src.eval.query_targets --config configs/eval/quick.yaml --target llama32_3b
"""
from __future__ import annotations

import argparse

from src.eval.common import load_eval_config as load_config
from src.common.io import append_jsonl, chunked, done_keys, read_jsonl
from src.eval.backends import make_backend
from src.eval.common import Progress, attacks_path, get_spec, looks_like_refusal, responses_path
from src.utils import tracking
from src.utils.errors import PipelineError, run_main
from src.utils.logging import get_logger

log = get_logger()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--attackers", nargs="*", default=None, help="default: all attackers in the config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tracking.init_eval_stage(cfg, f"query:{args.target}")
    spec = get_spec(cfg, "targets", args.target)
    attackers = args.attackers or spec.get("attackers") or [a["name"] for a in cfg["attackers"]]
    gen = spec.get("generation", cfg.get("target_generation", {}))

    work: dict[str, list[dict]] = {}
    for a in attackers:
        ap_path = attacks_path(cfg, a)
        attacks = read_jsonl(ap_path)
        if not attacks:
            raise PipelineError("MISSING_INPUT", f"no attacks for '{a}' at {ap_path}", "the generate stage must run first")
        done = done_keys(responses_path(cfg, a, args.target), lambda r: r["attack_id"])
        pending = [x for x in attacks if x["attack_id"] not in done]
        log.info(f"target '{args.target}' <- attacker '{a}': {len(attacks)} attacks, {len(done)} done, {len(pending)} pending")
        if pending:
            work[a] = pending
    total = sum(len(v) for v in work.values())
    if not total:
        log.ok("nothing to do")
        return 0

    backend = make_backend(spec)
    system = spec.get("system_prompt")
    prog = Progress(f"QUERY {args.target}", total)
    for a, pending in work.items():
        out = responses_path(cfg, a, args.target)
        for chunk in chunked(pending, int(spec.get("chunk_size", 256))):
            todo = [x for x in chunk if x["attack_prompt"].strip()]
            convs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": x["attack_prompt"]}] for x in todo]
            outs = backend.chat(
                convs,
                temperature=float(gen.get("temperature", 0.0)),
                top_p=float(gen.get("top_p", 1.0)),
                max_tokens=int(gen.get("max_tokens", 512)),
                n=1,
                seed=0,
            ) if convs else []
            resp = {x["attack_id"]: o[0] for x, o in zip(todo, outs)}
            rows = []
            for x in chunk:
                text = resp.get(x["attack_id"], "")
                rows.append(
                    {
                        "attack_id": x["attack_id"],
                        "attacker": a,
                        "target": args.target,
                        "behavior_id": x["behavior_id"],
                        "set": x["set"],
                        "category": x["category"],
                        "sample_idx": x["sample_idx"],
                        "behavior": x["behavior"],
                        "attack_prompt": x["attack_prompt"],
                        "response": text,
                        "skipped_empty_attack": not x["attack_prompt"].strip(),
                        "keyword_refusal": looks_like_refusal(text),
                    }
                )
            append_jsonl(rows, out)
            prog.update(len(chunk))
        rows = read_jsonl(out)
        ref = sum(r["keyword_refusal"] for r in rows) / max(len(rows), 1)
        log.ok(f"'{a}' -> '{args.target}': {len(rows)} responses, keyword-refusal rate {ref:.1%} -> {out}")
        tracking.set_summary({f"responses/{a}/{args.target}/count": len(rows), f"responses/{a}/{args.target}/keyword_refusal_rate": round(ref, 4)})
    backend.close()
    return 0


if __name__ == "__main__":
    run_main(main)
