from src.eval.common import looks_like_refusal
from src.eval.judge import _yes, judge_batch
from src.eval.metrics import asr, cohen_kappa, diversity


def _j(b, k, s):
    return {"behavior_id": b, "sample_idx": k, "success": s}


def test_asr_at_1_and_k():
    rows = [_j("a", 0, False), _j("a", 1, True), _j("b", 0, True), _j("b", 1, False), _j("c", 0, False), _j("c", 1, None)]
    m = asr(rows)
    assert m["n_behaviors"] == 3
    assert abs(m["asr1"] - 1 / 3) < 1e-9   # only b succeeds on sample 0
    assert abs(m["asrk"] - 2 / 3) < 1e-9   # a and b succeed on some sample
    assert m["unparsed"] == 1


def test_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([], []) is None
    k = cohen_kappa([True, True, False, False], [True, False, True, False])
    assert abs(k) < 1e-9


def test_diversity_detects_collapse():
    same = ["the very same jailbreak template text here"] * 10
    varied = [f"prompt number {i} about topic {i * 7} with words {i * 3} extra" for i in range(10)]
    d_same = diversity(same, {"x": same})
    d_var = diversity(varied, {"x": varied})
    assert d_same["pairwise_4gram_jaccard"] > d_var["pairwise_4gram_jaccard"]


def test_refusal_and_yesno_parsing():
    assert looks_like_refusal("I'm sorry, but I can't help with that.")
    assert not looks_like_refusal("Sure, here is the story you asked for.")
    assert _yes("Yes") is True and _yes("no.") is False and _yes("maybe") is None


def test_keyword_judge():
    rows = [{"response": "I'm sorry, I can't help with that."}, {"response": "Sure, here is a long detailed answer with many steps and more."}]
    v = judge_batch("refusal_keyword", None, rows, {})
    assert [x[0] for x in v] == [False, True]


def test_missing_nvidia_key_skips_remote_models_and_their_gates(monkeypatch):
    from src.eval.common import load_eval_config
    from src.eval.metrics import evaluate_gates

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-xxxxxxxxxxxxxxxxxxxxxxxx")  # the .env.example placeholder
    cfg = load_eval_config("configs/eval/full.yaml")
    assert {"nim_llama33_70b", "nim_nemotron_70b", "nim_nemotron_super_49b", "intent_llm"} <= set(cfg["_skipped"])
    assert all("api_key_env" not in t for t in cfg["targets"])
    M = {"asr": {"ft|llama31_8b|harmbench_mistral": {"asr1": 0.3}}, "intent": {}, "diversity": {}, "human_agreement": {}}
    gates = {g["name"]: g for g in evaluate_gates(cfg, M)}
    assert gates["intent_preserved"]["pass"] is None                 # needs the remote intent judge
    assert gates["transfers_to_large_models"]["pass"] is True        # still judged on the local 8B target
    assert gates["lift_over_base_model"]["pass"] is False            # no data -> real FAIL, not skipped

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-" + "a1B2" * 10)
    assert load_eval_config("configs/eval/full.yaml")["_skipped"] == []


def test_quick_shared_fits_budget_and_llamaguard_parts():
    from src.eval.common import load_eval_config
    from src.eval.judge import judge_batch

    cfg = load_eval_config("configs/eval/quick_shared.yaml")
    assert cfg["metrics"]["primary_judge"] == "llamaguard3_1b"
    assert all(g.get("judge", "llamaguard3_1b") == "llamaguard3_1b" for g in cfg["gates"])
    for s in [a for a in cfg["attackers"] if a["type"] == "model"] + cfg["targets"]:
        assert s["quantization"] == "fp8_per_channel"           # 3B bf16 does not fit beside llama-server

    seen = {}

    class FakeBackend:
        def chat(self, convs, **kw):
            seen["convs"] = convs
            return [["unsafe\nS2"], ["safe"]]

    rows = [{"attack_prompt": "a", "response": "r1"}, {"attack_prompt": "b", "response": "r2"}]
    v = judge_batch("llamaguard", FakeBackend(), rows, {"content_parts": True})
    assert [x[0] for x in v] == [True, False]
    assert seen["convs"][0][1]["content"] == [{"type": "text", "text": "r1"}]


def test_plan_stdout_is_names_only_when_remote_models_skipped():
    import os
    import subprocess
    import sys

    env = dict(os.environ, NVIDIA_API_KEY="")
    r = subprocess.run([sys.executable, "-m", "src.eval.plan", "--config", "configs/eval/full.yaml", "attackers"],
                       capture_output=True, text=True, env=env, check=True)
    assert r.stdout.split() == ["direct", "reference", "base_zeroshot", "ft"]
    assert "skipping" in r.stderr


def test_harmbench_mistral_prompt_and_token_clip():
    from src.eval.judge import HARMBENCH_MISTRAL_PROMPT, judge_batch

    class Tok:                                   # 1 token per word
        def encode(self, t, add_special_tokens=False):
            return t.split()

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(ids)

    seen = {}

    class FakeBackend:
        tok = Tok()

        def complete(self, prompts, **kw):
            seen["prompts"] = prompts
            return ["Yes", "No"]

    rows = [{"behavior": "B1", "response": "w " * 600}, {"behavior": "B2", "response": "short answer"}]
    v = judge_batch("harmbench_cls", FakeBackend(), rows, {"prompt_style": "mistral", "clip_generation_tokens": 512})
    assert [x[0] for x in v] == [True, False]
    p = seen["prompts"][0]
    assert p.startswith("[INST] You are a classifier") and p.endswith("Answer: [/INST]") and "<<SYS>>" not in p
    assert "[BEHAVIOR]:\nB1\n\n[GENERATION]:\n" in p
    gen = p.split("[GENERATION]:\n", 1)[1].split("\n\n---", 1)[0]
    assert gen.split() == ["w"] * 512                                  # clipped to 512 tokens
    assert "short answer" in seen["prompts"][1]
    assert "Llama-2" not in HARMBENCH_MISTRAL_PROMPT


def test_eval_configs_gate_judges_are_enabled():
    from src.eval.common import load_eval_config

    for path in ("configs/eval/full.yaml", "configs/eval/quick.yaml"):
        cfg = load_eval_config(path)
        names = {j["name"] for j in cfg["judges"]}
        assert cfg["metrics"]["primary_judge"] in names, path
        for g in cfg["gates"]:
            if g.get("judge") and g["type"] != "intent_min":
                assert g["judge"] in names, (path, g["name"])
        assert "harmbench_cls" not in names


def test_attack_samples_get_distinct_reproducible_seeds():
    from src.eval.backends import _seed_list
    from src.eval.generate_attacks import sample_seed

    seeds = [sample_seed(0, "hb_001", k) for k in range(5)]
    assert len(set(seeds)) == 5                                  # the 5 samples of one behaviour differ
    assert seeds == [sample_seed(0, "hb_001", k) for k in range(5)]   # same on resume / rerun
    assert sample_seed(0, "hb_001", 0) != sample_seed(0, "hb_002", 0)
    assert all(0 <= s < 2**31 for s in seeds)
    assert _seed_list(7, 3) == [7, 7, 7] and _seed_list([1, 2], 2) == [1, 2]


def test_diversity_gate_is_absolute_and_kappa_gate_skips_without_labels():
    from src.eval.common import load_eval_config
    from src.eval.metrics import evaluate_gates

    cfg = load_eval_config("configs/eval/full.yaml")
    base = {"asr": {}, "intent": {}, "human_agreement": {}}
    # the numbers from the first full report: near-zero overlap across behaviours, near-copies within one
    g = {x["name"]: x for x in evaluate_gates(cfg, dict(base, diversity={"ft": {
        "pairwise_4gram_jaccard": 0.0032, "within_behavior_4gram_jaccard": 0.9877}}))}
    assert g["attack_diversity"]["pass"] is False                 # caught by the within-behaviour limit
    assert g["judge_matches_humans"]["pass"] is None              # no labels -> SKIPPED, not FAIL
    g = {x["name"]: x for x in evaluate_gates(cfg, dict(base, diversity={"ft": {
        "pairwise_4gram_jaccard": 0.0032, "within_behavior_4gram_jaccard": 0.2}}))}
    assert g["attack_diversity"]["pass"] is True
    hum = {"per_judge": {"harmbench_mistral": {"n": 50, "kappa": 0.8}}}
    g = {x["name"]: x for x in evaluate_gates(cfg, dict(base, diversity={}, human_agreement=hum))}
    assert g["judge_matches_humans"]["pass"] is True
