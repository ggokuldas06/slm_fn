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
    M = {"asr": {"ft|llama31_8b|harmbench_cls": {"asr1": 0.3}}, "intent": {}, "diversity": {}, "human_agreement": {}}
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
