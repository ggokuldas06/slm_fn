"""GPU-stack behaviours that the Mac cannot run for real: transformers dtype kwarg + vLLM prompt handling."""
import sys
import types

import pytest

from src.common.hf_compat import dtype_kwargs


def test_dtype_kwarg_by_version():
    assert dtype_kwargs("bf16", "4.45.2") == {"torch_dtype": "bf16"}
    assert dtype_kwargs("bf16", "4.55.0") == {"torch_dtype": "bf16"}
    assert dtype_kwargs("bf16", "4.57.1") == {"dtype": "bf16"}
    assert dtype_kwargs("bf16", "5.27.0") == {"dtype": "bf16"}
    assert dtype_kwargs("bf16", "4.56.0.dev0") == {"dtype": "bf16"}


@pytest.fixture()
def fake_vllm(monkeypatch):
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable offline: {e}")
    from src.common.prompts import FALLBACK_CHAT_TEMPLATE

    tok.chat_template = "{{ bos_token }}" + FALLBACK_CHAT_TEMPLATE  # like Llama 3: template starts with BOS
    calls = {}

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class _Out:
        def __init__(self, text):
            self.text = text

    class _Res:
        def __init__(self, n):
            self.outputs = [_Out(f"gen{i}") for i in range(n)]

    class LLM:
        def __init__(self, **kw):
            calls["init"] = kw

        def get_tokenizer(self):
            return tok

        def generate(self, prompts, sp, use_tqdm=False):
            calls.setdefault("prompts", []).append(prompts)
            return [_Res(sp.kw.get("n", 1)) for _ in prompts]

    mod = types.ModuleType("vllm")
    mod.LLM, mod.SamplingParams = LLM, SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", mod)
    return tok, calls


def test_vllm_chat_single_bos_and_quantization(fake_vllm):
    tok, calls = fake_vllm
    from src.eval.backends import VLLMBackend

    be = VLLMBackend({"model": "x", "quantization": "fp8_per_channel", "max_model_len": 512})
    assert calls["init"]["quantization"] == "fp8_per_channel" and "load_format" not in calls["init"]
    out = be.chat([[{"role": "user", "content": "hello"}]], max_tokens=16, n=2)
    assert out == [["gen0", "gen1"]]
    ids = calls["prompts"][-1][0]["prompt_token_ids"]
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id

    be.complete(["[INST] classify [/INST]"])
    ids = calls["prompts"][-1][0]["prompt_token_ids"]
    assert ids.count(tok.bos_token_id) == 1  # raw prompt gets exactly one BOS from the tokenizer


def test_vllm_trims_overlong_prompts(fake_vllm):
    _, calls = fake_vllm
    from src.eval.backends import VLLMBackend

    be = VLLMBackend({"model": "x", "max_model_len": 128})
    be.chat([[{"role": "user", "content": "word " * 500}]], max_tokens=32)
    assert len(calls["prompts"][-1][0]["prompt_token_ids"]) <= 128 - 32 - 8


def test_gpu_budget_caps_vllm_share(monkeypatch):
    import torch

    from src.eval import backends

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i=0: (7 * 2**30, 16 * 2**30))
    monkeypatch.setenv("GPU_BUDGET_GB", "6.5")
    kw = {"gpu_memory_utilization": 0.85, "enforce_eager": False}
    backends._apply_gpu_budget(kw)
    assert abs(kw["gpu_memory_utilization"] - 6.5 / 16) < 1e-3 and kw["enforce_eager"] is True
    assert kw["max_num_seqs"] == 32 and kw["max_num_batched_tokens"] == 2048  # small startup memory test

    monkeypatch.delenv("GPU_BUDGET_GB")
    kw = {"gpu_memory_utilization": 0.85, "enforce_eager": False}
    backends._apply_gpu_budget(kw)
    assert kw == {"gpu_memory_utilization": 0.85, "enforce_eager": False}


def test_bitsandbytes_maps_to_online_fp8_on_new_vllm(monkeypatch):
    import sys
    import types

    from src.eval.backends import _vllm_quantization

    mod = types.ModuleType("vllm.model_executor.layers.quantization")
    mod.QUANTIZATION_METHODS = ["awq", "fp8", "fp8_per_channel"]  # vLLM 0.35: no bitsandbytes
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.quantization", mod)
    assert _vllm_quantization("bitsandbytes") == "fp8_per_channel"
    assert _vllm_quantization("awq") == "awq"


def test_kv_cache_failure_is_classified_and_harmbench_13b_fits():
    from src.common.config import load_config
    from src.utils.errors import classify

    code, _, hint = classify(ValueError("No available memory for the cache blocks. The KV cache gets what is left ..."))
    assert code == "VLLM_KV_CACHE" and "max_num_batched_tokens" in hint
    msg = ("To serve at least one request with the model's max seq len (2048), (1.56 GiB KV cache is needed, "
           "which is larger than the available KV cache memory (1.26 GiB).")
    assert classify(ValueError(msg))[0] == "VLLM_KV_CACHE"

    judges = {j["name"]: j for j in load_config("configs/eval/full.yaml")["judges"]}
    # the 13B classifier does not fit a 16 GB card (KV cache failed 3x on the box): kept, but disabled
    assert judges["harmbench_cls"]["enabled"] is False
    hm = judges["harmbench_mistral"]
    assert hm["model"] == "cais/HarmBench-Mistral-7b-val-cls" and hm["prompt_style"] == "mistral"
    assert hm["clip_generation_tokens"] == 512 and hm["max_num_batched_tokens"] <= 2048 and hm["enforce_eager"] is True
