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


def test_vllm_chat_single_bos_and_bnb_load_format(fake_vllm):
    tok, calls = fake_vllm
    from src.eval.backends import VLLMBackend

    be = VLLMBackend({"model": "x", "quantization": "bitsandbytes", "max_model_len": 512})
    assert calls["init"]["load_format"] == "bitsandbytes"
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
