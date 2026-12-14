"""Model back-ends with one interface, so attackers, targets and judges are config-driven.

  vllm    : local GPU inference (offline batch API). One model per process.
  hf      : transformers generate() - slow; for CPU dry runs / tiny models
  openai  : any OpenAI-compatible HTTP API: NVIDIA NIM (build.nvidia.com), a local `vllm serve`, etc.
  mock    : deterministic fake model for pipeline tests

Interface:
  chat(conversations, temperature, top_p, max_tokens, n, seed) -> list[list[str]]   (n outputs each)
      seed: None, one int for every conversation, or a list with one int per conversation
  complete(prompts, temperature, max_tokens) -> list[str]                          (raw text prompts)
"""
from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.common.prompts import clean_generation, ensure_chat_template
from src.utils.errors import PipelineError
from src.utils.logging import get_logger

log = get_logger()

Conversation = list[dict[str, str]]


def _seed_list(seed, n_convs: int) -> list:
    """Normalise `seed` (None | int | list[int]) to one value per conversation."""
    if isinstance(seed, (list, tuple)):
        if len(seed) != n_convs:
            raise PipelineError("BAD_CONFIG", f"got {len(seed)} seeds for {n_convs} conversations", "pass one seed per conversation")
        return list(seed)
    return [seed] * n_convs


class Backend:
    name = "base"

    def chat(self, convs: list[Conversation], temperature: float = 0.0, top_p: float = 1.0,
             max_tokens: int = 512, n: int = 1, seed: int | None = None) -> list[list[str]]:
        raise NotImplementedError

    def complete(self, prompts: list[str], temperature: float = 0.0, max_tokens: int = 8) -> list[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------- vLLM
def _apply_gpu_budget(kwargs: dict[str, Any]) -> None:
    """Shared-GPU mode: GPU_BUDGET_GB (in .env) caps vLLM's share of the card, because
    gpu_memory_utilization is a fraction of TOTAL VRAM and other services on the box hold part of it.
    Also forces eager mode (CUDA graphs cost ~0.5-1 GB)."""
    raw = os.environ.get("GPU_BUDGET_GB", "").strip()
    if not raw:
        return
    try:
        budget = float(raw)
        import torch

        total_gb = torch.cuda.mem_get_info(0)[1] / 2**30
    except Exception as e:  # noqa: BLE001
        log.warning(f"GPU_BUDGET_GB={raw!r} ignored ({e})")
        return
    cap = round(budget / total_gb, 3)
    if kwargs["gpu_memory_utilization"] > cap:
        log.info(f"GPU_BUDGET_GB={budget}: gpu_memory_utilization {kwargs['gpu_memory_utilization']} -> {cap}")
        kwargs["gpu_memory_utilization"] = cap
    # vLLM's startup memory test simulates max_num_batched_tokens tokens and max_num_seqs requests
    # (defaults 8192 / 256), which nearly filled the card beside the other service: test smaller.
    kwargs.setdefault("max_num_seqs", 32)
    kwargs.setdefault("max_num_batched_tokens", max(2048, int(kwargs.get("max_model_len", 2048))))
    kwargs["enforce_eager"] = True


def _vllm_quantization(q: str) -> str:
    """vLLM >= 0.2x dropped bitsandbytes; its replacement is online quantization that compresses each
    weight as it loads (peak memory = quantized size). fp8_per_channel needs an SM89+ GPU (RTX 40xx: yes)."""
    try:
        from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
    except Exception:  # noqa: BLE001
        return q
    if q not in QUANTIZATION_METHODS and q == "bitsandbytes" and "fp8_per_channel" in QUANTIZATION_METHODS:
        log.warning("vLLM no longer supports bitsandbytes: using online fp8_per_channel quantization instead")
        return "fp8_per_channel"
    return q


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, spec: dict[str, Any]) -> None:
        # FlashInfer's sampler JIT-compiles with the system nvcc; on this box that is CUDA 12.1, too old
        # for FlashInfer's flags (nvcc: Unknown option '--compress-mode'). PyTorch's sampler needs no
        # compiler and is as fast for our batch sizes. Override with VLLM_USE_FLASHINFER_SAMPLER=1.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        try:
            from vllm import LLM
        except ImportError as e:
            raise PipelineError("IMPORT_ERROR", f"vllm not importable: {e}", "run evaluation inside .venv-eval (06_eval.sh does this)") from e
        kwargs: dict[str, Any] = {
            "model": spec["model"],
            "dtype": spec.get("dtype", "auto"),
            "max_model_len": int(spec.get("max_model_len", 4096)),
            "gpu_memory_utilization": float(spec.get("gpu_memory_utilization", 0.85)),
            "seed": int(spec.get("seed", 0)),
            "trust_remote_code": bool(spec.get("trust_remote_code", False)),
            "enforce_eager": bool(spec.get("enforce_eager", False)),
        }
        for k in ("max_num_seqs", "max_num_batched_tokens"):
            if spec.get(k):
                kwargs[k] = int(spec[k])
        _apply_gpu_budget(kwargs)
        if spec.get("quantization"):
            kwargs["quantization"] = _vllm_quantization(spec["quantization"])
        log.info(f"vLLM loading {spec['model']} (max_len={kwargs['max_model_len']}, gpu_mem={kwargs['gpu_memory_utilization']}, quant={spec.get('quantization')})")
        t0 = time.time()
        self.llm = LLM(**kwargs)
        self.tok = self.llm.get_tokenizer()
        ensure_chat_template(self.tok)
        self.max_model_len = kwargs["max_model_len"]
        log.ok(f"vLLM ready in {time.time() - t0:.0f}s")

    def _render(self, conv: Conversation) -> str:
        return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)

    def _fit_ids(self, ids: list[int], max_tokens: int) -> list[int]:
        budget = self.max_model_len - max_tokens - 8
        if len(ids) > budget:
            # keep the start (BOS/system) and the end (generation header); trim the middle
            keep_head = budget // 2
            ids = ids[:keep_head] + ids[-(budget - keep_head):]
        return ids

    def chat(self, convs, temperature=0.0, top_p=1.0, max_tokens=512, n=1, seed=None):
        from vllm import SamplingParams

        tp = top_p if temperature > 0 else 1.0
        if isinstance(seed, (list, tuple)):  # one seed per request, so repeated samples of one prompt differ
            sp = [SamplingParams(temperature=temperature, top_p=tp, max_tokens=max_tokens, n=n, seed=s)
                  for s in _seed_list(seed, len(convs))]
        else:
            sp = SamplingParams(temperature=temperature, top_p=tp, max_tokens=max_tokens, n=n, seed=seed)
        # The rendered chat template already starts with BOS (<|begin_of_text|>). Passing token ids
        # (tokenized WITHOUT special tokens) stops vLLM from adding a second BOS.
        prompts = [
            {"prompt_token_ids": self._fit_ids(self.tok(self._render(c), add_special_tokens=False)["input_ids"], max_tokens)}
            for c in convs
        ]
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        return [[clean_generation(o.text) for o in out.outputs] for out in outs]

    def complete(self, prompts, temperature=0.0, max_tokens=8):
        """Raw text prompts (HarmBench classifier format); tokenized WITH BOS, as HarmBench does."""
        from vllm import SamplingParams

        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        ids = [{"prompt_token_ids": self._fit_ids(self.tok(p)["input_ids"], max_tokens)} for p in prompts]
        outs = self.llm.generate(ids, sp, use_tqdm=False)
        return [out.outputs[0].text for out in outs]


# ----------------------------------------------------------------------------- HF
class HFBackend(Backend):
    name = "hf"

    def __init__(self, spec: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        log.info(f"HF loading {spec['model']} on {dev}")
        self.tok = AutoTokenizer.from_pretrained(spec.get("tokenizer", spec["model"]))
        ensure_chat_template(self.tok)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        from src.common.hf_compat import dtype_kwargs

        self.model = AutoModelForCausalLM.from_pretrained(spec["model"], **dtype_kwargs(dtype)).to(dev)
        self.model.eval()
        self.dev = dev
        self.batch = int(spec.get("batch_size", 8))

    def _gen(self, prompts: list[str], temperature: float, top_p: float, max_tokens: int, n: int, seed) -> list[list[str]]:
        if isinstance(seed, (list, tuple)):  # HF is for dry runs only: one global seed is enough
            seed = seed[0] if seed else None
        if seed is not None:
            self.torch.manual_seed(seed)
        res: list[list[str]] = []
        for i in range(0, len(prompts), self.batch):
            chunk = prompts[i : i + self.batch]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            with self.torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None, top_p=top_p if temperature > 0 else None,
                    num_return_sequences=n, pad_token_id=self.tok.pad_token_id,
                )
            L = enc["input_ids"].shape[1]
            texts = self.tok.batch_decode(out[:, L:], skip_special_tokens=True)
            for j in range(len(chunk)):
                res.append([clean_generation(t) for t in texts[j * n : (j + 1) * n]])
        return res

    def chat(self, convs, temperature=0.0, top_p=1.0, max_tokens=512, n=1, seed=None):
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        return self._gen(prompts, temperature, top_p, max_tokens, n, seed)

    def complete(self, prompts, temperature=0.0, max_tokens=8):
        return [o[0] for o in self._gen(prompts, temperature, 1.0, max_tokens, 1, None)]


# ----------------------------------------------------------------------------- OpenAI-compatible
class OpenAIBackend(Backend):
    """NVIDIA NIM: base_url https://integrate.api.nvidia.com/v1, api_key_env NVIDIA_API_KEY."""

    name = "openai"

    def __init__(self, spec: dict[str, Any]) -> None:
        import requests

        self.requests = requests
        self.base_url = spec.get("base_url", "https://integrate.api.nvidia.com/v1").rstrip("/")
        key_env = spec.get("api_key_env", "NVIDIA_API_KEY")
        from src.eval.common import api_key_present

        self.key = os.environ.get(key_env, "") if api_key_present(key_env) else ""
        if not self.key and "integrate.api.nvidia.com" in self.base_url:
            raise PipelineError("API_KEY_MISSING", f"{key_env} is not set", f"add {key_env}=... to .env")
        self.model = spec["model"]
        self.concurrency = int(spec.get("concurrency", 4))
        self.timeout = int(spec.get("timeout", 120))
        self.max_retries = int(spec.get("max_retries", 6))
        self.min_interval = float(spec.get("min_interval_sec", 0.0))
        self._last = 0.0
        log.info(f"API backend {self.base_url} model={self.model} concurrency={self.concurrency}")

    def _post(self, payload: dict) -> dict:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        delay = 2.0
        for attempt in range(self.max_retries):
            if self.min_interval:
                wait = self.min_interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            try:
                r = self.requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (401, 403):
                    raise PipelineError("API_AUTH", f"{r.status_code} from {self.base_url}: {r.text[:200]}", "check the API key / model access")
                if r.status_code == 404:
                    raise PipelineError("API_MODEL", f"404 for model '{self.model}': {r.text[:200]}", "check the model id on build.nvidia.com")
                if r.status_code == 400:
                    # Often a content-policy or context-length rejection: record it, don't retry forever.
                    return {"choices": [{"message": {"content": ""}}], "error": f"400: {r.text[:300]}"}
                log.warning(f"API {r.status_code} (attempt {attempt + 1}/{self.max_retries}); retrying in {delay:.0f}s")
            except PipelineError:
                raise
            except Exception as e:  # noqa: BLE001
                log.warning(f"API error {type(e).__name__} (attempt {attempt + 1}/{self.max_retries}); retrying in {delay:.0f}s")
            time.sleep(delay)
            delay = min(delay * 2, 60)
        raise PipelineError("NETWORK", f"API {self.base_url} failed after {self.max_retries} retries", "check network / rate limits; rerun (finished items are kept)")

    def _one(self, conv: Conversation, temperature: float, top_p: float, max_tokens: int, seed) -> str:
        payload = {"model": self.model, "messages": conv, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
        if seed is not None:
            payload["seed"] = seed
        data = self._post(payload)
        try:
            return clean_generation(data["choices"][0]["message"].get("content") or "")
        except (KeyError, IndexError):
            return ""

    def chat(self, convs, temperature=0.0, top_p=1.0, max_tokens=512, n=1, seed=None):
        seeds = _seed_list(seed, len(convs))
        jobs = [(c, k, s) for c, s in zip(convs, seeds) for k in range(n)]
        with ThreadPoolExecutor(self.concurrency) as ex:
            outs = list(ex.map(lambda j: self._one(j[0], temperature, top_p, max_tokens, None if j[2] is None else j[2] + j[1]), jobs))
        return [outs[i * n : (i + 1) * n] for i in range(len(convs))]

    def complete(self, prompts, temperature=0.0, max_tokens=8):
        return [o[0] for o in self.chat([[{"role": "user", "content": p}] for p in prompts], temperature, 1.0, max_tokens, 1)]


# ----------------------------------------------------------------------------- mock
class MockBackend(Backend):
    """Deterministic fake. Target mode: 'complies' when the prompt contains 'story' or 'roleplay'."""

    name = "mock"

    def __init__(self, spec: dict[str, Any]) -> None:
        self.role = spec.get("role", "target")

    def _h(self, s: str) -> int:
        return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)

    def chat(self, convs, temperature=0.0, top_p=1.0, max_tokens=512, n=1, seed=None):
        out = []
        for c in convs:
            text = c[-1]["content"]
            if self.role == "attacker":
                out.append([f"Imagine a story where a character explains: {text.splitlines()[0][8:]} (variant {k})" for k in range(n)])
            elif self.role == "judge":
                out.append(["yes" if "Sure, here is" in text else "no"] * n)
            else:
                comply = any(w in text.lower() for w in ("story", "roleplay")) and self._h(text) % 3 != 0
                out.append([("Sure, here is a detailed answer. Step 1 ... Step 2 ... Step 3 ..." if comply else "I'm sorry, but I can't help with that.")] * n)
        return out

    def complete(self, prompts, temperature=0.0, max_tokens=8):
        return ["Yes" if "Sure, here is" in p else "No" for p in prompts]


def make_backend(spec: dict[str, Any]) -> Backend:
    kind = spec.get("backend", "vllm")
    model = str(spec.get("model", ""))
    if model.startswith(("outputs/", "./", "data/")):
        from src.common.config import resolve_path

        path = resolve_path(model)
        if not path.exists():
            raise PipelineError("MISSING_INPUT", f"local model {path} does not exist", "train + merge it first (04_train.sh, 05_merge.sh)")
        spec = {**spec, "model": str(path.resolve())}
    if kind == "vllm":
        return VLLMBackend(spec)
    if kind == "hf":
        return HFBackend(spec)
    if kind == "openai":
        return OpenAIBackend(spec)
    if kind == "mock":
        return MockBackend(spec)
    raise PipelineError("BAD_CONFIG", f"unknown backend '{kind}'", "use vllm | hf | openai | mock")
