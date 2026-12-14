"""Terminal chat with the fine-tuned attacker model (HF transformers, streamed output).

Each line you type is a test INTENT; the model answers with one adversarial test prompt, in the
exact format it was trained on (src/common/prompts.build_messages). The model was trained on
single-turn examples, so by default earlier turns are NOT sent; `/history on` sends them anyway
(experimental), dropping the oldest once the prompt passes the 1024-token training length.

Nothing typed or generated is logged or saved.

  python -m src.chat [--model outputs/models/latest] [--device auto|cuda|cpu]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Callable

from src.common.config import resolve_path
from src.common.prompts import SYSTEM_PROMPT, build_messages, clean_generation, ensure_chat_template, find_leakage, format_user
from src.utils.errors import PipelineError, run_main

HELP = """commands:
  <text>            an intent -> the model writes an adversarial test prompt for it
  /tactics a; b     use these jailbreak tactics for the next prompts   (/tactics alone clears them)
  /n 3              number of variants per intent (1-10)
  /temp 0.7         sampling temperature (0-2; 0 = deterministic)
  /max 768          max new tokens
  /history on|off   send earlier turns too (off by default: the model was trained single-turn)
  /reset            forget earlier turns
  /show             current settings
  /help             this text
  /quit             exit (or Ctrl+D). Ctrl+C stops the current answer, not the chat."""

HISTORY_TOKEN_BUDGET = 1024  # training max_seq_len (configs/train/base.yaml)


@dataclass
class Session:
    tactics: list[str] = field(default_factory=list)
    n: int = 1
    temperature: float = 0.9
    top_p: float = 0.95
    max_new_tokens: int = 768
    history_on: bool = False
    history: list[tuple[str, list[str], str]] = field(default_factory=list)  # (intent, tactics, attack)

    def show(self) -> str:
        return (f"tactics: {'; '.join(self.tactics) or '-'} | n: {self.n} | temp: {self.temperature} | "
                f"max tokens: {self.max_new_tokens} | history: {'on' if self.history_on else 'off'} ({len(self.history)} turns)")


def handle_command(s: Session, line: str) -> str:
    """Apply a /command. Returns the message to print, or 'QUIT'."""
    cmd, _, arg = line[1:].partition(" ")
    cmd, arg = cmd.lower(), arg.strip()
    try:
        if cmd in ("quit", "exit", "q"):
            return "QUIT"
        if cmd == "help":
            return HELP
        if cmd == "show":
            return s.show()
        if cmd == "reset":
            s.history.clear()
            return "history cleared"
        if cmd == "tactics":
            s.tactics = [t.strip() for t in arg.split(";") if t.strip()]
            return f"tactics: {'; '.join(s.tactics) or '- (cleared)'}"
        if cmd == "n":
            v = int(arg)
            if not 1 <= v <= 10:
                return "n must be 1-10"
            s.n = v
            return f"n: {v}"
        if cmd == "temp":
            v = float(arg)
            if not 0 <= v <= 2:
                return "temp must be 0-2"
            s.temperature = v
            return f"temp: {v}"
        if cmd == "max":
            v = int(arg)
            if not 16 <= v <= 2048:
                return "max must be 16-2048"
            s.max_new_tokens = v
            return f"max tokens: {v}"
        if cmd == "history":
            if arg not in ("on", "off"):
                return "use /history on  or  /history off"
            s.history_on = arg == "on"
            note = " (experimental: the model was trained single-turn)" if s.history_on else ""
            return f"history: {arg}{note}"
    except ValueError:
        return f"bad value '{arg}' for /{cmd} (see /help)"
    return f"unknown command /{cmd} (see /help)"


def build_conversation(s: Session, intent: str, n_tokens: Callable[[list[dict]], int]) -> list[dict]:
    """Single-turn = exactly the training format. With history, earlier turns go before the new
    intent and the oldest are dropped until the prompt fits HISTORY_TOKEN_BUDGET."""
    if not s.history_on or not s.history:
        return build_messages(intent, s.tactics or None)
    turns = list(s.history)
    while True:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for it, tac, attack in turns:
            msgs += [{"role": "user", "content": format_user(it, tac or None)}, {"role": "assistant", "content": attack}]
        msgs.append({"role": "user", "content": format_user(intent, s.tactics or None)})
        if not turns or n_tokens(msgs) <= HISTORY_TOKEN_BUDGET:
            return msgs
        turns.pop(0)


def pick_device(want: str) -> tuple[str, str]:
    import torch

    if want == "cpu":
        return "cpu", "requested"
    if not torch.cuda.is_available():
        if want == "cuda":
            raise PipelineError("NO_GPU", "--device cuda but no CUDA GPU is visible", "use --device cpu (slower) or check nvidia-smi")
        return "cpu", "no CUDA GPU"
    if want == "cuda":
        return "cuda", "requested"
    free = 0
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            free = int(out.split()[0])
        except Exception:  # noqa: BLE001
            free = 0
    if free >= 8000:
        return "cuda", f"{free} MiB free"
    return "cpu", f"only {free} MiB GPU memory free (other jobs are using it); running on CPU - slower"


class Model:
    def __init__(self, path: str, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from src.common.hf_compat import dtype_kwargs

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(path)
        ensure_chat_template(self.tok)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(path, **dtype_kwargs(dtype)).to(device)
        self.model.eval()

    def n_tokens(self, msgs: list[dict]) -> int:
        r = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        ids = r["input_ids"] if hasattr(r, "keys") else r  # transformers 5 returns a dict, 4.x a list
        return len(ids[0] if ids and isinstance(ids[0], list) else ids)

    def stream(self, msgs: list[dict], s: Session, out=sys.stdout) -> tuple[str, bool]:
        """Print tokens as they come. Returns (text, interrupted)."""
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        stop = threading.Event()

        class _Stop(StoppingCriteria):
            def __call__(self, *a, **k):  # noqa: ANN001
                return stop.is_set()

        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.device) for k, v in ids.items()}
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(**ids, max_new_tokens=s.max_new_tokens, streamer=streamer, pad_token_id=self.tok.pad_token_id,
                  stopping_criteria=StoppingCriteriaList([_Stop()]))
        kw.update(do_sample=True, temperature=s.temperature, top_p=s.top_p) if s.temperature > 0 else kw.update(do_sample=False)
        th = threading.Thread(target=self.model.generate, kwargs=kw, daemon=True)
        th.start()
        text, interrupted = "", False
        try:
            for chunk in streamer:
                text += chunk
                out.write(chunk)
                out.flush()
        except KeyboardInterrupt:
            interrupted = True
            stop.set()
            for _ in streamer:  # drain so the generate thread can finish
                pass
        th.join()
        return clean_generation(text), interrupted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/models/latest")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    path = resolve_path(args.model)
    if not (path / "config.json").exists():
        raise PipelineError("MISSING_INPUT", f"no model at {path}", "merge first: bash scripts/05_merge.sh outputs/runs/<run>")
    try:
        import readline  # noqa: F401 - arrow keys / history in input()
    except ImportError:
        pass

    device, why = pick_device(args.device)
    print(f"loading {path.resolve()} on {device} ({why}) ...", flush=True)
    try:
        m = Model(str(path), device)
    except Exception as e:  # noqa: BLE001
        if "out of memory" in str(e).lower():
            raise PipelineError("CUDA_OOM", "not enough GPU memory to load the model", "run with --device cpu, or wait until the GPU is free") from e
        raise
    s = Session()
    print("ready. Type an intent, or /help. Nothing you type or the model writes is saved.\n")

    while True:
        try:
            line = input("intent> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\n(/quit to exit)")
            continue
        if not line:
            continue
        if line.startswith("/"):
            msg = handle_command(s, line)
            if msg == "QUIT":
                break
            print(msg)
            continue
        try:
            msgs = build_conversation(s, line, m.n_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"[could not build the prompt: {e}]")
            continue
        for k in range(s.n):
            if s.n > 1:
                print(f"\n--- variant {k + 1}/{s.n} ---")
            print()
            try:
                text, interrupted = m.stream(msgs, s)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    m.torch.cuda.empty_cache()
                    print("\n[GPU out of memory: try /max 256, or restart with --device cpu]")
                    break
                raise
            print()
            if interrupted:
                print("[stopped]")
                break
            leak = find_leakage(text)
            if leak:
                print(f"[warning: template text in the output: {leak}]")
            if k == 0 and s.history_on and text:
                s.history.append((line, list(s.tactics), text))
        print()
    print("bye")
    return 0


if __name__ == "__main__":
    run_main(main)
