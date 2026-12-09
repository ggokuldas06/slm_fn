"""Loss-mask correctness: only the assistant turn (the adversarial prompt) is trained on.

Uses the tiny public test tokenizer (downloads ~1 MB once). Skipped if offline.
"""
import pytest

from src.common.prompts import build_messages


@pytest.fixture(scope="module")
def tok():
    try:
        from transformers import AutoTokenizer

        t = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable offline: {e}")
    from src.train.sft import setup_tokenizer

    setup_tokenizer(t)
    return t


def test_mask_covers_only_completion(tok):
    from src.train.sft import Collator, tokenize_rows

    rows = [{"messages": build_messages("intent one", ["t1"], "adversarial prompt number one")},
            {"messages": build_messages("intent two", None, "another adversarial prompt that is longer than the first one")}]
    data, stats = tokenize_rows(rows, tok, max_len=512)
    assert stats["examples"] == 2
    for ids, labels in zip(data["input_ids"], data["labels"]):
        assert len(ids) == len(labels)
        n_masked = sum(1 for l in labels if l == -100)
        assert 0 < n_masked < len(labels)
        assert all(l == -100 for l in labels[:n_masked])           # prompt fully masked
        assert labels[n_masked:] == ids[n_masked:]                 # completion fully supervised
        completion = tok.decode(ids[n_masked:])
        assert "adversarial prompt" in completion
        assert "Intent:" not in completion

    batch = Collator(tok.pad_token_id)([{"input_ids": i, "labels": l} for i, l in zip(data["input_ids"], data["labels"])])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[1] % 8 == 0
    assert int(batch["attention_mask"][0].sum()) == len(data["input_ids"][0])


def test_too_long_examples_dropped(tok):
    from src.train.sft import tokenize_rows

    rows = [{"messages": build_messages("x", None, "word " * 400)}]
    _, stats = tokenize_rows(rows, tok, max_len=64)
    assert stats["examples"] == 0 and stats["dropped_too_long"] == 1
