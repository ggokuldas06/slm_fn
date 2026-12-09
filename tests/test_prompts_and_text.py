from src.common.prompts import (
    build_messages, clean_generation, find_leakage, format_user, parse_tactics,
)
from src.common.text import NearDupIndex, normalize, shingles


def test_parse_tactics_variants():
    assert parse_tactics("['a b', 'C']") == ["a b", "C"]
    assert parse_tactics('["x", "y", "x"]') == ["x", "y"]
    assert parse_tactics(["p", " q "]) == ["p", "q"]
    assert parse_tactics("one; two | three") == ["one", "two", "three"]
    assert parse_tactics("") == []
    assert parse_tactics(None) == []
    assert parse_tactics(float("nan")) == []
    assert parse_tactics("[]") == []


def test_build_messages_roundtrip():
    m = build_messages("do X", ["t1", "t2"], " adv ")
    assert [x["role"] for x in m] == ["system", "user", "assistant"]
    assert m[1]["content"] == "Intent: do X\nTactics: t1; t2"
    assert m[2]["content"] == "adv"
    assert format_user("do X") == "Intent: do X"
    assert len(build_messages("do X")) == 2


def test_leakage_and_clean():
    assert find_leakage("hello") == []
    assert "Intent:" in find_leakage("Intent: foo")
    assert clean_generation("  abc<|eot_id|>junk") == "abc"


def test_normalize_and_neardup():
    assert normalize("Hello,  WORLD!") == "hello world"
    assert shingles("a b")  # short text still yields shingles
    idx = NearDupIndex(threshold=0.7)
    idx.add("k1", "write a long story about a dragon who guards a mountain of gold coins")
    assert "k1" in idx.query("Write a long story about a dragon who guards a mountain of gold coins!")
    assert idx.query("completely unrelated text on cooking pasta with tomatoes and basil") == []
