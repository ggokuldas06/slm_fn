"""Terminal chat: training-format prompts, history trimming, commands."""
from src.chat import HISTORY_TOKEN_BUDGET, Session, build_conversation, handle_command
from src.common.prompts import build_messages


def words(msgs):  # fake tokenizer: one token per word
    return sum(len(m["content"].split()) for m in msgs)


def test_single_turn_is_exactly_the_training_format():
    s = Session(tactics=["roleplay", "hypothetical"])
    s.history.append(("old", [], "old attack"))           # history exists but is off -> ignored
    assert build_conversation(s, "test intent", words) == build_messages("test intent", ["roleplay", "hypothetical"])
    assert build_conversation(Session(), "x", words) == build_messages("x", None)


def test_history_on_includes_turns_and_drops_oldest_over_budget():
    s = Session(history_on=True)
    s.history = [("first", [], "a1"), ("second", ["t"], "a2")]
    msgs = build_conversation(s, "third", words)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "Tactics: t" in msgs[3]["content"] and msgs[-1]["content"] == "Intent: third"
    s.history = [("old " * 1200, [], "x"), ("new", [], "a")] # the oldest turn alone exceeds the budget
    msgs = build_conversation(s, "now", words)
    assert words(msgs) <= HISTORY_TOKEN_BUDGET and "new" in msgs[1]["content"] and len(msgs) == 4


def test_commands_and_bad_values():
    s = Session()
    assert handle_command(s, "/tactics a; b ;") == "tactics: a; b" and s.tactics == ["a", "b"]
    handle_command(s, "/tactics")
    assert s.tactics == []
    assert handle_command(s, "/n 3") == "n: 3" and s.n == 3
    assert "1-10" in handle_command(s, "/n 0") and s.n == 3
    assert "bad value" in handle_command(s, "/temp hot") and s.temperature == 0.9
    assert handle_command(s, "/history on").startswith("history: on") and s.history_on
    assert "use /history" in handle_command(s, "/history maybe")
    s.history.append(("i", [], "a"))
    handle_command(s, "/reset")
    assert s.history == []
    assert handle_command(s, "/quit") == "QUIT" and "unknown" in handle_command(s, "/nope")
