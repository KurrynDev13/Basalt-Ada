"""Text protocol tests for bailingmoe3."""
from pathlib import Path

from serve.models import Dialect, dialect_for


def test_bailing_roles_and_thinking():
    d = dialect_for("bailingmoe3")
    assert d.caps.keys() >= Dialect.caps.keys()
    assert d.caps["supports_reasoning_effort"] is False
    assert d.stop_texts == ("<|role_end|>", "<|endoftext|>")
    source = (Path(__file__).parent / "fixtures/bailingmoe3_chat_template.jinja").read_text(encoding="utf-8")
    prompt = d.template(source)
    for thinking in (False, True):
        value = prompt.render([{"role": "user", "content": "π"}], enable_thinking=thinking)
        mode = "on" if thinking else "off"
        assert value == f"<role>SYSTEM</role>detailed thinking {mode}<|role_end|><role>HUMAN</role>π<|role_end|><role>ASSISTANT</role>\n<think>" + ("" if thinking else "</think>")
    parser = d.parser(True, None)
    events = parser.feed("reason</thi") + parser.feed("nk>answer") + parser.finish()
    assert "".join(e.text for e in events if e.kind == "reasoning") == "reason"
    assert "".join(e.text for e in events if e.kind == "content") == "answer"


def test_bailing_tool_fragments():
    text = "<tool_call>add<arg_key>x</arg_key>\n<arg_value>2</arg_value>\n</tool_call>"
    tools = [{"name": "add", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}]
    for cut in range(len(text)+1):
        parser = dialect_for("bailingmoe3").parser(False, tools)
        events = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.finish()
        calls = [e.call for e in events if e.kind == "tool_call"]
        assert [(c.name, c.arguments) for c in calls] == [("add", {"x": 2})]
