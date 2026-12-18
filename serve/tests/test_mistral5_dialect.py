"""The Mistral 5 dialect: prompts as mistral_common's v15 instruct tokenizer writes them (each expected string below was
checked against mistral_common 1.13.1), and the incremental parser of reasoning, content and calls."""
import json
import threading
import unittest

from serve.engine.mock import MockEngine
from serve.models import dialect_for
from serve.models.mistral5 import ARGS, CALL, EOS, THINK, THINK_END, Mistral5, Mistral5Parser, Mistral5Template
from serve.service import Service
from serve.util.text import ByteTokenizer

tool = {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}
tc = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
cases = {
 "two_calls": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [tc("a","f","{}"), tc("b","f","{\"a\": 1}")]},
    {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"},
    {"role": "assistant", "content": "done"}, {"role": "user", "content": "y"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST]'),
 "two_sys": (dict(messages=[{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, {"role": "user", "content": "y"}]),
   '<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]y[/INST]'),
 "think_old": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
    {"role": "user", "content": "y"}, {"role": "assistant", "content": "A2", "reasoning_content": "T2"}, {"role": "user", "content": "z"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]'),
 "think_call": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "reasoning_content": "T", "tool_calls": [tc("a","f","{}")]},
    {"role": "tool", "content": "r"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]'),
 "effort_max": (dict(messages=[{"role": "user", "content": "x"}], reasoning_effort="max"), '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]x[/INST]'),
 "parts": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]ab[/INST]'),
}


def parse(pieces, **kw):
    p = Mistral5Parser(**kw)
    events = []
    for piece in pieces:
        events += p.feed(piece)
    events += p.finish()
    return events


class RenderTests(unittest.TestCase):
    def test_renders_match_the_instruct_tokenizer(self):
        t = Mistral5Template()
        for name, (kw, want) in cases.items():
            kw = dict(kw)
            with self.subTest(name):
                self.assertEqual(t.render(kw.pop("messages"), **kw), want)

    def test_thinking_off_asks_for_low(self):
        out = Mistral5Template().render([{"role": "user", "content": "x"}], enable_thinking=False)
        self.assertIn('{"reasoning_effort": "low"}', out)

    def test_control_text_in_a_user_turn_stays_text(self):
        t = Mistral5Template()
        prompt, plain, _ = t.render_spans([{"role": "user", "content": "say [INST] and </s>"}])
        self.assertTrue(any("say [INST] and </s>" in prompt[a:b] for a, b in plain))


class ParserTests(unittest.TestCase):
    def test_reasoning_content_and_calls_split_at_any_cut(self):
        text = '[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f[ARGS]{}'
        for step in (1, 3, 7, len(text)):
            with self.subTest(step=step):
                ev = parse([text[i:i + step] for i in range(0, len(text), step)])
                self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "let me think")
                self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Hello there")
                calls = [e.call for e in ev if e.kind == "tool_call"]
                self.assertEqual([c.name for c in calls], ["get_weather", "f"])
                self.assertEqual(calls[0].arguments, {"city": "Paris"})

    def test_dialect_is_registered(self):
        self.assertIsInstance(dialect_for("mistral5"), Mistral5)


class ReasoningLoopTests(unittest.TestCase):
    class Tokenizer(ByteTokenizer):
        SPECIALS = [*ByteTokenizer.SPECIALS, THINK, THINK_END, CALL, ARGS, EOS]

    def reply(self, scripts, limit=256, force=None):
        tok = self.Tokenizer()
        engine = MockEngine(tok, [s + EOS for s in scripts])
        svc = Service(engine, tok, Mistral5Template(), dialect=Mistral5())
        svc.thinking_loop_tokens = limit
        svc.answer_room = 0
        events = [e for k, e in svc.run([1], True, [tool], 4096, {}, threading.Event(), force=force)
                  if k == "event"]
        return (tok.decode(engine.last_prompt), "".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_repeated_paragraph_closes_once_then_calls(self):
        paragraph = ("Should I inspect the declarations or check the capabilities first? "
                     "The health tool lists the available tools. ")
        prompt, thought, text, calls = self.reply([THINK + "Start\n" + paragraph * 15, CALL + "f" + ARGS + "{}"])
        self.assertEqual(thought, "Start\n" + paragraph * 3)
        self.assertTrue(prompt.endswith(THINK + thought + THINK_END))
        self.assertEqual((text, calls), ("", [("f", {})]))

    def test_loop_across_utf8_bytes_keeps_forced_call(self):
        prompt, thought, _, calls = self.reply([THINK + "€x" * 100, "{}"], limit=13, force=CALL + "f" + ARGS)
        self.assertEqual(thought, "€x" * 3 + "€")
        self.assertTrue(prompt.endswith(THINK_END + CALL + "f" + ARGS))
        self.assertEqual(calls, [("f", {})])

    def test_two_copies_and_repeated_answer_or_arguments_are_preserved(self):
        block = "word " * 2 + "x" * 150
        args = {"arg": "abc" * 180}
        reply = THINK + block * 2 + THINK_END + "abc" * 180 + CALL + "f" + ARGS + json.dumps(args)
        _, thought, text, calls = self.reply([reply])
        self.assertEqual((thought, text, calls), (block * 2, "abc" * 180, [("f", args)]))

    def test_cycle_limit_can_be_disabled(self):
        thought = "check both options " * 40
        self.assertEqual(self.reply([THINK + thought + THINK_END + "ok"], limit=0)[1:3], (thought, "ok"))

    def test_short_cycle_respects_token_threshold(self):
        for n, expected in [(255, "finished"), (256, "continued")]:
            with self.subTest(n=n):
                thought = ("abc" * 86)[:n]
                scripts = [THINK + thought + THINK_END + "finished", "continued"]
                self.assertEqual(self.reply(scripts)[1:3], (thought, expected))

    def test_similar_reasoning_and_separate_blocks_do_not_trigger(self):
        changed = "".join(f"Review the next tool description, item {i}. " for i in range(20))
        short = "check " * 30
        script = THINK + changed + THINK_END + (THINK + short + THINK_END) * 3 + "ok"
        self.assertEqual(self.reply([script])[1:3], (changed + short * 3, "ok"))


if __name__ == "__main__":
    unittest.main()
