"""Moon-Beam 1.5. The pack template owns role markers and both thinking modes."""
from serve import frontend
from serve.models import Dialect
from serve.models.glm5next import GlmParser


class MoonBeam(Dialect):
    name = "bailingmoe3"
    stop_texts = ("<|role_end|>", "<|endoftext|>")
    reasoning_close = "</think>"
    call_newlines = 1
    caps = {**Dialect.caps, "supports_tool_calls": True, "supports_parallel_tool_calls": True,
            "supports_system_role": True}

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        # Both templates wrap each argument in arg_key and arg_value XML tags.
        return GlmParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return "<tool_call>" + (name or "")

    def unguarded_opening(self, name, tools):
        return self.forced_opening(name)
