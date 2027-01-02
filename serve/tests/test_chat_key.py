"""chat=1 on the engine's request line: the chat routes send it, the raw-completion routes do not (mock engine)."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

MSGS = [{"role": "user", "content": "hi"}]


class ChatKey(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, ["Hello."], max_context=4096)
        httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m"), port=0)
        self.port = httpd.server_address[1]
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

    def keys(self, path, **body) -> list[str]:
        """The sampling keys of the engine's request line for one POST."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, body=json.dumps({"model": "m", **body}).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            self.assertEqual(r.status, 200, r.read())
            r.read()
        finally:
            c.close()
        return ProcessEngine.sampling_keys(self.engine.requests[-1][1]).split()

    def test_chat_routes_send_it(self):
        for path, body in (("/v1/chat/completions", {"messages": MSGS, "max_tokens": 8}),
                           ("/v1/messages", {"messages": MSGS, "max_tokens": 8}),
                           ("/v1/responses", {"input": "hi", "max_output_tokens": 16})):
            self.assertIn("chat=1", self.keys(path, **body), path)

    def test_raw_completions_do_not_whatever_the_body_says(self):
        for path, body in (("/v1/completions", {"prompt": "hi", "max_tokens": 4}),
                           ("/api/v1/generate", {"prompt": "hi", "max_length": 4})):
            self.assertNotIn("chat=1", self.keys(path, chat=1, _chat=True, **body), path)


if __name__ == "__main__":
    unittest.main()
