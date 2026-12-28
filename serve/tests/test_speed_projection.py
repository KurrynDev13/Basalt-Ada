"""experimental_speed_projection: the request line's `cvec=0|1`, which turns the control vector a server loaded off
(`cvec_set_enabled` in src/models/qwen4exp/kernels/cvec.cu) or leaves it on."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KEY = "experimental_speed_projection"


class Served(unittest.TestCase):
    """One chat request through the server; `defaults` are the server's sampling defaults (its model entry's)."""

    defaults: dict = {}

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok", max_context=4096)
        self.httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                                   sampling_defaults=dict(self.defaults)), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def sent(self, **extra) -> str:
        return self.asked("/v1/chat/completions",
                          {"model": "basalt", "max_tokens": 4, "temperature": 0,
                           "messages": [{"role": "user", "content": "hi"}], **extra})

    def sent_completion(self, **extra) -> str:
        return self.asked("/v1/completions", {"model": "basalt", "prompt": "hi", "max_tokens": 4, **extra})

    def asked(self, path: str, body: dict) -> str:
        """The sampling keys of the one request the engine was sent for this body."""
        self.engine.requests.clear()
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
        return ProcessEngine.sampling_keys(self.engine.requests[0][1])


class Http(Served):
    def test_false_reaches_the_engine_as_cvec_0(self):
        self.assertIn(" cvec=0", self.sent(**{KEY: False}))
        self.assertIn(" cvec=1", self.sent(**{KEY: True}))

    def test_absent_sends_no_cvec_key(self):
        for extra in ({}, {KEY: None}):
            with self.subTest(extra=extra):
                self.assertNotIn("cvec=", self.sent(**extra))

    def test_the_raw_api_carries_the_field_too(self):
        self.assertNotIn("cvec=", self.sent_completion())
        self.assertIn(" cvec=0", self.sent_completion(**{KEY: False}))
        self.assertIn(" cvec=1", self.sent_completion(**{KEY: True}))


class StartsOff(Served):
    """`experimental-speed-projection: off` on the model entry: the default the server sends for a request
    that leaves the key out, and a request can still ask for the vector."""

    defaults = {KEY: False}

    def test_the_default_sends_cvec_0(self):
        self.assertIn(" cvec=0", self.sent())

    def test_the_request_still_asks_for_the_vector(self):
        self.assertIn(" cvec=1", self.sent(**{KEY: True}))

    def test_the_raw_api_takes_the_default_and_the_override(self):
        self.assertIn(" cvec=0", self.sent_completion())
        self.assertIn(" cvec=1", self.sent_completion(**{KEY: True}))

    def test_the_raw_api_refuses_a_value_that_is_not_a_bool(self):
        body = {"model": "basalt", "prompt": "hi", "max_tokens": 4, KEY: "yes"}
        req = urllib.request.Request(self.base + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as got:
            urllib.request.urlopen(req, timeout=30)
        self.assertEqual(got.exception.code, 400)


class RequestLine(unittest.TestCase):
    def test_off_asks_for_the_stock_model(self):
        self.assertEqual(ProcessEngine.projection_key({KEY: False}), " cvec=0")

    def test_on_and_absent_leave_the_vector_on(self):
        self.assertEqual(ProcessEngine.projection_key({KEY: True}), " cvec=1")
        self.assertEqual(ProcessEngine.projection_key({}), "")

    def test_only_a_bool_switches(self):
        for value in (None, 0, 1, "false", "true", [], {}):
            self.assertEqual(ProcessEngine.projection_key({KEY: value}), "", value)

    def test_it_travels_with_the_other_sampling_keys(self):
        self.assertEqual(ProcessEngine.sampling_keys({KEY: False, "temperature": 0.0}), " cvec=0")
        self.assertEqual(ProcessEngine.sampling_keys({KEY: True, "top_p": 0.5}), " top_p=0.5 cvec=1")
        self.assertEqual(ProcessEngine.sampling_keys({"temperature": 0.5}), " temperature=0.5")


if __name__ == "__main__":
    unittest.main()
