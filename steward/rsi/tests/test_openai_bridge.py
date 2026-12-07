"""Tests for the stdlib Anthropic-Messages <-> OpenAI-Chat-Completions local bridge."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from steward_rsi.openai_bridge import (
    BridgeConfig,
    OpenAIBridgeServer,
    anthropic_response_to_sse,
    anthropic_to_openai_request,
    openai_to_anthropic_response,
)


class TranslationTest(unittest.TestCase):
    def test_request_translation_with_tools_images_and_tool_result(self):
        anth = {
            "model": "deepseek-flash",
            "system": [{"type": "text", "text": "Be concise."}],
            "max_tokens": 1024,
            "tools": [{
                "name": "ego_observe",
                "description": "Observe the scene",
                "input_schema": {"type": "object", "properties": {"camera": {"type": "string"}}},
            }],
            "tool_choice": {"type": "auto"},
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Need to observe."},
                    {"type": "tool_use", "id": "tu_1", "name": "ego_observe", "input": {"camera": "static"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "seen cube"},
                ]},
            ],
        }
        oa = anthropic_to_openai_request(anth, model_override="local-4b", reasoning_effort="low")
        self.assertEqual(oa["model"], "local-4b")
        self.assertEqual(oa["reasoning_effort"], "low")
        self.assertEqual(oa["tools"][0]["function"]["name"], "ego_observe")
        self.assertEqual(oa["tool_choice"], "auto")
        self.assertEqual(oa["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(oa["messages"][1]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,QUJD")
        self.assertEqual(oa["messages"][2]["tool_calls"][0]["function"]["name"], "ego_observe")
        self.assertEqual(oa["messages"][2]["reasoning_content"], "Need to observe.")
        self.assertEqual(oa["messages"][3], {"role": "tool", "tool_call_id": "tu_1", "content": "seen cube"})

    def test_response_translation_with_reasoning_and_tool_calls(self):
        oa = {
            "id": "chatcmpl-1",
            "model": "local-180b",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Grasp the red block.",
                    "content": "Calling pick.",
                    "tool_calls": [{
                        "id": "call_7",
                        "type": "function",
                        "function": {"name": "skill_run", "arguments": '{"skill":"pick","target":"e:1"}'},
                    }],
                },
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
        }
        anth = openai_to_anthropic_response(oa)
        self.assertEqual(anth["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in anth["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(anth["content"][2]["input"], {"skill": "pick", "target": "e:1"})
        self.assertEqual(anth["usage"], {"input_tokens": 120, "output_tokens": 45})
        sse = anthropic_response_to_sse(anth).decode("utf-8")
        self.assertIn("event: message_start", sse)
        self.assertIn("thinking_delta", sse)
        self.assertIn("input_json_delta", sse)
        self.assertIn("event: message_stop", sse)


class BridgeServerTest(unittest.TestCase):
    def test_round_trip_and_trace_capture(self):
        seen = {}

        def fake_transport(url, headers, body, timeout):
            seen["url"] = url
            seen["auth"] = headers.get("Authorization")
            seen["body"] = json.loads(body.decode("utf-8"))
            resp = {
                "id": "c1",
                "model": "local-4b",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "reasoning_content": "done", "content": "OK"},
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            }
            return 200, json.dumps(resp).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "trace.jsonl"
            srv = OpenAIBridgeServer(
                BridgeConfig(upstream_base_url="http://127.0.0.1:9999/v1", model="local-4b",
                             api_key="SECRET_TOKEN_XYZ", trace_path=trace),
                transport=fake_transport,
            ).start()
            try:
                req = urllib.request.Request(
                    f"{srv.base_url}/v1/messages",
                    data=json.dumps({
                        "model": "deepseek-flash",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "ping"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["model"], "local-4b")
                self.assertEqual(body["content"][0], {"type": "thinking", "thinking": "done"})
                self.assertEqual(body["content"][1], {"type": "text", "text": "OK"})
                self.assertEqual(seen["url"], "http://127.0.0.1:9999/v1/chat/completions")
                self.assertEqual(seen["auth"], "Bearer SECRET_TOKEN_XYZ")
                self.assertTrue(trace.is_file())
                trow = json.loads(trace.read_text(encoding="utf-8").strip())
                self.assertEqual(trow["assistant_message"]["reasoning_content"], "done")
                self.assertNotIn("SECRET_TOKEN_XYZ", trace.read_text(encoding="utf-8"))
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
