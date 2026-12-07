"""Stdlib Anthropic-Messages <-> OpenAI-Chat-Completions local controller proxy.

Steward's Robot Harness speaks the Anthropic Messages protocol (``POST /v1/messages``) when
pointed at ``DEEPSEEK_BASE_URL``. Open-weight models served on NPU/GPU via ``sglang`` or ``vllm``
(e.g. a local 4B student or 180B teacher) speak OpenAI Chat Completions
(``POST /v1/chat/completions``).

This module runs a zero-dependency local HTTP bridge outside ``steward/dsh/`` so any
OpenAI-compatible endpoint can drive Steward without modifying the upstream Harness. It supports
text, base64 images, tool calls/results, optional ``reasoning_content`` passthrough, both JSON
and SSE streaming responses, and optional ``trace.jsonl`` capture for SFT distillation.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from .providers import redact

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


def _default_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def _system_text(system) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for blk in system:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text", "")))
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(p for p in parts if p)
    return ""


def _tool_result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict):
                if blk.get("type") == "text":
                    parts.append(str(blk.get("text", "")))
                elif blk.get("type") == "image":
                    parts.append("[image]")
                else:
                    parts.append(json.dumps(blk, ensure_ascii=False))
            else:
                parts.append(str(blk))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False) if content is not None else ""


def _content_part_to_openai(blk: dict) -> dict | None:
    btype = blk.get("type")
    if btype == "text":
        return {"type": "text", "text": str(blk.get("text", ""))}
    if btype == "image":
        src = blk.get("source") or {}
        if src.get("type") == "base64":
            media = src.get("media_type", "image/png")
            data = src.get("data", "")
            return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
        if src.get("type") == "url" and src.get("url"):
            return {"type": "image_url", "image_url": {"url": str(src["url"])}}
    return None


def anthropic_to_openai_request(payload: dict, model_override: str = "",
                                reasoning_effort: str = "") -> dict:
    """Translate an Anthropic ``/v1/messages`` JSON body into an OpenAI ``/chat/completions`` body."""
    messages: list[dict] = []
    sys_text = _system_text(payload.get("system"))
    if sys_text:
        messages.append({"role": "system", "content": sys_text})

    for msg in payload.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            text_parts = []
            tool_calls = []
            reasoning_parts = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    reasoning_parts.append(str(blk.get("thinking", "")))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
                    })
            out_msg: dict = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else ""}
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            if reasoning_parts:
                out_msg["reasoning_content"] = "\n".join(reasoning_parts)
            messages.append(out_msg)
            continue

        # User message: may contain tool_result blocks interleaved with text/image blocks.
        user_parts = []
        for blk in content:
            if not isinstance(blk, dict):
                user_parts.append({"type": "text", "text": str(blk)})
                continue
            if blk.get("type") == "tool_result":
                if user_parts:
                    messages.append({"role": "user", "content": user_parts if len(user_parts) > 1 or user_parts[0]["type"] != "text" else user_parts[0]["text"]})
                    user_parts = []
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(blk.get("tool_use_id", "")),
                    "content": _tool_result_text(blk.get("content")),
                })
                # Forward any embedded images in a tool_result as a follow-up user image block.
                if isinstance(blk.get("content"), list):
                    imgs = [_content_part_to_openai(x) for x in blk["content"]
                            if isinstance(x, dict) and x.get("type") == "image"]
                    imgs = [x for x in imgs if x is not None]
                    if imgs:
                        user_parts.extend(imgs)
            else:
                part = _content_part_to_openai(blk)
                if part is not None:
                    user_parts.append(part)
        if user_parts:
            if len(user_parts) == 1 and user_parts[0]["type"] == "text":
                messages.append({"role": "user", "content": user_parts[0]["text"]})
            else:
                messages.append({"role": "user", "content": user_parts})

    out: dict = {
        "model": model_override or str(payload.get("model", "")),
        "messages": messages,
        "stream": False,
    }
    if payload.get("max_tokens") is not None:
        out["max_tokens"] = int(payload["max_tokens"])
    if payload.get("temperature") is not None:
        out["temperature"] = float(payload["temperature"])
    if payload.get("top_p") is not None:
        out["top_p"] = float(payload["top_p"])
    if payload.get("stop_sequences"):
        out["stop"] = list(payload["stop_sequences"])
    if reasoning_effort:
        out["reasoning_effort"] = reasoning_effort

    tools = []
    for tool in payload.get("tools") or []:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        tools.append({
            "type": "function",
            "function": {
                "name": str(tool["name"]),
                "description": str(tool.get("description", "")),
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    if tools:
        out["tools"] = tools
        tc = payload.get("tool_choice")
        if isinstance(tc, dict):
            tct = tc.get("type")
            if tct == "auto":
                out["tool_choice"] = "auto"
            elif tct == "any":
                out["tool_choice"] = "required"
            elif tct == "tool" and tc.get("name"):
                out["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}
    return out


def openai_to_anthropic_response(data: dict, fallback_model: str = "") -> dict:
    """Translate an OpenAI ``/chat/completions`` JSON response into an Anthropic Messages response."""
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    blocks: list[dict] = []

    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})

    text = msg.get("content")
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})
    elif isinstance(text, list):
        joined = "\n".join(str(p.get("text", "")) for p in text if isinstance(p, dict) and p.get("text"))
        if joined:
            blocks.append({"type": "text", "text": joined})

    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                parsed = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = {}
        blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
            "name": str(fn.get("name", "")),
            "input": parsed,
        })

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    finish = choice.get("finish_reason")
    if finish == "tool_calls" or any(b["type"] == "tool_use" for b in blocks):
        stop_reason = "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    usage = data.get("usage") or {}
    return {
        "id": str(data.get("id") or f"msg_{uuid.uuid4().hex[:16]}"),
        "type": "message",
        "role": "assistant",
        "model": str(data.get("model") or fallback_model),
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def anthropic_response_to_sse(resp: dict) -> bytes:
    """Encode an Anthropic Messages dict as a standard Anthropic SSE event stream."""
    events: list[str] = []

    def emit(event: str, payload: dict) -> None:
        events.append(f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n")

    start_msg = {
        "id": resp["id"],
        "type": "message",
        "role": "assistant",
        "model": resp["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": resp["usage"]["input_tokens"], "output_tokens": 0},
    }
    emit("message_start", {"type": "message_start", "message": start_msg})

    for idx, blk in enumerate(resp.get("content") or []):
        btype = blk.get("type")
        if btype == "thinking":
            emit("content_block_start", {"type": "content_block_start", "index": idx,
                                         "content_block": {"type": "thinking", "thinking": ""}})
            emit("content_block_delta", {"type": "content_block_delta", "index": idx,
                                         "delta": {"type": "thinking_delta", "thinking": blk.get("thinking", "")}})
            emit("content_block_stop", {"type": "content_block_stop", "index": idx})
        elif btype == "text":
            emit("content_block_start", {"type": "content_block_start", "index": idx,
                                         "content_block": {"type": "text", "text": ""}})
            emit("content_block_delta", {"type": "content_block_delta", "index": idx,
                                         "delta": {"type": "text_delta", "text": blk.get("text", "")}})
            emit("content_block_stop", {"type": "content_block_stop", "index": idx})
        elif btype == "tool_use":
            emit("content_block_start", {"type": "content_block_start", "index": idx,
                                         "content_block": {"type": "tool_use", "id": blk["id"],
                                                           "name": blk["name"], "input": {}}})
            emit("content_block_delta", {"type": "content_block_delta", "index": idx,
                                         "delta": {"type": "input_json_delta",
                                                   "partial_json": json.dumps(blk.get("input", {}), ensure_ascii=False)}})
            emit("content_block_stop", {"type": "content_block_stop", "index": idx})

    emit("message_delta", {"type": "message_delta",
                           "delta": {"stop_reason": resp.get("stop_reason", "end_turn"), "stop_sequence": None},
                           "usage": {"output_tokens": resp["usage"]["output_tokens"]}})
    emit("message_stop", {"type": "message_stop"})
    return "".join(events).encode("utf-8")


@dataclass
class BridgeConfig:
    upstream_base_url: str
    model: str = ""
    api_key: str = ""
    reasoning_effort: str = ""
    timeout_s: float = 300.0
    trace_path: Path | None = None
    extra_headers: dict[str, str] | None = None


class OpenAIBridgeServer:
    """In-process threaded HTTP server translating Anthropic Messages -> OpenAI Chat Completions."""

    def __init__(self, cfg: BridgeConfig, host: str = "127.0.0.1", port: int = 0,
                 transport: Transport = _default_transport):
        self.cfg = cfg
        self.transport = transport
        self._trace_lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> "OpenAIBridgeServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _record_trace(self, oa_req: dict, oa_resp: dict, elapsed_s: float, status: int) -> None:
        if self.cfg.trace_path is None:
            return
        choice = (oa_resp.get("choices") or [{}])[0] if isinstance(oa_resp, dict) else {}
        row = {
            "ts": round(time.time(), 3),
            "elapsed_s": round(elapsed_s, 3),
            "status": status,
            "model": oa_resp.get("model") if isinstance(oa_resp, dict) else oa_req.get("model"),
            "request_messages": oa_req.get("messages"),
            "tools": oa_req.get("tools"),
            "assistant_message": choice.get("message") if isinstance(choice, dict) else None,
            "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
            "usage": oa_resp.get("usage") if isinstance(oa_resp, dict) else None,
        }
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._trace_lock:
            self.cfg.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cfg.trace_path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def _make_handler(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/") in ("", "/health", "/v1/health"):
                    self._send_json(200, {"ok": True, "upstream": bridge.cfg.upstream_base_url,
                                          "model": bridge.cfg.model})
                    return
                self._send_json(404, {"error": f"unknown path: {self.path}"})

            def do_POST(self):  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path not in ("/v1/messages", "/messages"):
                    self._send_json(404, {"error": f"unsupported endpoint: {path}"})
                    return
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except ValueError as err:
                    self._send_json(400, {"error": {"type": "invalid_request_error", "message": str(err)}})
                    return

                want_stream = bool(payload.get("stream"))
                oa_req = anthropic_to_openai_request(payload, model_override=bridge.cfg.model,
                                                     reasoning_effort=bridge.cfg.reasoning_effort)
                upstream = bridge.cfg.upstream_base_url.rstrip("/")
                if not upstream.endswith("/chat/completions"):
                    upstream = f"{upstream}/chat/completions"
                headers = {"Content-Type": "application/json", "Accept": "application/json"}
                if bridge.cfg.api_key:
                    headers["Authorization"] = f"Bearer {bridge.cfg.api_key}"
                if bridge.cfg.extra_headers:
                    headers.update(bridge.cfg.extra_headers)

                t0 = time.monotonic()
                try:
                    status, resp_bytes = bridge.transport(
                        upstream, headers, json.dumps(oa_req, ensure_ascii=False).encode("utf-8"),
                        bridge.cfg.timeout_s,
                    )
                except Exception as err:  # noqa: BLE001
                    msg = redact(str(err), bridge.cfg.api_key)
                    self._send_json(502, {"error": {"type": "api_error", "message": msg}})
                    return
                elapsed = time.monotonic() - t0

                if status >= 400:
                    err_text = redact(resp_bytes.decode("utf-8", errors="replace"), bridge.cfg.api_key)[:1000]
                    self._send_json(status, {"error": {"type": "upstream_error", "message": err_text}})
                    return

                try:
                    oa_resp = json.loads(resp_bytes.decode("utf-8"))
                except ValueError as err:
                    self._send_json(502, {"error": {"type": "api_error", "message": f"invalid upstream JSON: {err}"}})
                    return

                bridge._record_trace(oa_req, oa_resp, elapsed, status)
                anth = openai_to_anthropic_response(oa_resp, fallback_model=oa_req.get("model", ""))
                if want_stream:
                    sse = anthropic_response_to_sse(anth)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                else:
                    self._send_json(200, anth)

        return Handler


def probe_openai_endpoint(base_url: str, api_key: str = "", timeout_s: float = 10.0) -> tuple[bool, str]:
    """Read-only health/models probe for an OpenAI-compatible server (never logs the key)."""
    base = base_url.rstrip("/")
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for suffix in ("/models", "/health"):
        url = base + suffix
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return True, f"HTTP {resp.status} from {url} ({body[:120].strip()})"
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                return False, f"HTTP {err.code} auth error at {url}"
        except Exception as err:  # noqa: BLE001
            last_err = redact(str(err), api_key)
    return False, f"unreachable at {base} ({locals().get('last_err', 'no response')})"


def serve_forever(cfg: BridgeConfig, host: str = "127.0.0.1", port: int = 18742) -> None:
    """Run the bridge in the foreground until interrupted."""
    server = OpenAIBridgeServer(cfg, host=host, port=port)
    print(f"steward_rsi openai_bridge up on {server.base_url} -> {cfg.upstream_base_url} "
          f"(model={cfg.model or '<passthrough>'})", flush=True)
    server.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
