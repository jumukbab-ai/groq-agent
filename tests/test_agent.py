"""Unit and integration tests for Groq AI Agent tools, core loop, and FastAPI server."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace

from agent.core import GroqAgent
from agent.tools import execute_tool, get_tool_schemas
from server import app


def _asgi_request(method: str, path: str, json_body: dict | None = None) -> tuple[int, str]:
    """Minimal ASGI caller for testing FastAPI endpoints without external HTTP test deps."""
    body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"host", b"testserver")]
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent_body = False
    status_code = 500
    chunks: list[bytes] = []
    done_event = asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done_event.set()

    asyncio.run(app(scope, receive, send))
    return status_code, b"".join(chunks).decode("utf-8", errors="replace")


def _make_chunk(
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list | None = None,
    usage: dict | None = None,
):
    delta = SimpleNamespace(content=content, reasoning=reasoning, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta)
    x_groq = SimpleNamespace(usage=SimpleNamespace(**usage)) if usage else None
    return SimpleNamespace(choices=[choice], x_groq=x_groq, usage=None)


class _MockGroqClient:
    """Simulates a two-iteration streaming Groq tool-calling conversation."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        call_num = len(self.calls)
        if call_num == 1:
            tc_part1 = SimpleNamespace(
                index=0,
                id="call_py_1",
                function=SimpleNamespace(name="run_python", arguments='{"code": "print(6 * '),
            )
            tc_part2 = SimpleNamespace(
                index=0,
                id=None,
                function=SimpleNamespace(name="", arguments='7)"}'),
            )
            return iter(
                [
                    _make_chunk(tool_calls=[tc_part1]),
                    _make_chunk(
                        tool_calls=[tc_part2],
                        usage={"prompt_tokens": 120, "completion_tokens": 25, "completion_time": 0.05},
                    ),
                ]
            )

        return iter(
            [
                _make_chunk(reasoning="6 * 7 = 42 확인 완료."),
                _make_chunk(content="계산 결과는 "),
                _make_chunk(
                    content="**42**입니다.",
                    usage={"prompt_tokens": 180, "completion_tokens": 15, "completion_time": 0.03},
                ),
            ]
        )


class ToolsTestCase(unittest.TestCase):
    def test_get_tool_schemas_filtering(self) -> None:
        all_tools = get_tool_schemas()
        self.assertEqual(len(all_tools), 5)
        for tool in all_tools:
            props = tool["function"]["parameters"]["properties"]
            for prop_schema in props.values():
                self.assertNotIn("minimum", prop_schema)
                self.assertNotIn("maximum", prop_schema)
        filtered = get_tool_schemas(["run_python", "web_search", "get_weather"])
        names = {t["function"]["name"] for t in filtered}
        self.assertEqual(names, {"run_python", "web_search", "get_weather"})

    def test_get_weather_for_korean_city(self) -> None:
        from unittest.mock import patch

        fake_forecast = {
            "timezone": "Asia/Seoul",
            "current": {
                "time": "2026-12-15T15:00",
                "temperature_2m": 3.5,
                "apparent_temperature": 0.2,
                "relative_humidity_2m": 52,
                "precipitation": 0.0,
                "weather_code": 1,
                "wind_speed_10m": 11.2,
            },
            "daily": {
                "time": ["2026-12-15", "2026-12-16"],
                "weather_code": [1, 2],
                "temperature_2m_min": [-3.0, -2.1],
                "temperature_2m_max": [5.2, 6.4],
                "precipitation_probability_max": [10, 20],
                "precipitation_sum": [0.0, 0.0],
                "wind_speed_10m_max": [15.0, 12.5],
            },
        }
        with patch("agent.tools._http_get_json", return_value=fake_forecast):
            res = execute_tool("get_weather", {"location": "경기도 안산시", "days": 2})
        self.assertTrue(res.ok)
        data = json.loads(res.output)
        self.assertEqual(data["location"], "경기도 안산시")
        self.assertEqual(data["current"]["condition"], "대체로 맑음")
        self.assertEqual(len(data["daily_forecast"]), 2)
        self.assertEqual(data["daily_forecast"][1]["date"], "2026-12-16")
        self.assertEqual(data["daily_forecast"][1]["temp_max_c"], 6.4)

    def test_get_current_time(self) -> None:
        res = execute_tool("get_current_time", {"timezone": "Asia/Seoul"})
        self.assertTrue(res.ok)
        data = json.loads(res.output)
        self.assertEqual(data["timezone"], "Asia/Seoul")
        self.assertIn("date", data)
        self.assertIn("weekday", data)

    def test_run_python_calculation_and_png_artifact(self) -> None:
        code = (
            "from PIL import Image\n"
            "print('sum=', sum(range(1, 11)))\n"
            "img = Image.new('RGB', (40, 40), '#DF4424')\n"
            "img.save('sample.png')\n"
        )
        res = execute_tool("run_python", {"code": code})
        self.assertTrue(res.ok)
        data = json.loads(res.output)
        self.assertEqual(data["returncode"], 0)
        self.assertIn("sum= 55", data["stdout"])
        self.assertEqual(len(res.artifacts), 1)
        self.assertTrue(res.artifacts[0]["data_url"].startswith("data:image/png;base64,"))

    def test_run_python_timeout(self) -> None:
        res = execute_tool("run_python", {"code": "import time\ntime.sleep(5)", "timeout": 1})
        self.assertFalse(res.ok)
        self.assertIn("timed out", res.output)

    def test_fetch_webpage_blocks_ssrf(self) -> None:
        res = execute_tool("fetch_webpage", {"url": "http://127.0.0.1:8000/api/health"})
        self.assertFalse(res.ok)
        self.assertIn("blocked", res.output)

        res_file = execute_tool("fetch_webpage", {"url": "file:///etc/passwd"})
        self.assertFalse(res_file.ok)
        self.assertIn("Only http and https", res_file.output)


class AgentLoopTestCase(unittest.TestCase):
    def test_multi_step_tool_calling_stream(self) -> None:
        mock_client = _MockGroqClient()
        agent = GroqAgent(model="openai/gpt-oss-120b", client=mock_client)
        events = list(agent.run_stream([], "6 곱하기 7은?"))

        types = [e["type"] for e in events]
        self.assertIn("tool_call", types)
        self.assertIn("tool_result", types)
        self.assertIn("reasoning_delta", types)
        self.assertIn("assistant_delta", types)
        self.assertIn("metrics", types)
        self.assertEqual(types[-1], "done")

        tool_result_evt = next(e for e in events if e["type"] == "tool_result")
        self.assertTrue(tool_result_evt["ok"])
        self.assertIn("42", tool_result_evt["output"])

        final_text = "".join(e["content"] for e in events if e["type"] == "assistant_delta")
        self.assertEqual(final_text, "계산 결과는 **42**입니다.")

        metrics_evt = next(e for e in events if e["type"] == "metrics")
        self.assertEqual(metrics_evt["iterations"], 2)
        self.assertGreater(metrics_evt["tokens_per_sec"], 0)
        self.assertEqual(len(mock_client.calls), 2)

    def test_retries_on_tool_use_failed_bad_request(self) -> None:
        from agent.core import BadRequestError

        calls = []

        def _create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise BadRequestError("tool_use_failed: failed to call a function")
            return iter([_make_chunk(content="정상 재시도 답변입니다.")])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        agent = GroqAgent(model="openai/gpt-oss-120b", client=client)
        text, _ = agent.run("테스트 질문")
        self.assertEqual(text, "정상 재시도 답변입니다.")
        self.assertEqual(len(calls), 2)
        self.assertIn("tools", calls[0])
        self.assertNotIn("tools", calls[1])

    def test_retries_on_api_error_tool_validation_failed(self) -> None:
        from agent.core import APIError

        calls = []

        def _create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise APIError("Tool call validation failed: parameters for tool web_search did not match schema")
            return iter([_make_chunk(content="검증 오류 재시도 완료")])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        agent = GroqAgent(model="openai/gpt-oss-120b", client=client)
        text, _ = agent.run("최신 뉴스 검색해줘")
        self.assertEqual(text, "검증 오류 재시도 완료")
        self.assertEqual(len(calls), 2)

    def test_parallel_tool_calls_with_same_index_do_not_merge(self) -> None:
        calls = []

        def _create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                tc1 = SimpleNamespace(
                    index=0,
                    id="call_a",
                    function=SimpleNamespace(name="get_current_time", arguments='{"timezone": "Asia/Seoul"}'),
                )
                tc2 = SimpleNamespace(
                    index=0,
                    id="call_b",
                    function=SimpleNamespace(name="run_python", arguments='{"code": "print(2 + 2)"}'),
                )
                return iter([_make_chunk(tool_calls=[tc1]), _make_chunk(tool_calls=[tc2])])
            return iter([_make_chunk(content="두 도구 모두 정상 실행됨")])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        agent = GroqAgent(model="openai/gpt-oss-120b", client=client)
        events = list(agent.run_stream([], "시간과 2+2 알려줘"))
        tool_results = [e for e in events if e["type"] == "tool_result"]
        self.assertEqual(len(tool_results), 2)
        self.assertTrue(all(r["ok"] for r in tool_results))
        self.assertEqual({r["name"] for r in tool_results}, {"get_current_time", "run_python"})

    def test_strips_stale_tool_dumps_and_refreshes_system_prompt(self) -> None:
        calls = []

        def _create(**kwargs):
            calls.append(kwargs)
            return iter([_make_chunk(content="간결한 답변")])

        stale_history = [
            {"role": "system", "content": "OLD STALE PROMPT"},
            {"role": "user", "content": "이전 질문"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "x" * 9000},
            {"role": "assistant", "content": "이전 최종 답변"},
        ]
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        agent = GroqAgent(model="openai/gpt-oss-120b", client=client)
        text, _ = agent.run("내일 안산 날씨는?", history=stale_history)
        self.assertEqual(text, "간결한 답변")
        sent_messages = calls[0]["messages"]
        self.assertIn("get_weather", sent_messages[0]["content"])
        self.assertTrue(all(m["role"] != "tool" for m in sent_messages))

    def test_retries_compactly_on_413_request_too_large(self) -> None:
        from agent.core import APIError

        calls = []

        def _create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise APIError("Error code: 413 - Request too large for model on tokens per minute (TPM): Limit 8000")
            return iter([_make_chunk(content="토큰 축소 후 정상 응답")])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        agent = GroqAgent(model="openai/gpt-oss-120b", client=client)
        text, _ = agent.run("긴 대화 이어서 답변해줘")
        self.assertEqual(text, "토큰 축소 후 정상 응답")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("tools", calls[1])


class ServerTestCase(unittest.TestCase):
    def test_health_and_config(self) -> None:
        status, body = _asgi_request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

        status_cfg, body_cfg = _asgi_request("GET", "/api/config")
        self.assertEqual(status_cfg, 200)
        cfg = json.loads(body_cfg)
        self.assertGreaterEqual(len(cfg["models"]), 4)
        self.assertEqual(len(cfg["tools"]), 5)

    def test_index_serves_html(self) -> None:
        status, body = _asgi_request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Groq AI Agent", body)

    def test_chat_requires_key_when_not_demo(self) -> None:
        status, body = _asgi_request(
            "POST",
            "/api/chat",
            {"session_id": "t_nokey", "message": "안녕", "demo_mode": False},
        )
        self.assertEqual(status, 200)
        self.assertIn("GROQ_API_KEY", body)

    def test_chat_demo_mode_runs_python_and_generates_chart(self) -> None:
        status, body = _asgi_request(
            "POST",
            "/api/chat",
            {
                "session_id": "t_demo",
                "message": "매월 50만 원 복리 투자 그래프 계산해줘",
                "demo_mode": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertIn('"type": "tool_call"', body)
        self.assertIn('"name": "run_python"', body)
        self.assertIn("compound_growth.png", body)
        self.assertIn("data:image/png;base64,", body)
        self.assertIn('"type": "done"', body)

        status_reset, _ = _asgi_request("POST", "/api/sessions/t_demo/reset")
        self.assertEqual(status_reset, 200)

    def test_verify_key_endpoint_cases(self) -> None:
        import io
        import urllib.error
        from unittest.mock import patch

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"data": [{"id": "openai/gpt-oss-120b"}, {"id": "llama-3.3-70b-versatile"}]}).encode()

        # 1. Valid live key (HTTP 200)
        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            status, body = _asgi_request("POST", "/api/verify-key", {"api_key": "gsk_live_example_key_1234567890"})
            self.assertEqual(status, 200)
            data = json.loads(body)
            self.assertTrue(data["valid"])
            self.assertEqual(data["status"], "verified")
            self.assertEqual(data["model_count"], 2)
            self.assertEqual(data["key_preview"], "gsk_••••7890")

        # 2. Invalid key (HTTP 401)
        err_401 = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/models", 401, "Unauthorized", {}, io.BytesIO(b"invalid")
        )
        with patch("urllib.request.urlopen", side_effect=err_401):
            status, body = _asgi_request("POST", "/api/verify-key", {"api_key": "gsk_bad_key_123456789012345"})
            self.assertEqual(status, 200)
            data = json.loads(body)
            self.assertFalse(data["valid"])
            self.assertEqual(data["status"], "invalid")

        # 3. Network unavailable with valid gsk_ format
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            status, body = _asgi_request("POST", "/api/verify-key", {"api_key": "gsk_offline_valid_key_987654321"})
            self.assertEqual(status, 200)
            data = json.loads(body)
            self.assertTrue(data["valid"])
            self.assertEqual(data["status"], "format_ok_offline")
            self.assertEqual(data["key_preview"], "gsk_••••4321")

        # 4. Network unavailable with invalid format
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            status, body = _asgi_request("POST", "/api/verify-key", {"api_key": "not_a_groq_key"})
            self.assertEqual(status, 200)
            data = json.loads(body)
            self.assertFalse(data["valid"])
            self.assertEqual(data["status"], "invalid_format")


if __name__ == "__main__":
    unittest.main()
