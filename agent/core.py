"""Lightweight Groq SDK Agent Loop with streaming & tool calling.

Uses the official `groq` Python SDK when installed, and transparently falls back
to a built-in OpenAI-compatible Groq REST/SSE client over stdlib `urllib` if
the SDK is not yet installed.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Generator
from types import SimpleNamespace
from typing import Any

try:
    from groq import (
        APIConnectionError,
        APIError,
        AuthenticationError,
        BadRequestError,
        Groq,
        RateLimitError,
    )
    HAS_GROQ_SDK = True
except ImportError:  # pragma: no cover
    HAS_GROQ_SDK = False
    Groq = None  # type: ignore[assignment]

    class APIError(Exception):
        pass

    class APIConnectionError(APIError):
        pass

    class AuthenticationError(APIError):
        pass

    class BadRequestError(APIError):
        pass

    class RateLimitError(APIError):
        pass

from .tools import execute_tool, get_tool_schemas


GROQ_API_BASE = "https://api.groq.com/openai/v1"

DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "id": "openai/gpt-oss-120b",
        "name": "OpenAI GPT-OSS 120B",
        "speed_tps": 500,
        "context_window": 131072,
        "tier": "production",
        "description": "추론과 도구 호출에 강한 플래그십 오픈 모델 (~500 t/s)",
    },
    {
        "id": "llama-3.3-70b-versatile",
        "name": "Llama 3.3 70B Versatile",
        "speed_tps": 280,
        "context_window": 131072,
        "tier": "production",
        "description": "균형 잡힌 범용 성능과 안정적인 함수 호출 (~280 t/s)",
    },
    {
        "id": "openai/gpt-oss-20b",
        "name": "OpenAI GPT-OSS 20B",
        "speed_tps": 1000,
        "context_window": 131072,
        "tier": "production",
        "description": "초고속 응답이 필요할 때 적합한 경량 모델 (~1,000 t/s)",
    },
    {
        "id": "llama-3.1-8b-instant",
        "name": "Llama 3.1 8B Instant",
        "speed_tps": 560,
        "context_window": 131072,
        "tier": "production",
        "description": "가볍고 빠른 즉답 및 간단한 자동화 작업용 (~560 t/s)",
    },
    {
        "id": "qwen/qwen3.8-27b",
        "name": "Qwen 3.8 27B (Preview)",
        "speed_tps": 450,
        "context_window": 131072,
        "tier": "preview",
        "description": "다국어·한국어 및 코딩에 강점이 있는 프리뷰 모델 (~450 t/s)",
    },
]

DEFAULT_SYSTEM_PROMPT = """\
당신은 Groq 초고속 추론 엔진 위에서 동작하는 유능한 AI 에이전트입니다.
사용자의 질문에 정확하고 간결하게 답하며, 필요할 때 제공된 도구를 적극적으로 활용하세요.

도구 사용 원칙:
1. 날씨, 기온, 강수 확률, 주간 예보 질문에는 웹 검색 대신 반드시 `get_weather` 도구를 우선 사용해 정확한 기상 데이터를 조회하세요.
2. 최신 정보, 뉴스, 사실 확인이 필요하면 `web_search`를 사용하고, 상세 내용이 필요하면 `fetch_webpage`로 본문을 읽으세요.
3. 수학 계산, 통계, 시뮬레이션, 데이터 분석, 차트/시각화가 필요하면 `run_python`으로 직접 코드를 실행해 정확한 수치와 그래프를 만드세요.
4. 날짜나 시간 기준이 필요한 질문에는 `get_current_time`으로 현재 시각을 먼저 확인하세요.
5. `run_python`으로 차트를 그릴 때는 matplotlib 또는 Pillow로 PNG를 생성하면 사용자 화면에 자동으로 표시됩니다.
6. 도구를 호출한 뒤에는 실행 결과를 바탕으로 핵심을 정리해 한국어로 친절하게 설명하세요.
"""


def _dict_to_namespace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _dict_to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_dict_to_namespace(item) for item in obj]
    return obj


class _FallbackGroqCompletions:
    """Minimal Groq-compatible SSE streaming client using stdlib urllib."""

    def __init__(self, api_key: str, base_url: str = GROQ_API_BASE) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def create(self, **kwargs: Any) -> Generator[Any, None, None]:
        payload = json.dumps(kwargs).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "User-Agent": "groq-agent-python/1.0",
            },
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401:
                raise AuthenticationError(body) from exc
            if exc.code == 429:
                raise RateLimitError(body) from exc
            if exc.code == 400:
                raise BadRequestError(body) from exc
            raise APIError(f"HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise APIConnectionError(str(exc.reason)) from exc

        def _iter_sse() -> Generator[Any, None, None]:
            with resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        parsed = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    yield _dict_to_namespace(parsed)

        return _iter_sse()


class _FallbackGroqClient:
    """Drop-in minimal subset of `groq.Groq` when the SDK is not installed."""

    def __init__(self, api_key: str) -> None:
        self.chat = SimpleNamespace(completions=_FallbackGroqCompletions(api_key))


def mask_api_key(api_key: str) -> str:
    """Return a masked display string such as gsk_••••1234."""
    key = (api_key or "").strip()
    if len(key) <= 8:
        return "••••"
    prefix = key[:4] if key.startswith("gsk_") else key[:3]
    return f"{prefix}••••{key[-4:]}"


def verify_groq_api_key(api_key: str, timeout: float = 8.0) -> dict[str, Any]:
    """Validate a Groq API key against Groq's /models endpoint.

    Returns a structured status dict without ever returning the raw API key.
    """
    key = (api_key or "").strip()
    if not key:
        return {
            "valid": False,
            "status": "empty",
            "message": "API 키를 입력해 주세요.",
        }

    looks_like_groq_key = key.startswith("gsk_") and len(key) >= 20
    key_preview = mask_api_key(key)

    req = urllib.request.Request(
        f"{GROQ_API_BASE}/models",
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "groq-agent-python/1.0",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        model_ids = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict) and m.get("id")]
        return {
            "valid": True,
            "status": "verified",
            "message": f"Groq API 키가 정상적으로 인증되었습니다 ({len(model_ids)}개 모델 사용 가능).",
            "key_preview": key_preview,
            "model_count": len(model_ids),
        }
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {
                "valid": False,
                "status": "invalid",
                "message": "유효하지 않은 Groq API 키입니다. Groq Console에서 키를 다시 확인해 주세요.",
                "key_preview": key_preview,
            }
        return {
            "valid": False,
            "status": "error",
            "message": f"Groq API 응답 오류 (HTTP {exc.code})",
            "key_preview": key_preview,
        }
    except (urllib.error.URLError, TimeoutError, OSError):
        if looks_like_groq_key:
            return {
                "valid": True,
                "status": "format_ok_offline",
                "message": "API 키 형식이 정상적으로 입력되었습니다 (현재 네트워크 제한으로 실시간 원격 인증은 생략됨).",
                "key_preview": key_preview,
                "offline": True,
            }
        return {
            "valid": False,
            "status": "invalid_format",
            "message": "Groq API 키 형식이 올바르지 않습니다 (`gsk_`로 시작하는 키를 입력해 주세요).",
            "key_preview": key_preview,
        }


class GroqAgent:
    """Multi-step tool-calling agent powered by the official Groq Python SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "openai/gpt-oss-120b",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        enabled_tools: list[str] | None = None,
        temperature: float = 0.4,
        max_iterations: int = 6,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.model = model
        self.system_prompt = system_prompt
        self.enabled_tools = enabled_tools
        self.temperature = temperature
        self.max_iterations = max_iterations
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise ValueError("GROQ_API_KEY가 설정되지 않았습니다.")
            if HAS_GROQ_SDK and Groq is not None:
                self._client = Groq(api_key=self.api_key)
            else:
                self._client = _FallbackGroqClient(api_key=self.api_key)
        return self._client

    def _prepare_messages(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build clean history with latest system prompt and compact past turns.

        Dropping raw tool dumps from earlier completed turns keeps requests well
        within Groq Free Tier TPM limits (e.g., 8,000 TPM) and prevents stale
        tool-call patterns from biasing new turns.
        """
        compact_past: list[dict[str, Any]] = []
        for msg in history:
            role = msg.get("role")
            if role == "user":
                content = str(msg.get("content") or "")
                compact_past.append({"role": "user", "content": content[:1500]})
            elif role == "assistant" and not msg.get("tool_calls"):
                content = str(msg.get("content") or "").strip()
                if content:
                    compact_past.append({"role": "assistant", "content": content[:1500]})

        # Keep at most the last 8 prior user/assistant messages
        compact_past = compact_past[-8:]
        return [{"role": "system", "content": self.system_prompt}, *compact_past]

    @staticmethod
    def _compact_messages_for_budget(
        messages: list[dict[str, Any]],
        max_chars: int = 11000,
    ) -> list[dict[str, Any]]:
        """Trim older turns / tool payloads if serialized size exceeds budget."""
        trimmed = [dict(m) for m in messages]

        def _size(msgs: list[dict[str, Any]]) -> int:
            return sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)

        # Find index of the latest user message (start of the current turn)
        last_user_idx = 0
        for i in range(len(trimmed) - 1, -1, -1):
            if trimmed[i].get("role") == "user":
                last_user_idx = i
                break

        # 1. Drop oldest prior-turn messages before last_user_idx
        while _size(trimmed) > max_chars and last_user_idx > 1:
            trimmed.pop(1)
            last_user_idx -= 1

        # 2. If still over budget inside current turn, truncate older tool results
        if _size(trimmed) > max_chars:
            tool_indices = [i for i in range(last_user_idx + 1, len(trimmed)) if trimmed[i].get("role") == "tool"]
            for idx in tool_indices[:-1]:
                content = str(trimmed[idx].get("content") or "")
                if len(content) > 600:
                    trimmed[idx]["content"] = content[:600] + "\n... [compacted for token budget]"
            if _size(trimmed) > max_chars and tool_indices:
                last_t = tool_indices[-1]
                content = str(trimmed[last_t].get("content") or "")
                if len(content) > 2000:
                    trimmed[last_t]["content"] = content[:2000] + "\n... [compacted for token budget]"

        return trimmed

    def run_stream(
        self,
        history: list[dict[str, Any]],
        user_message: str,
    ) -> Generator[dict[str, Any], None, None]:
        """Run the agent loop, yielding structured events suitable for SSE streaming."""
        messages = self._prepare_messages(history)
        messages.append({"role": "user", "content": user_message})

        tools = get_tool_schemas(self.enabled_tools)
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_completion_time = 0.0
        overall_start = time.perf_counter()

        for iteration in range(1, self.max_iterations + 1):
            yield {"type": "iteration_start", "iteration": iteration, "model": self.model}

            is_final_iteration = iteration == self.max_iterations
            request_messages = self._compact_messages_for_budget(messages)

            request_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": request_messages,
                "temperature": self.temperature,
                "stream": True,
            }
            # On the last iteration, omit tools so the model synthesizes a final answer
            if tools and not is_final_iteration:
                request_kwargs["tools"] = tools
                request_kwargs["tool_choice"] = "auto"

            iter_start = time.perf_counter()
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls_acc: dict[int, dict[str, Any]] = {}
            usage_info: dict[str, Any] | None = None
            retried_tool_use_failed = False
            retried_too_large = False

            while True:
                content_parts.clear()
                reasoning_parts.clear()
                tool_calls_acc.clear()
                usage_info = None

                try:
                    stream = self.client.chat.completions.create(**request_kwargs)
                    for chunk in stream:
                        x_groq = getattr(chunk, "x_groq", None)
                        if x_groq is not None and getattr(x_groq, "usage", None) is not None:
                            u = x_groq.usage
                            usage_info = {
                                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                                "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                                "completion_time": getattr(u, "completion_time", 0.0) or 0.0,
                            }
                        elif getattr(chunk, "usage", None) is not None:
                            u = chunk.usage
                            usage_info = {
                                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                                "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                                "completion_time": getattr(u, "completion_time", 0.0) or 0.0,
                            }

                        choices = getattr(chunk, "choices", None)
                        if not choices:
                            continue

                        delta = getattr(choices[0], "delta", None)
                        if delta is None:
                            continue

                        reasoning_piece = getattr(delta, "reasoning", None)
                        if reasoning_piece:
                            reasoning_parts.append(reasoning_piece)
                            yield {"type": "reasoning_delta", "content": reasoning_piece}

                        text_piece = getattr(delta, "content", None)
                        if text_piece:
                            content_parts.append(text_piece)
                            yield {"type": "assistant_delta", "content": text_piece}

                        delta_tcs = getattr(delta, "tool_calls", None)
                        if delta_tcs:
                            for tc in delta_tcs:
                                raw_idx = getattr(tc, "index", None)
                                tc_id = getattr(tc, "id", None) or ""
                                if raw_idx is None:
                                    idx = max(tool_calls_acc.keys(), default=-1) + 1 if tc_id else max(tool_calls_acc.keys(), default=0)
                                else:
                                    idx = int(raw_idx)
                                    # Guard against providers emitting distinct tool calls with the same index
                                    existing = tool_calls_acc.get(idx)
                                    if existing and tc_id and existing["id"] and existing["id"] != tc_id:
                                        idx = max(tool_calls_acc.keys()) + 1

                                entry = tool_calls_acc.setdefault(
                                    idx,
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc_id:
                                    entry["id"] = tc_id
                                fn = getattr(tc, "function", None)
                                if fn is not None:
                                    if getattr(fn, "name", None):
                                        entry["function"]["name"] += fn.name
                                    if getattr(fn, "arguments", None):
                                        entry["function"]["arguments"] += fn.arguments
                    break

                except AuthenticationError:
                    yield {
                        "type": "error",
                        "message": "Groq API 키가 유효하지 않습니다. API 키를 확인한 뒤 다시 시도해 주세요.",
                    }
                    return
                except (RateLimitError, BadRequestError, APIConnectionError, APIError) as exc:
                    err_lower = str(exc).lower()
                    is_too_large = "413" in err_lower or "request too large" in err_lower
                    if is_too_large and not retried_too_large:
                        retried_too_large = True
                        request_kwargs["messages"] = self._compact_messages_for_budget(messages, max_chars=5500)
                        request_kwargs.pop("tools", None)
                        request_kwargs.pop("tool_choice", None)
                        continue
                    if isinstance(exc, RateLimitError):
                        yield {
                            "type": "error",
                            "message": f"Groq API 요청 한도(Rate Limit)에 도달했습니다. 잠시 후 다시 시도해 주세요. ({exc})",
                        }
                        return
                    is_tool_validation_err = (
                        "tool_use_failed" in err_lower or "tool call validation failed" in err_lower
                    )
                    if is_tool_validation_err and not retried_tool_use_failed and "tools" in request_kwargs:
                        retried_tool_use_failed = True
                        request_kwargs.pop("tools", None)
                        request_kwargs.pop("tool_choice", None)
                        continue
                    prefix = "Groq API 요청 오류" if isinstance(exc, BadRequestError) else "Groq API 통신 오류"
                    yield {
                        "type": "error",
                        "message": f"{prefix}: {exc}",
                    }
                    return
                except Exception as exc:
                    yield {
                        "type": "error",
                        "message": f"예기치 않은 오류가 발생했습니다: {exc}",
                    }
                    return

            iter_elapsed = time.perf_counter() - iter_start
            if usage_info:
                total_prompt_tokens += usage_info["prompt_tokens"]
                total_completion_tokens += usage_info["completion_tokens"]
                total_completion_time += usage_info["completion_time"] or iter_elapsed
            else:
                total_completion_time += iter_elapsed

            full_content = "".join(content_parts)
            ordered_tool_calls = [
                tool_calls_acc[k]
                for k in sorted(tool_calls_acc.keys())
                if tool_calls_acc[k]["function"]["name"]
            ]

            if ordered_tool_calls:
                for i, tc in enumerate(ordered_tool_calls):
                    if not tc["id"]:
                        tc["id"] = f"call_{iteration}_{i}"

                messages.append(
                    {
                        "role": "assistant",
                        "content": full_content if full_content else None,
                        "tool_calls": ordered_tool_calls,
                    }
                )

                for tc in ordered_tool_calls:
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    try:
                        parsed_args: Any = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = raw_args

                    yield {
                        "type": "tool_call",
                        "id": tc["id"],
                        "name": fn_name,
                        "arguments": parsed_args,
                    }

                    result = execute_tool(fn_name, raw_args)

                    yield {
                        "type": "tool_result",
                        "id": tc["id"],
                        "name": fn_name,
                        "ok": result.ok,
                        "output": result.output,
                        "duration_ms": result.duration_ms,
                        "artifacts": result.artifacts,
                    }

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn_name,
                            "content": result.output,
                        }
                    )
                continue

            # Guard against rare empty content from reasoning models
            if not full_content.strip():
                if reasoning_parts:
                    full_content = "모델이 내부 추론만 반환하고 최종 답변을 비워 두었습니다. 위의 '추론 과정 보기'를 확인하거나 다시 질문해 주세요."
                else:
                    full_content = "모델로부터 빈 응답이 반환되었습니다. 다른 모델로 전환하거나 다시 시도해 주세요."
                yield {"type": "assistant_delta", "content": full_content}

            messages.append({"role": "assistant", "content": full_content})
            total_elapsed = time.perf_counter() - overall_start
            tps = (
                round(total_completion_tokens / total_completion_time, 1)
                if total_completion_tokens > 0 and total_completion_time > 0
                else 0.0
            )
            yield {
                "type": "metrics",
                "model": self.model,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "elapsed_sec": round(total_elapsed, 2),
                "tokens_per_sec": tps,
                "iterations": iteration,
            }
            yield {"type": "done", "messages": messages}
            return

        fallback = "최대 도구 실행 횟수에 도달하여 작업을 마무리했습니다. 질문을 조금 더 구체화해 주시면 이어서 도와드리겠습니다."
        messages.append({"role": "assistant", "content": fallback})
        yield {"type": "assistant_delta", "content": fallback}
        yield {"type": "done", "messages": messages}

    def run(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Synchronous convenience wrapper returning (final_text, updated_messages)."""
        chunks: list[str] = []
        updated_messages: list[dict[str, Any]] = list(history or [])
        for event in self.run_stream(updated_messages, user_message):
            if event["type"] == "assistant_delta":
                chunks.append(event["content"])
            elif event["type"] == "done":
                updated_messages = event["messages"]
            elif event["type"] == "error":
                raise RuntimeError(event["message"])
        return "".join(chunks), updated_messages
