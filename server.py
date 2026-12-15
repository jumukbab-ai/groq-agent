"""FastAPI web server for the Groq AI Agent with SSE streaming."""

from __future__ import annotations

import json
import os
import textwrap
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.core import DEFAULT_MODELS, HAS_GROQ_SDK, GroqAgent, mask_api_key, verify_groq_api_key
from agent.tools import TOOL_METADATA, execute_tool

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _load_dotenv_file(env_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_file(BASE_DIR / ".env")

app = FastAPI(title="Groq AI Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory conversation store keyed by session_id
SESSIONS: dict[str, list[dict[str, Any]]] = {}


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=12000)
    model: str = Field(default="openai/gpt-oss-120b")
    api_key: str | None = Field(default=None)
    enabled_tools: list[str] | None = Field(default=None)
    temperature: float = Field(default=0.4, ge=0.0, le=1.5)
    demo_mode: bool = Field(default=False)


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _run_demo_stream(
    history: list[dict[str, Any]],
    user_message: str,
    model: str,
    enabled_tools: list[str] | None,
):
    """Local demo simulator that executes real local tools without requiring a Groq API key."""
    start = time.perf_counter()
    allowed = set(enabled_tools) if enabled_tools is not None else {t["name"] for t in TOOL_METADATA}
    yield {"type": "iteration_start", "iteration": 1, "model": f"{model} (demo)"}

    lower_msg = user_message.lower()
    tool_outputs: list[tuple[str, str]] = []

    if "get_current_time" in allowed and any(k in lower_msg for k in ("시간", "날짜", "오늘", "time", "date")):
        call_id = "demo_time_1"
        args = {"timezone": "Asia/Seoul"}
        yield {"type": "tool_call", "id": call_id, "name": "get_current_time", "arguments": args}
        res = execute_tool("get_current_time", args)
        yield {
            "type": "tool_result",
            "id": call_id,
            "name": "get_current_time",
            "ok": res.ok,
            "output": res.output,
            "duration_ms": res.duration_ms,
            "artifacts": res.artifacts,
        }
        tool_outputs.append(("get_current_time", res.output))

    if "run_python" in allowed and any(
        k in lower_msg for k in ("계산", "복리", "차트", "그래프", "파이", "시뮬레이션", "분석", "python", "chart", "pi", "투자")
    ):
        call_id = "demo_py_1"
        if any(k in lower_msg for k in ("복리", "투자", "자산")):
            code = textwrap.dedent(
                """\
                from PIL import Image, ImageDraw

                monthly = 500_000
                annual_rate = 0.07
                r = annual_rate / 12
                years = list(range(1, 11))
                principals = [monthly * 12 * y for y in years]
                balances = [int(monthly * (((1 + r) ** (12 * y) - 1) / r)) for y in years]

                for y, p, b in zip(years, principals, balances):
                    print(f"Year {y:2d}: Principal={p:>12,} KRW | Balance={b:>12,} KRW | Gain={b-p:>11,} KRW")

                # Render clean PNG chart with Pillow (works even without matplotlib)
                W, H = 760, 420
                img = Image.new("RGB", (W, H), "#FFFFFF")
                draw = ImageDraw.Draw(img)
                pad_l, pad_r, pad_t, pad_b = 85, 36, 52, 56
                plot_w = W - pad_l - pad_r
                plot_h = H - pad_t - pad_b
                max_val = max(balances) * 1.12

                draw.text((pad_l, 16), "10-Year Compound Growth (500k KRW/mo @ 7%/yr)", fill="#17181A")
                for i in range(5):
                    y_pos = pad_t + int(plot_h * i / 4)
                    val_m = max_val * (1 - i / 4) / 1_000_000
                    draw.line([(pad_l, y_pos), (W - pad_r, y_pos)], fill="#ECEAE4", width=1)
                    draw.text((14, y_pos - 6), f"{val_m:5.1f}M", fill="#6B6E75")

                bar_group_w = plot_w / len(years)
                for idx, (y, p, b) in enumerate(zip(years, principals, balances)):
                    x0 = pad_l + int(idx * bar_group_w + bar_group_w * 0.16)
                    x1 = pad_l + int((idx + 1) * bar_group_w - bar_group_w * 0.16)
                    h_b = int((b / max_val) * plot_h)
                    h_p = int((p / max_val) * plot_h)
                    draw.rectangle([x0, pad_t + plot_h - h_b, x1, pad_t + plot_h], fill="#DF4424")
                    draw.rectangle([x0, pad_t + plot_h - h_p, x1, pad_t + plot_h], fill="#2E3238")
                    draw.text((x0 + 8, pad_t + plot_h + 12), f"Y{y}", fill="#4B4E54")

                draw.rectangle([W - 220, 14, W - 208, 26], fill="#2E3238")
                draw.text((W - 202, 14), "Principal", fill="#4B4E54")
                draw.rectangle([W - 125, 14, W - 113, 26], fill="#DF4424")
                draw.text((W - 107, 14), "Total", fill="#4B4E54")
                img.save("compound_growth.png")
                """
            )
        else:
            code = textwrap.dedent(
                """\
                import math
                import random

                random.seed(42)
                n = 100_000
                inside = sum(1 for _ in range(n) if random.random() ** 2 + random.random() ** 2 <= 1.0)
                pi_est = 4 * inside / n
                error = abs(pi_est - math.pi)
                print(f"Samples: {n:,}")
                print(f"Estimated pi: {pi_est:.6f}")
                print(f"Actual pi:    {math.pi:.6f}")
                print(f"Abs error:    {error:.6f}")
                """
            )
        args = {"code": code}
        yield {"type": "tool_call", "id": call_id, "name": "run_python", "arguments": args}
        res = execute_tool("run_python", args)
        yield {
            "type": "tool_result",
            "id": call_id,
            "name": "run_python",
            "ok": res.ok,
            "output": res.output,
            "duration_ms": res.duration_ms,
            "artifacts": res.artifacts,
        }
        tool_outputs.append(("run_python", res.output))

    if not tool_outputs and "get_current_time" in allowed:
        call_id = "demo_time_default"
        args = {"timezone": "Asia/Seoul"}
        yield {"type": "tool_call", "id": call_id, "name": "get_current_time", "arguments": args}
        res = execute_tool("get_current_time", args)
        yield {
            "type": "tool_result",
            "id": call_id,
            "name": "get_current_time",
            "ok": res.ok,
            "output": res.output,
            "duration_ms": res.duration_ms,
            "artifacts": res.artifacts,
        }
        tool_outputs.append(("get_current_time", res.output))

    summary_lines = [
        "### 데모 모드 실행 결과",
        "",
        f"입력하신 요청 **\"{user_message}\"**에 대해 로컬 에이전트 도구를 실제로 실행했습니다.",
        "",
    ]
    if any(name == "run_python" for name, _ in tool_outputs):
        summary_lines.extend(
            [
                "- `run_python` 도구가 격리된 임시 환경에서 코드를 실행하고 결과(및 생성된 PNG 차트)를 반환했습니다.",
                "- 위의 **도구 실행 카드**를 클릭하면 실행된 Python 코드와 출력 로그, 차트를 바로 확인할 수 있습니다.",
            ]
        )
    else:
        summary_lines.extend(
            [
                "- `get_current_time` 도구를 실행해 현재 서울 기준 시각을 조회했습니다.",
                "- 복리 계산이나 파이(π) 시뮬레이션 예시를 눌러 Python 실행 + 차트 렌더링도 바로 체험해 보세요.",
            ]
        )
    summary_lines.extend(
        [
            "",
            "> **실제 Groq LLM 연결 방법**: 좌측 사이드바의 **Groq API 설정**에 발급받은 `GROQ_API_KEY`를 입력하거나 프로젝트 루트 `.env` 파일에 설정한 뒤 데모 모드를 끄면 초고속 Groq 모델과 실시간 대화가 시작됩니다.",
        ]
    )
    reply_text = "\n".join(summary_lines)

    # Stream smoothly in small chunks
    step = 18
    for i in range(0, len(reply_text), step):
        yield {"type": "assistant_delta", "content": reply_text[i : i + step]}
        time.sleep(0.015)

    elapsed = round(time.perf_counter() - start, 2)
    yield {
        "type": "metrics",
        "model": f"{model} (demo)",
        "prompt_tokens": 0,
        "completion_tokens": len(reply_text) // 3,
        "total_tokens": len(reply_text) // 3,
        "elapsed_sec": elapsed,
        "tokens_per_sec": 0.0,
        "iterations": 1,
    }
    updated = [*history, {"role": "user", "content": user_message}, {"role": "assistant", "content": reply_text}]
    yield {"type": "done", "messages": updated}


class VerifyKeyRequest(BaseModel):
    api_key: str | None = Field(default=None)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "has_groq_sdk": HAS_GROQ_SDK}


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    server_key = os.environ.get("GROQ_API_KEY", "").strip()
    return {
        "has_server_api_key": bool(server_key),
        "server_key_preview": mask_api_key(server_key) if server_key else None,
        "has_groq_sdk": HAS_GROQ_SDK,
        "default_model": DEFAULT_MODELS[0]["id"],
        "models": DEFAULT_MODELS,
        "tools": TOOL_METADATA,
    }


@app.post("/api/verify-key")
async def verify_key(req: VerifyKeyRequest) -> dict[str, Any]:
    key = (req.api_key or "").strip() or os.environ.get("GROQ_API_KEY", "").strip()
    return verify_groq_api_key(key)


@app.post("/api/sessions/{session_id}/reset")
async def reset_session(session_id: str) -> dict[str, str]:
    SESSIONS.pop(session_id, None)
    return {"status": "reset", "session_id": session_id}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    history = SESSIONS.get(req.session_id, [])
    effective_api_key = (req.api_key or "").strip() or os.environ.get("GROQ_API_KEY", "").strip()

    def event_generator():
        try:
            if req.demo_mode:
                for event in _run_demo_stream(history, req.message, req.model, req.enabled_tools):
                    if event["type"] == "done":
                        SESSIONS[req.session_id] = event["messages"]
                        yield _sse({"type": "done"})
                    else:
                        yield _sse(event)
                return

            if not effective_api_key:
                yield _sse(
                    {
                        "type": "error",
                        "message": (
                            "GROQ_API_KEY가 설정되어 있지 않습니다. 좌측 사이드바에서 Groq API 키를 입력하거나 "
                            "`.env` 파일에 추가해 주세요. 키 없이 UI와 로컬 도구를 먼저 체험하려면 '데모 모드'를 켤 수 있습니다."
                        ),
                    }
                )
                return

            agent = GroqAgent(
                api_key=effective_api_key,
                model=req.model,
                enabled_tools=req.enabled_tools,
                temperature=req.temperature,
            )
            for event in agent.run_stream(history, req.message):
                if event["type"] == "done":
                    SESSIONS[req.session_id] = event["messages"]
                    yield _sse({"type": "done"})
                else:
                    yield _sse(event)
        except Exception as exc:
            yield _sse({"type": "error", "message": f"서버 처리 오류: {exc}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
