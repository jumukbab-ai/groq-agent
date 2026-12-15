#!/usr/bin/env python3
"""Interactive CLI entrypoint for the Groq AI Agent."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from agent.core import DEFAULT_MODELS, GroqAgent
from server import _load_dotenv_file


def main() -> int:
    _load_dotenv_file(Path(__file__).resolve().parent / ".env")

    parser = argparse.ArgumentParser(description="Groq AI Agent CLI")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODELS[0]["id"],
        help=f"Groq model ID (default: {DEFAULT_MODELS[0]['id']})",
    )
    parser.add_argument("--temperature", type=float, default=0.4, help="Sampling temperature")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("오류: GROQ_API_KEY 환경 변수가 설정되어 있지 않습니다.", file=sys.stderr)
        print("  export GROQ_API_KEY='gsk_...' 후 다시 실행해 주세요.", file=sys.stderr)
        return 1

    agent = GroqAgent(api_key=api_key, model=args.model, temperature=args.temperature)
    history: list[dict] = []

    print(f"Groq AI Agent CLI ({args.model})")
    print("종료: exit / quit | 대화 초기화: /reset\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("종료합니다.")
            return 0
        if user_input == "/reset":
            history = []
            print("대화 기록을 초기화했습니다.\n")
            continue

        print()
        assistant_started = False
        for event in agent.run_stream(history, user_input):
            etype = event["type"]
            if etype == "tool_call":
                print(f"[도구 호출] {event['name']}({event['arguments']})")
            elif etype == "tool_result":
                status = "성공" if event["ok"] else "실패"
                print(f"[도구 결과] {event['name']} · {status} ({event['duration_ms']}ms)")
            elif etype == "assistant_delta":
                if not assistant_started:
                    print("Agent > ", end="", flush=True)
                    assistant_started = True
                print(event["content"], end="", flush=True)
            elif etype == "metrics":
                if assistant_started:
                    print()
                tps = event.get("tokens_per_sec") or 0
                print(f"  ({event['model']} · {tps} tok/s · {event['elapsed_sec']}s)\n")
            elif etype == "done":
                history = event["messages"]
            elif etype == "error":
                print(f"\n[오류] {event['message']}\n", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
