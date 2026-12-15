# Groq AI Agent

Python + 공식 Groq SDK 기반의 경량 멀티스텝 AI 에이전트와 실시간 도구 실행 과정을 확인할 수 있는 웹 채팅 UI입니다.

## 주요 기능

- **경량 에이전트 루프 (`agent/core.py`)**: 공식 `groq` Python SDK 스트리밍 + 멀티턴 Tool Calling(최대 8회 반복), 추론 과정(`reasoning`) 및 초당 토큰 속도(tok/s) 표시 지원
- **내장 도구 (`agent/tools.py`)**:
  - `web_search`: 별도 검색 API 키 없이 실시간 웹 검색(DuckDuckGo)
  - `fetch_webpage`: 공개 웹페이지 본문 텍스트 추출(SSRF 방어 포함)
  - `run_python`: 격리된 임시 디렉토리에서 Python 코드 실행, 계산, 데이터 분석 및 PNG/matplotlib 차트 자동 캡처
  - `get_current_time`: IANA 타임존 기준 현재 시각 조회
- **웹 채팅 UI (`server.py`, `static/`)**: FastAPI SSE 스트리밍, 모델 전환, 도구별 ON/OFF 토글, 도구 실행 카드 및 인라인 차트 렌더링, 다크/라이트 테마
- **터미널 CLI (`cli.py`)**: 동일한 `GroqAgent`를 콘솔에서도 바로 실행 가능

## 빠른 시작

```bash
cd groq-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# .env 파일에 GROQ_API_KEY 입력
```

### 웹 UI 실행

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

브라우저에서 `http://localhost:8000`에 접속합니다.

### CLI 실행

```bash
python3 cli.py --model openai/gpt-oss-120b
```

## 테스트 실행

```bash
python3 -m unittest discover -s tests -v
```
