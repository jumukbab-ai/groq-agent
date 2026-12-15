"""Built-in tools for the Groq AI Agent.

Provides:
- web_search: Real-time web search (uses `ddgs` if installed, with DuckDuckGo HTML fallback)
- fetch_webpage: Fetch and extract readable text from a public HTTP/HTTPS URL
- run_python: Execute Python 3 code in an isolated temp subprocess (with PNG chart capture)
- get_current_time: Return current date/time in a requested IANA timezone
"""

from __future__ import annotations

import base64
import html as html_lib
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None  # type: ignore[assignment]

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover
    DDGS = None  # type: ignore[assignment]


MAX_OUTPUT_CHARS = 8000
MAX_CHARTS = 3


@dataclass
class ToolExecutionResult:
    """Structured output returned by local tool execution."""

    tool_name: str
    ok: bool
    output: str
    duration_ms: int
    artifacts: list[dict[str, str]] = field(default_factory=list)


TOOL_METADATA: list[dict[str, str]] = [
    {
        "name": "web_search",
        "label": "웹 검색",
        "description": "실시간 웹 정보를 검색합니다.",
        "category": "search",
    },
    {
        "name": "fetch_webpage",
        "label": "웹페이지 읽기",
        "description": "특정 URL의 본문 텍스트를 추출합니다.",
        "category": "search",
    },
    {
        "name": "run_python",
        "label": "Python 코드 실행",
        "description": "계산, 데이터 분석, 차트/이미지 생성을 실행합니다.",
        "category": "code",
    },
    {
        "name": "get_weather",
        "label": "실시간 날씨",
        "description": "전 세계 및 한국 도시의 현재 날씨와 7일 예보를 조회합니다.",
        "category": "utility",
    },
    {
        "name": "get_current_time",
        "label": "현재 시각",
        "description": "지정한 시간대의 현재 날짜와 시각을 확인합니다.",
        "category": "utility",
    },
]


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get real-time current weather and up to 7-day daily forecast (temperature min/max, "
                "feels-like, humidity, precipitation probability/amount, wind speed, weather condition) "
                "for any city or region worldwide including Korean cities (e.g., '안산', '서울', '부산', 'Tokyo'). "
                "ALWAYS use this tool first for any weather or forecast question instead of web_search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or region name in Korean or English, e.g. '안산', '경기도 안산시', '서울', 'Tokyo'.",
                    },
                    "days": {
                        "type": "integer",
                        "description": "Number of forecast days to include (default 3, up to 7).",
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for real-time news, recent events, documentation, or general facts. "
                "Do NOT use this for weather, temperature, or rain forecasts — ALWAYS use get_weather instead. "
                "Make at most 1-2 focused searches rather than repeating similar queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search query keywords.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 4).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "Fetch a public HTTP/HTTPS webpage and extract its main readable text content. "
                "Use only when a snippet is insufficient; avoid JavaScript-heavy portals like Naver Search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full HTTP or HTTPS URL to fetch.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters of text to return (default 2500).",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute Python 3 code for math calculations, data analysis, simulations, "
                "or plotting charts (matplotlib or Pillow). Print final results to stdout. "
                "Any matplotlib figures shown via plt.show() or .png files saved in the "
                "current directory are automatically captured and displayed to the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Valid Python 3 code to execute.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Execution timeout in seconds (default 15, max 30).",
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Get the current date, day of week, and time for a given IANA timezone "
                "(defaults to Asia/Seoul)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. 'Asia/Seoul', 'UTC', 'America/New_York'.",
                    }
                },
                "required": [],
            },
        },
    },
]


def get_tool_schemas(enabled_tools: list[str] | None = None) -> list[dict[str, Any]]:
    """Return OpenAI/Groq-compatible tool schemas filtered by enabled tool names."""
    if enabled_tools is None:
        return TOOL_DEFINITIONS
    allowed = set(enabled_tools)
    return [t for t in TOOL_DEFINITIONS if t["function"]["name"] in allowed]


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


class _ReadableTextParser(HTMLParser):
    """Stdlib HTML-to-readable-text extractor fallback when BeautifulSoup is absent."""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in self.SKIP_TAGS:
            self._skip_depth += 1
        elif tag_l == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_l == "title":
            self._in_title = False
        elif tag_l in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def _extract_html_text(raw_html: str) -> tuple[str, str]:
    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw_html, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else ""
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside"]):
            tag.decompose()
        lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
        return title, "\n".join(line for line in lines if line)

    parser = _ReadableTextParser()
    parser.feed(raw_html)
    title = "".join(parser.title_parts).strip()
    lines = [line.strip() for line in "".join(parser.text_parts).splitlines()]
    return title, "\n".join(line for line in lines if line)


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    """Validate URL scheme and block private/loopback addresses to prevent SSRF."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Invalid URL format."

    if parsed.scheme not in ("http", "https"):
        return False, "Only http and https URLs are supported."
    if not parsed.hostname:
        return False, "URL must include a hostname."

    hostname = parsed.hostname.lower()
    if hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return False, "Access to local/loopback addresses is blocked."

    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False, f"Access to non-public IP address ({ip}) is blocked."
    except socket.gaierror:
        return False, f"Could not resolve hostname: {hostname}"
    except Exception as exc:
        return False, f"URL validation failed: {exc}"

    return True, ""


def _ddg_html_search(query: str, max_results: int) -> list[dict[str, str]]:
    """Fallback web search scraping DuckDuckGo lite HTML using stdlib urllib."""
    encoded = urllib.parse.urlencode({"q": query}).encode("utf-8")
    req = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=encoded,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; GroqAgentBot/1.0)",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        body = resp.read().decode("utf-8", errors="replace")

    results: list[dict[str, str]] = []
    link_matches = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        body,
        flags=re.DOTALL,
    )
    snippet_matches = re.findall(
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
        body,
        flags=re.DOTALL,
    )

    for idx, (href, raw_title) in enumerate(link_matches[:max_results]):
        title = html_lib.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        raw_snip = ""
        if idx < len(snippet_matches):
            raw_snip = snippet_matches[idx][0] or snippet_matches[idx][1]
        snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", raw_snip)).strip()
        results.append({"title": title, "url": html_lib.unescape(href), "snippet": snippet})
    return results


def tool_web_search(query: str, max_results: int = 4) -> tuple[bool, str, list[dict[str, str]]]:
    """Perform web search with multi-backend fallback to avoid cloud IP rate limits."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return False, json.dumps({"error": "Search query cannot be empty."}, ensure_ascii=False), []

    limit = max(1, min(int(max_results or 4), 6))
    has_korean = bool(re.search(r"[가-힣]", cleaned_query))
    region = "kr-kr" if has_korean else "wt-wt"
    last_error: Exception | None = None
    results: list[dict[str, str]] = []
    used_backend = "auto"

    if DDGS is not None:
        # Try multiple backends so datacenter IPs (e.g., Render) recover from single-engine rate limits
        for backend in ("auto", "bing,brave,yahoo", "google,duckduckgo", "wikipedia"):
            try:
                with DDGS() as ddgs:
                    try:
                        raw_results = list(
                            ddgs.text(cleaned_query, region=region, max_results=limit, backend=backend)
                        )
                    except TypeError:
                        raw_results = list(ddgs.text(cleaned_query, max_results=limit))
                if raw_results:
                    results = [
                        {
                            "title": (item.get("title") or "")[:120],
                            "url": item.get("href") or item.get("url", ""),
                            "snippet": (item.get("body") or item.get("snippet") or "")[:220],
                        }
                        for item in raw_results
                    ]
                    used_backend = backend
                    break
            except Exception as exc:
                last_error = exc
                continue

    if not results:
        try:
            raw_html = _ddg_html_search(cleaned_query, limit)
            results = [
                {
                    "title": r["title"][:120],
                    "url": r["url"],
                    "snippet": r["snippet"][:220],
                }
                for r in raw_html
            ]
            used_backend = "ddg_html"
        except Exception as exc:
            last_error = last_error or exc

    if not results and last_error is not None:
        return (
            False,
            json.dumps(
                {
                    "error": f"Web search failed: {last_error}",
                    "hint": "Search engine rate-limited or network restricted.",
                },
                ensure_ascii=False,
            ),
            [],
        )

    payload = {
        "query": cleaned_query,
        "backend": used_backend,
        "count": len(results),
        "results": results,
    }
    return True, _truncate(json.dumps(payload, ensure_ascii=False, indent=2), 2400), []


def tool_fetch_webpage(url: str, max_chars: int = 2500) -> tuple[bool, str, list[dict[str, str]]]:
    """Fetch a public webpage and extract cleaned readable text."""
    safe, reason = _is_safe_public_url(url)
    if not safe:
        return False, json.dumps({"error": reason, "url": url}, ensure_ascii=False), []

    char_limit = max(500, min(int(max_chars or 2500), 4000))
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; GroqAgentBot/1.0; +https://groq.com)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
    }
    try:
        if httpx is not None:
            with httpx.Client(timeout=12.0, follow_redirects=True, headers=headers) as client:
                resp = client.get(url)
                resp.raise_for_status()
                final_url = str(resp.url)
                content_type = resp.headers.get("content-type", "")
                raw_text = resp.text
        else:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                final_url = resp.geturl()
                content_type = resp.headers.get("Content-Type", "")
                raw_text = resp.read().decode("utf-8", errors="replace")

        if "text/html" in content_type or "xhtml" in content_type or "<html" in raw_text[:500].lower():
            title, text = _extract_html_text(raw_text)
        else:
            title, text = "", raw_text

        payload = {
            "url": final_url,
            "title": title,
            "content": _truncate(text, char_limit),
        }
        return True, json.dumps(payload, ensure_ascii=False, indent=2), []
    except Exception as exc:
        return False, json.dumps({"error": f"Failed to fetch webpage: {exc}", "url": url}, ensure_ascii=False), []


_PYTHON_RUNNER_PRELUDE = textwrap.dedent(
    """\
    import atexit
    import os
    import pathlib

    _CHART_DIR = pathlib.Path(os.environ.get("_AGENT_CHART_DIR", "."))
    _chart_idx = 0

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt

        _plt.rcParams["axes.unicode_minus"] = False

        def _capture_show(*args, **kwargs):
            global _chart_idx
            for num in _plt.get_fignums():
                fig = _plt.figure(num)
                _chart_idx += 1
                out_path = _CHART_DIR / f"chart_{_chart_idx}.png"
                fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
            _plt.close("all")

        _plt.show = _capture_show
    except Exception:
        _plt = None

    def _flush_open_figures():
        global _chart_idx
        if _plt is not None:
            for num in _plt.get_fignums():
                fig = _plt.figure(num)
                _chart_idx += 1
                out_path = _CHART_DIR / f"chart_{_chart_idx}.png"
                fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
            _plt.close("all")

    atexit.register(_flush_open_figures)
    """
)


def tool_run_python(code: str, timeout: int = 15) -> tuple[bool, str, list[dict[str, str]]]:
    """Run Python code in a fresh isolated temp directory subprocess."""
    if not (code or "").strip():
        return False, json.dumps({"error": "Python code cannot be empty."}, ensure_ascii=False), []

    exec_timeout = max(1, min(int(timeout or 15), 30))
    artifacts: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="groq_agent_py_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        chart_dir = tmp_path / "_charts"
        chart_dir.mkdir(exist_ok=True)

        script_path = tmp_path / "run_script.py"
        script_path.write_text(f"{_PYTHON_RUNNER_PRELUDE}\n\n{code}\n", encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(tmp_path),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(tmp_path / ".mplconfig"),
            "PYTHONIOENCODING": "utf-8",
            "_AGENT_CHART_DIR": str(chart_dir),
        }

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=exec_timeout,
            )
        except subprocess.TimeoutExpired:
            return (
                False,
                json.dumps(
                    {"error": f"Execution timed out after {exec_timeout} seconds."},
                    ensure_ascii=False,
                ),
                [],
            )
        except Exception as exc:
            return False, json.dumps({"error": f"Failed to run Python: {exc}"}, ensure_ascii=False), []

        png_files = sorted(chart_dir.glob("*.png")) + sorted(tmp_path.glob("*.png"))
        seen_names: set[str] = set()
        for png in png_files:
            if len(artifacts) >= MAX_CHARTS:
                break
            if png.name in seen_names:
                continue
            seen_names.add(png.name)
            try:
                raw = png.read_bytes()
                if len(raw) <= 4 * 1024 * 1024:
                    artifacts.append(
                        {
                            "type": "image/png",
                            "name": png.name,
                            "data_url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
                        }
                    )
            except Exception:
                continue

        payload: dict[str, Any] = {
            "returncode": proc.returncode,
            "stdout": _truncate(proc.stdout.strip(), 5000),
            "stderr": _truncate(proc.stderr.strip(), 3000),
        }
        if artifacts:
            payload["generated_charts"] = [a["name"] for a in artifacts]

        ok = proc.returncode == 0
        return ok, json.dumps(payload, ensure_ascii=False, indent=2), artifacts


_WMO_WEATHER_KO: dict[int, str] = {
    0: "맑음",
    1: "대체로 맑음",
    2: "구름 조금",
    3: "흐림",
    45: "안개",
    48: "짙은 서리 안개",
    51: "약한 이슬비",
    53: "이슬비",
    55: "강한 이슬비",
    56: "약한 어는 이슬비",
    57: "강한 어는 이슬비",
    61: "약한 비",
    63: "비",
    65: "강한 비",
    66: "약한 어는 비",
    67: "강한 어는 비",
    71: "약한 눈",
    73: "눈",
    75: "강한 눈",
    77: "싸락눈",
    80: "약한 소나기",
    81: "소나기",
    82: "강한 소나기",
    85: "약한 눈보라",
    86: "강한 눈보라",
    95: "뇌우",
    96: "우박을 동반한 뇌우",
    99: "강한 우박을 동반한 뇌우",
}

_KOREA_CITY_COORDS: dict[str, tuple[str, float, float]] = {
    "서울": ("서울특별시", 37.5665, 126.9780),
    "안산": ("경기도 안산시", 37.3219, 126.8309),
    "수원": ("경기도 수원시", 37.2636, 127.0286),
    "인천": ("인천광역시", 37.4563, 126.7052),
    "성남": ("경기도 성남시", 37.4201, 127.1262),
    "용인": ("경기도 용인시", 37.2411, 127.1776),
    "고양": ("경기도 고양시", 37.6584, 126.8320),
    "부천": ("경기도 부천시", 37.5034, 126.7660),
    "안양": ("경기도 안양시", 37.3943, 126.9568),
    "화성": ("경기도 화성시", 37.1995, 126.8312),
    "평택": ("경기도 평택시", 36.9921, 127.1129),
    "시흥": ("경기도 시흥시", 37.3800, 126.8030),
    "부산": ("부산광역시", 35.1796, 129.0756),
    "대구": ("대구광역시", 35.8714, 128.6014),
    "대전": ("대전광역시", 36.3504, 127.3845),
    "광주": ("광주광역시", 35.1595, 126.8526),
    "울산": ("울산광역시", 35.5384, 129.3114),
    "세종": ("세종특별자치시", 36.4800, 127.2890),
    "제주": ("제주특별자치도", 33.4996, 126.5312),
    "청주": ("충청북도 청주시", 36.6424, 127.4890),
    "전주": ("전북특별자치도 전주시", 35.8242, 127.1480),
    "천안": ("충청남도 천안시", 36.8151, 127.1139),
    "창원": ("경상남도 창원시", 35.2280, 128.6811),
    "포항": ("경상북도 포항시", 36.0190, 129.3435),
    "춘천": ("강원특별자치도 춘천시", 37.8813, 127.7298),
    "강릉": ("강원특별자치도 강릉시", 37.7519, 128.8761),
}


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    headers = {"User-Agent": "GroqAgentBot/1.0", "Accept": "application/json"}
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json()
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _resolve_location(location: str) -> tuple[str, float, float] | None:
    cleaned = (location or "").strip()
    if not cleaned:
        return None

    # Check major Korean city coordinates first for fast, accurate local resolution
    normalized = re.sub(r"(특별시|광역시|특별자치시|특별자치도|경기도|강원도|충청북도|충청남도|전라북도|전라남도|경상북도|경상남도|제주도)\s*", "", cleaned)
    normalized = re.sub(r"(시|군|구)$", "", normalized).strip()
    if normalized in _KOREA_CITY_COORDS:
        return _KOREA_CITY_COORDS[normalized]
    for key, val in _KOREA_CITY_COORDS.items():
        if key in cleaned:
            return val

    # Fall back to Open-Meteo Geocoding API for any city worldwide
    candidates = [cleaned]
    if normalized and normalized != cleaned:
        candidates.append(normalized)

    for candidate in candidates:
        for lang in ("ko", "en"):
            q = urllib.parse.urlencode({"name": candidate, "count": 5, "language": lang, "format": "json"})
            try:
                data = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}", timeout=8.0)
                items = data.get("results") or []
                if items:
                    best = items[0]
                    parts = [best.get("name", candidate), best.get("admin1", ""), best.get("country", "")]
                    label = ", ".join(p for p in parts if p)
                    return label, float(best["latitude"]), float(best["longitude"])
            except Exception:
                continue
    return None


def tool_get_weather(location: str, days: int = 3) -> tuple[bool, str, list[dict[str, str]]]:
    """Fetch current weather and daily forecast from Open-Meteo (free, no API key required)."""
    cleaned = (location or "").strip()
    if not cleaned:
        return False, json.dumps({"error": "Location cannot be empty."}, ensure_ascii=False), []

    resolved = _resolve_location(cleaned)
    if resolved is None:
        return (
            False,
            json.dumps({"error": f"위치 '{cleaned}'의 좌표를 찾지 못했습니다. 도시 이름을 영문이나 한국어 시/군 단위로 입력해 주세요."}, ensure_ascii=False),
            [],
        )

    loc_name, lat, lon = resolved
    forecast_days = max(1, min(int(days or 3), 7))
    params = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max",
            "timezone": "auto",
            "forecast_days": forecast_days,
        }
    )

    try:
        data = _http_get_json(f"https://api.open-meteo.com/v1/forecast?{params}", timeout=10.0)
    except Exception as exc:
        return False, json.dumps({"error": f"날씨 API 조회 실패: {exc}", "location": loc_name}, ensure_ascii=False), []

    current_raw = data.get("current") or {}
    daily_raw = data.get("daily") or {}
    weekdays_ko = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]

    daily_list: list[dict[str, Any]] = []
    dates = daily_raw.get("time") or []
    codes = daily_raw.get("weather_code") or []
    t_max = daily_raw.get("temperature_2m_max") or []
    t_min = daily_raw.get("temperature_2m_min") or []
    p_prob = daily_raw.get("precipitation_probability_max") or []
    p_sum = daily_raw.get("precipitation_sum") or []
    w_max = daily_raw.get("wind_speed_10m_max") or []

    for i, d_str in enumerate(dates):
        try:
            weekday = weekdays_ko[datetime.strptime(d_str, "%Y-%m-%d").weekday()]
        except Exception:
            weekday = ""
        code = codes[i] if i < len(codes) else None
        daily_list.append(
            {
                "date": d_str,
                "weekday": weekday,
                "condition": _WMO_WEATHER_KO.get(code, f"코드 {code}") if code is not None else "알 수 없음",
                "temp_min_c": t_min[i] if i < len(t_min) else None,
                "temp_max_c": t_max[i] if i < len(t_max) else None,
                "precipitation_probability_max_pct": p_prob[i] if i < len(p_prob) else None,
                "precipitation_sum_mm": p_sum[i] if i < len(p_sum) else None,
                "wind_speed_max_kmh": w_max[i] if i < len(w_max) else None,
            }
        )

    cur_code = current_raw.get("weather_code")
    payload = {
        "source": "Open-Meteo",
        "location": loc_name,
        "latitude": lat,
        "longitude": lon,
        "timezone": data.get("timezone", "Asia/Seoul"),
        "current": {
            "time": current_raw.get("time"),
            "condition": _WMO_WEATHER_KO.get(cur_code, f"코드 {cur_code}") if cur_code is not None else "알 수 없음",
            "temperature_c": current_raw.get("temperature_2m"),
            "apparent_temperature_c": current_raw.get("apparent_temperature"),
            "humidity_pct": current_raw.get("relative_humidity_2m"),
            "precipitation_mm": current_raw.get("precipitation"),
            "wind_speed_kmh": current_raw.get("wind_speed_10m"),
        },
        "daily_forecast": daily_list,
    }
    return True, json.dumps(payload, ensure_ascii=False, indent=2), []


def tool_get_current_time(timezone: str = "Asia/Seoul") -> tuple[bool, str, list[dict[str, str]]]:
    """Return current date and time in the requested IANA timezone."""
    tz_name = (timezone or "Asia/Seoul").strip()
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Seoul")
        tz_name = "Asia/Seoul"

    now = datetime.now(tz)
    weekdays_ko = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
    payload = {
        "timezone": tz_name,
        "iso": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": weekdays_ko[now.weekday()],
    }
    return True, json.dumps(payload, ensure_ascii=False, indent=2), []


_TOOL_DISPATCH = {
    "get_weather": tool_get_weather,
    "web_search": tool_web_search,
    "fetch_webpage": tool_fetch_webpage,
    "run_python": tool_run_python,
    "get_current_time": tool_get_current_time,
}


def execute_tool(name: str, arguments: dict[str, Any] | str) -> ToolExecutionResult:
    """Execute a registered tool safely and measure execution latency."""
    start = time.perf_counter()
    fn = _TOOL_DISPATCH.get(name)
    if fn is None:
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolExecutionResult(
            tool_name=name,
            ok=False,
            output=json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False),
            duration_ms=elapsed,
        )

    if isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=json.dumps({"error": f"Invalid JSON arguments: {exc}"}, ensure_ascii=False),
                duration_ms=elapsed,
            )
    else:
        parsed_args = arguments or {}

    try:
        ok, output, artifacts = fn(**parsed_args)
    except TypeError as exc:
        ok, output, artifacts = (
            False,
            json.dumps({"error": f"Invalid arguments for {name}: {exc}"}, ensure_ascii=False),
            [],
        )
    except Exception as exc:
        ok, output, artifacts = (
            False,
            json.dumps({"error": f"Tool execution error: {exc}"}, ensure_ascii=False),
            [],
        )

    elapsed = int((time.perf_counter() - start) * 1000)
    return ToolExecutionResult(
        tool_name=name,
        ok=ok,
        output=output,
        duration_ms=elapsed,
        artifacts=artifacts,
    )
