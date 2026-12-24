#!/usr/bin/env python3
"""
GSAI(https://gsai.snu.ac.kr) 게시판의 새 글을 Slack(및 선택적으로 Notion)으로 알리는 봇입니다.

흐름:
1. FEED_URLS의 WordPress RSS 피드를 읽습니다(학교 방화벽 때문에 브라우저 User-Agent 사용).
2. state.json의 피드별 기준 글(last_id) 이후 글만 새 글로 고릅니다. 기준 글이 사라지면
   발행 시각(last_published)으로, 최신 10개 밖으로 밀려나면 이전 페이지(?paged=N)로 복구합니다.
3. sent_articles(400일)로 피드 간·실행 간 중복을 걸러 Slack에 보내고, 보낸 즉시 기록합니다.
4. state.json은 실제로 바뀐 경우에만 씁니다(GitHub Actions가 커밋).

설정은 환경변수로 하며 전체 목록과 기본값은 env.example과 README.md에 있습니다.
필수는 SLACK_WEBHOOK_URL 하나입니다(DRY_RUN=true면 생략 가능).

종료 코드: 0 정상, 1 설정 오류, 2 피드 실패, 3 Slack 실패, 4 state.json 손상.

실행 예:
  python gsai_notifier.py
  DRY_RUN=true INITIAL_NOTIFY_COUNT=2 python gsai_notifier.py
"""

from __future__ import annotations

import html
import json
import logging
import os
import random
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

# 아래 서드파티 심볼들은 선택적(지연) import입니다. 라이브러리가 설치돼 있으면
# 실제 객체가, 없으면 None이 바인딩됩니다. 고전적인 try/except import 관용구를
# 쓰고, None 폴백에는 `# type: ignore[assignment]`를 붙입니다. 라이브러리가
# 설치된 환경(CI)에서는 import가 실제 타입을 해석하므로 폴백 대입이 [assignment]
# 오류를 내지만 이 ignore가 억눌러 줍니다. 설치되지 않은 환경(오프라인)에서는 그
# ignore가 "미사용"이 되는데, pyproject의 warn_unused_ignores=false 설정 덕분에
# 오류가 되지 않아 두 환경 모두에서 mypy가 통과합니다.
try:
    import feedparser
except ImportError:  # pragma: no cover
    # feedparser는 fetch_feed 안에서만 필요합니다. 순수 로직/테스트가
    # 이 라이브러리 없이도 모듈을 import할 수 있도록 지연 처리합니다.
    feedparser = None  # type: ignore[assignment]

try:
    import requests
except ImportError:  # pragma: no cover
    # requests는 fetch_feed/send_to_slack 안에서만 필요합니다.
    requests = None  # type: ignore[assignment]

try:
    # 로컬에서 .env 파일을 쓰고 싶은 경우를 지원합니다.
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

try:
    from notion_client import Client
except ImportError:  # pragma: no cover
    Client = None  # type: ignore[assignment,misc]


# 피드 항목을 다루는 순수 헬퍼들이 feedparser에 강하게 묶이지 않도록
# 가벼운 타입 별칭을 사용합니다. 런타임에는 feedparser의 항목(dict 유사)이
# 그대로 들어오며, 테스트에서는 평범한 dict를 넣어도 동작합니다.
Entry = Mapping[str, Any]


LOG = logging.getLogger("gsai_notifier")


def _load_env_file() -> None:
    """ENV_FILE(기본 .env)이 있으면 읽습니다. 이미 있는 환경변수는 덮어쓰지 않습니다."""
    if load_dotenv is not None:
        env_file = os.getenv("ENV_FILE", ".env")
        if Path(env_file).is_file():
            load_dotenv(env_file, override=False)


# USER_AGENT, HTTP_RETRIES 등은 모듈을 읽을 때 정해지므로 .env를 그보다 먼저 읽어야 적용됩니다.
_load_env_file()

# 전송 이력 보관 기간. 기준 글이 피드에서 사라져 발행 시각으로 복구할 때
# 이 이력이 중복 방지의 주 방어선이 됩니다. 게시판 피드의 첫 페이지에는 9개월 전 글까지 있으므로
# 그보다 길게 둡니다(이 사이트의 글은 1년에 100개 남짓이라 파일은 작게 유지됩니다).
_SENT_ARTICLES_MAX_AGE_DAYS = 400

# 이력이 비정상적으로 커지는 것을 막는 상한(오래된 항목부터 버립니다).
_SENT_ARTICLES_MAX_KEYS = 2000

# SNU 방화벽이 봇 UA를 차단하므로 브라우저 UA를 사용합니다(USER_AGENT로 재정의 가능).
_USER_AGENT = os.getenv("USER_AGENT") or (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_ACCEPT_HEADER = (
    "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.1"
)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    v = value.strip().lower()
    if v in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "f", "no", "n", "off"}:
        return False
    return default


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value.strip())
    except Exception:
        return default


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chunked(items: list[Any], size: int) -> Iterable[list[Any]]:
    if size <= 0:
        yield items
        return
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ---------------------------------------------------------------------------
# 네트워크 재시도
# ---------------------------------------------------------------------------

# 네트워크 재시도 설정. 일시적 오류(연결/타임아웃/HTTP 5xx)만 소수 횟수로 재시도합니다.
# 환경변수로 조정 가능: HTTP_RETRIES(기본 3, 최초 시도 후 추가 재시도 횟수),
# HTTP_BACKOFF(기본 0.5초, backoff * 2**attempt 로 지수 증가).
_HTTP_RETRIES = max(0, _parse_int(os.getenv("HTTP_RETRIES"), 3))
try:
    _HTTP_BACKOFF = max(0.0, float(os.getenv("HTTP_BACKOFF", "0.5")))
except (TypeError, ValueError):
    _HTTP_BACKOFF = 0.5

# 백오프 상한(초). 지수 증가가 무한정 커지지 않도록 delay를 이 값으로 클램프합니다.
# HTTP_BACKOFF_MAX 환경변수로 조정 가능(기본 30초, 0 이상).
try:
    _HTTP_BACKOFF_MAX = max(0.0, float(os.getenv("HTTP_BACKOFF_MAX", "30.0")))
except (TypeError, ValueError):
    _HTTP_BACKOFF_MAX = 30.0

# 지터 계수(최대 +10%). 여러 클라이언트가 동시에 재시도하며 몰리는 것을 막습니다.
_HTTP_BACKOFF_JITTER = 0.10

# time.sleep을 모듈 수준 이름으로 참조해 테스트에서 monkeypatch할 수 있게 합니다.
_sleep = time.sleep

# 지터의 무작위 원천도 모듈 수준 이름으로 참조합니다. 테스트에서 gn._rand를
# 고정값(예: 0.0)으로 monkeypatch하면 지터가 없어져 기존 sleep 시퀀스 단언이
# 그대로 유지됩니다. _rand()가 0.0을 반환하면 지연 값은 지터 도입 전과 동일합니다.
# 반환 타입을 float로 명시해 _backoff_delay의 warn_return_any를 방지합니다.
_rand: Callable[[], float] = random.random


def _backoff_delay(backoff: float, attempt: int, max_backoff: float) -> float:
    """지수 백오프 지연을 계산하되, 상한(max_backoff)으로 클램프하고 소량의 지터를 더합니다.

    - base = backoff * 2**attempt 를 먼저 상한으로 클램프합니다.
    - 그 위에 최대 +10%의 지터를 얹되, 최종 값도 상한을 넘지 않도록 다시 클램프합니다.
    - _rand()가 0.0이면 지연 값은 지터 도입 이전(min(base, cap))과 정확히 같습니다.
    """
    # 2.0**attempt(float 거듭제곱)로 계산해 mypy가 결과를 Any가 아닌 float로 좁히게 합니다.
    # 지수는 항상 0 이상이므로 2**attempt(정수)와 값이 동일합니다.
    base = min(backoff * (2.0**attempt), max_backoff)
    jittered = base * (1 + _HTTP_BACKOFF_JITTER * _rand())
    return min(jittered, max_backoff)


class _TransientHTTPError(Exception):
    """HTTP 5xx 응답처럼 재시도할 가치가 있는 일시적 오류를 표현합니다."""


def _retryable_exceptions() -> tuple[type[BaseException], ...]:
    """재시도 대상 예외 타입 튜플을 방어적으로 구성합니다.

    requests/urllib3가 설치되지 않은 환경(테스트 샌드박스)에서도 동작하도록
    requests.exceptions가 있으면 그 연결/타임아웃 계열을 포함하고, 없으면
    표준 OSError로 폴백합니다. 내부에서 던지는 _TransientHTTPError는 항상 포함합니다.
    """
    types_list: list[type[BaseException]] = [_TransientHTTPError]
    exc_module = getattr(requests, "exceptions", None) if requests is not None else None
    if exc_module is not None:
        for name in ("ConnectionError", "Timeout", "ChunkedEncodingError"):
            exc_type = getattr(exc_module, name, None)
            if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
                types_list.append(exc_type)
    else:
        types_list.append(OSError)
    return tuple(types_list)


def _is_server_error(resp: Any) -> bool:
    """응답 상태 코드가 HTTP 5xx인지(재시도 대상인지) 판단합니다."""
    status = getattr(resp, "status_code", None)
    return isinstance(status, int) and 500 <= status <= 599


def _is_rate_limited(resp: Any) -> bool:
    """HTTP 429(요청 과다)인지 판단합니다. Slack은 짧은 시간에 여러 번 보내면 429를 줍니다."""
    return getattr(resp, "status_code", None) == 429


def _retry_after_seconds(resp: Any) -> float | None:
    """429 응답의 Retry-After 헤더(초)를 읽습니다. 없거나 해석할 수 없으면 None."""
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _request_with_retry(
    func: Callable[..., Any],
    *args: Any,
    retries: int = _HTTP_RETRIES,
    backoff: float = _HTTP_BACKOFF,
    max_backoff: float = _HTTP_BACKOFF_MAX,
    **kwargs: Any,
) -> Any:
    """func(requests.get/post)를 호출하고 일시적 오류만 지수 백오프로 재시도합니다.

    - 연결/타임아웃 계열 예외와 HTTP 5xx 응답은 재시도합니다.
    - HTTP 429는 Retry-After(없으면 백오프)만큼 기다린 뒤 재시도합니다.
    - 그 밖의 4xx 및 비일시적 오류/예외는 재시도하지 않고 즉시 전파합니다.
    - 마지막 시도의 응답/예외는 그대로 반환·전파합니다.
    """
    retryable = _retryable_exceptions()
    last_exc: BaseException | None = None
    # 총 시도 횟수 = 최초 1회 + retries회 재시도
    for attempt in range(retries + 1):
        try:
            resp = func(*args, **kwargs)
        except retryable as e:
            last_exc = e
            if attempt >= retries:
                raise
        else:
            # 5xx는 일시적 장애로 간주해 재시도합니다. 429는 서버가 알려준
            # Retry-After만큼(상한 내에서) 기다린 뒤 재시도합니다.
            # 그 외(2xx/3xx/4xx)는 그대로 반환합니다.
            if _is_rate_limited(resp) and attempt < retries:
                last_exc = None
                wait = _retry_after_seconds(resp)
                if wait is None:
                    wait = _backoff_delay(backoff, attempt, max_backoff)
                _sleep(min(wait, max_backoff))
                continue
            if _is_server_error(resp) and attempt < retries:
                last_exc = None
                _sleep(_backoff_delay(backoff, attempt, max_backoff))
                continue
            return resp
        # 예외를 잡아 재시도하는 경로에서만 여기 도달합니다.
        _sleep(_backoff_delay(backoff, attempt, max_backoff))
    # 이론상 도달하지 않지만, 안전하게 마지막 예외를 전파합니다.
    if last_exc is not None:  # pragma: no cover
        raise last_exc
    raise RuntimeError("재시도 로직 오류")  # pragma: no cover


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    slack_webhook_url: str | None
    feed_urls: list[str]
    state_file: Path
    initial_notify_count: int
    max_items_per_message: int
    on_state_miss: str  # "skip" | "send"
    verify_ssl: bool
    dry_run: bool
    notion_token: str | None
    notion_page_id: str | None
    # (시작 시, 끝 시) KST. 이 시간대에는 아무것도 보내지 않고 다음 실행으로 미룹니다.
    quiet_hours: tuple[int, int] | None = None


_KST = timezone(timedelta(hours=9))


def _now_kst() -> datetime:
    """현재 KST 시각. 테스트에서 monkeypatch할 수 있도록 함수로 둡니다."""
    return datetime.now(_KST)


def _parse_quiet_hours(value: str | None) -> tuple[int, int] | None:
    """ "22-8" 형식(KST 시 단위, 끝 시각 미포함)을 (22, 8)로 해석합니다. 비어 있으면 None."""
    if value is None or not value.strip():
        return None
    parts = value.strip().split("-")
    try:
        if len(parts) != 2:
            raise ValueError
        start, end = (int(p.strip()) for p in parts)
    except ValueError:
        raise ValueError(f"QUIET_HOURS 형식이 올바르지 않습니다(예: 22-8): {value!r}") from None
    if not (0 <= start <= 23 and 0 <= end <= 23) or start == end:
        raise ValueError(f"QUIET_HOURS는 0~23 사이의 서로 다른 두 시각이어야 합니다: {value!r}")
    return start, end


def _in_quiet_hours(hour: int, quiet_hours: tuple[int, int] | None) -> bool:
    """hour(0~23)가 조용한 시간대 [start, end)에 드는지. 자정을 넘는 구간(22-8)도 처리합니다."""
    if quiet_hours is None:
        return False
    start, end = quiet_hours
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def load_config() -> Config:
    # 1) .env(옵션) 로드
    _load_env_file()

    # 2) 환경변수 파싱
    slack_webhook_url = os.getenv("SLACK_WEBHOOK_URL") or None
    feed_urls_raw = os.getenv("FEED_URLS", "https://gsai.snu.ac.kr/feed/")
    feed_urls = [u.strip() for u in feed_urls_raw.split(",") if u.strip()]

    state_file = Path(os.getenv("STATE_FILE", ".state/state.json"))
    initial_notify_count = _parse_int(os.getenv("INITIAL_NOTIFY_COUNT"), 0)
    max_items_per_message = _parse_int(os.getenv("MAX_ITEMS_PER_MESSAGE"), 10)
    on_state_miss = (os.getenv("ON_STATE_MISS", "skip") or "skip").strip().lower()
    verify_ssl = _parse_bool(os.getenv("VERIFY_SSL"), True)
    dry_run = _parse_bool(os.getenv("DRY_RUN"), False)

    if not feed_urls:
        raise ValueError("FEED_URLS가 비어 있습니다. 최소 1개 피드 URL이 필요합니다.")

    if on_state_miss not in {"skip", "send"}:
        raise ValueError("ON_STATE_MISS는 skip 또는 send 여야 합니다.")

    if not dry_run and not slack_webhook_url:
        raise ValueError("SLACK_WEBHOOK_URL이 필요합니다. (또는 DRY_RUN=true로 테스트)")

    notion_token = os.getenv("NOTION_TOKEN")
    notion_page_id = os.getenv("NOTION_PAGE_ID")
    quiet_hours = _parse_quiet_hours(os.getenv("QUIET_HOURS"))

    return Config(
        slack_webhook_url=slack_webhook_url,
        feed_urls=feed_urls,
        state_file=state_file,
        initial_notify_count=max(0, initial_notify_count),
        max_items_per_message=max(1, max_items_per_message),
        on_state_miss=on_state_miss,
        verify_ssl=verify_ssl,
        dry_run=dry_run,
        notion_token=notion_token,
        notion_page_id=notion_page_id,
        quiet_hours=quiet_hours,
    )


# ---------------------------------------------------------------------------
# 상태 파일(state.json)
# ---------------------------------------------------------------------------


class StateFileError(Exception):
    """상태 파일이 있으나 읽거나 해석할 수 없을 때(손상/충돌 표식/잘못된 형태) 발생합니다."""


def load_state(path: Path, *, strict: bool = False) -> dict[str, Any]:
    """
    상태 파일 포맷(v1):
    {
      "version": 1,
      "feeds": {
        "<feed_url>": {
          "last_id": "...",         # 마지막으로 처리한 글의 uid
          "last_published": "...",  # 그 시점 피드의 최신 발행 시각(ISO)
          "updated_at": "..."
        }
      },
      "sent_articles": {"<uid 또는 link>": "<전송 시각 ISO>"},
      "feed_titles": {"<feed_url>": "<게시판 이름>"},
      # 지금 못 읽고 있는 피드만(모두 정상이면 키 자체가 없음)
      "feed_failures": {"<feed_url>": {"since": "<첫 실패 ISO>", "alerted": false}}
    }

    `last_published`는 기준 글이 피드에서 사라졌을 때 발행 시각으로 새 글을
    복구하기 위한 것이고, `sent_articles`는 피드 간/실행 간 중복 전송을 막는
    이력입니다. 둘 다 없어도 동작하므로 과거 상태 파일과 호환됩니다.

    파일이 없으면 첫 실행으로 보고 빈 상태를 돌려줍니다. 파일이 있는데 읽을 수
    없거나 깨져 있으면, 기본(strict=False)은 경고 후 빈 상태로 시작하고
    strict=True면 StateFileError를 던집니다. 실제 실행(run_once)은 strict로
    읽습니다: 깨진 파일을 첫 실행처럼 다루면 그 사이 글을 놓치거나(기준점 재설정)
    수동 실행에서 이미 알린 글을 다시 보내고, 전송 이력까지 덮어써 버리기 때문입니다.
    """
    default_state: dict[str, Any] = {"version": 1, "feeds": {}}
    if not path.exists():
        return default_state

    # 빈 파일/깨진 JSON 등으로 봇이 멈추지 않도록 방어적으로 읽습니다.
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as e:
        if strict:
            raise StateFileError(f"상태 파일을 읽을 수 없습니다({path}): {e}") from e
        LOG.warning("상태 파일 읽기 실패(%s). 초기 상태로 시작합니다: %s", path, e)
        return default_state

    if not raw.strip():
        if strict:
            raise StateFileError(f"상태 파일이 비어 있습니다({path})")
        LOG.info("상태 파일이 비어 있습니다(%s). 초기 상태로 시작합니다.", path)
        return default_state

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        if strict:
            raise StateFileError(f"상태 파일 JSON 파싱 실패({path}): {e}") from e
        LOG.warning("상태 파일 JSON 파싱 실패(%s). 초기 상태로 시작합니다: %s", path, e)
        return default_state

    # 과거에 단순 dict 형태로 저장했을 경우를 흡수
    if isinstance(data, dict) and "feeds" not in data and "version" not in data:
        feeds = {k: {"last_id": v, "updated_at": _now_iso()} for k, v in data.items()}
        return {"version": 1, "feeds": feeds}

    if not isinstance(data, dict) or not isinstance(data.get("feeds"), dict):
        if strict:
            raise StateFileError(f"상태 파일 형식이 올바르지 않습니다({path})")
        return default_state

    return data


def _state_fingerprint(state: Mapping[str, Any]) -> str:
    """저장 여부 판단용 지문(키 순서와 무관하게 내용이 같으면 같은 값).

    게시판 이름(feed_titles)은 장애 알림 문구에만 쓰므로, 그것만 바뀌었을 때는 커밋을
    만들지 않고 다음 실제 변화 때 함께 저장되도록 뺍니다.
    """
    relevant = {k: v for k, v in state.items() if k != "feed_titles"}
    return json.dumps(relevant, sort_keys=True, ensure_ascii=False)


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 피드 조회와 글 식별·표시 정보
# ---------------------------------------------------------------------------


def _check_state_writable(path: Path) -> None:
    """save_state가 쓸 임시 파일을 만들어 봅니다(못 만들면 OSError)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    probe = path.with_suffix(path.suffix + ".tmp")
    probe.open("a", encoding="utf-8").close()
    probe.unlink()


def fetch_feed(url: str, *, verify_ssl: bool) -> Any:
    if requests is None or feedparser is None:  # pragma: no cover
        raise RuntimeError(
            "requests/feedparser 라이브러리가 설치되지 않았습니다. pip install -r requirements.txt"
        )

    # SNU 방화벽(WAF)이 봇 성격의 User-Agent를 차단하므로 일반 브라우저로 요청합니다.
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": _ACCEPT_HEADER,
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    resp = _request_with_retry(requests.get, url, headers=headers, timeout=20, verify=verify_ssl)
    resp.raise_for_status()

    # 일부 글의 본문은 src=\"…\"처럼 따옴표가 이스케이프된 채 나와 feedparser가 이미지 주소를
    # 버립니다. 세미나 포스터를 보여 주려면 풀어 줘야 합니다.
    content = re.sub(rb'(?<!\\)\\+"', b'"', resp.content)
    # 깨진 바이트가 하나라도 있으면 feedparser가 피드 전체를 다른 인코딩으로 읽어 모든 제목이
    # 깨집니다. 그 바이트만 바꿔 나머지 글은 제대로 읽게 합니다.
    if b"utf-8" in content[:200].lower():
        content = content.decode("utf-8", errors="replace").encode("utf-8")
    parsed = feedparser.parse(content)

    # 응답이 중간에 끊기면 마지막 글이 발행 시각 없이 읽히거나 목록이 짧아져, 새 글을 놓치거나 옛
    # 글을 다시 보낼 수 있습니다. 실패로 처리하고 다음 실행에서 다시 읽습니다. (제어 문자 같은
    # 사소한 오류도 bozo로 표시되므로 끝 태그까지 봅니다.)
    if (
        parsed.entries
        and parsed.get("bozo")
        and not content.rstrip().endswith((b"</rss>", b"</feed>", b"</rdf:RDF>"))
    ):
        raise RuntimeError(f"피드 응답이 중간에 끊겼습니다: {url}")

    # 항목이 0개면 정상 응답이 아닐 가능성이 큽니다(차단/장애/포맷 변경).
    # 조용히 "새 글 없음"으로 넘어가면 알림이 멈춘 걸 알 수 없으므로 실패로 처리합니다.
    if not parsed.entries:
        # 방화벽 차단 페이지는 200으로 내려오고 항목이 없습니다. 차단 표식은 항목이
        # 없을 때만 원인 설명에 씁니다. 정상 피드의 글 본문이 snucert.snu.ac.kr을
        # 언급하더라도(보안 공지 등) 그 피드를 차단으로 오판하지 않기 위함입니다.
        if b"waf/error" in resp.content or b"snucert.snu.ac.kr" in resp.content:
            raise RuntimeError(f"방화벽(WAF)에 차단되었습니다. User-Agent 확인이 필요합니다: {url}")
        reason = f" ({parsed.get('bozo_exception')})" if parsed.get("bozo") else ""
        raise RuntimeError(f"피드에 항목이 없습니다{reason}: {url}")

    return parsed


# WordPress가 글 번호로 만든 주소(예: https://gsai.snu.ac.kr/18486/). 글 번호는 사이트
# 안에서 유일하고 바뀌지 않으므로 글을 구별하는 가장 확실한 값입니다.
_NUMERIC_PERMALINK = re.compile(r"^https?://[^/?#]+/\d+/?$")
# 막 올라온 글은 한동안 `/?p=18674`로 나오다가 `/18674/`로 바뀝니다(2026-12 확인).
_SHORT_PERMALINK = re.compile(r"^(https?://[^/?#]+)/\?p=(\d+)$")


def _canonical_post_url(url: str) -> str:
    """`/?p=번호` 주소를 `/번호/`로 바꿉니다. 그 밖의 값은 그대로 둡니다.

    두 주소를 다르게 보면, 주소가 바뀌는 사이 제목이 고쳐져 guid까지 달라졌을 때
    이미 보낸 글이 다시 전송됩니다.
    """
    return _SHORT_PERMALINK.sub(r"\1/\2/", url.strip())


def _legacy_uid(entry: Entry) -> str:
    """예전 식별자 규칙(id > guid > link > 제목|발행시각). 과거 state.json의 기준점과 비교용."""
    for key in ("id", "guid", "link"):
        v = entry.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    title = (entry.get("title") or "").strip()
    published = (entry.get("published") or entry.get("updated") or "").strip()
    return f"{title}|{published}"


def entry_uid(entry: Entry) -> str:
    """글 식별자. 글 번호 주소가 있으면 그것을, 없으면 예전 규칙(id 우선)을 씁니다.

    이 사이트의 guid는 제목을 앞 30자에서 자른 주소라(실측 70개 중 62개가 정확히 30자)
    앞부분이 같은 두 글이 같은 guid를 가질 수 있습니다. 그러면 새 글이 '이미 보낸 글'로
    판정되어 조용히 누락됩니다. 글 번호 주소는 그런 충돌이 없습니다.
    """
    link = entry.get("link")
    if isinstance(link, str):
        url = _canonical_post_url(link)
        if _NUMERIC_PERMALINK.match(url):
            return url
    return _legacy_uid(entry)


def _is_bookmark(entry: Entry, last_seen_id: str | None) -> bool:
    """이 글이 저장된 기준점인지. 식별자 규칙을 바꾸기 전에 저장된 기준점(guid)도 인정합니다."""
    if last_seen_id is None:
        return False
    return entry_uid(entry) == last_seen_id or _legacy_uid(entry) == last_seen_id


def entry_title(entry: Entry) -> str:
    return (entry.get("title") or "").strip()


# Slack 메시지에 붙일 본문 앞부분 길이(0이면 끔). 세미나는 연사·주제, 공지는 신청 기한,
# 채용은 접수 기간처럼 판단에 필요한 정보가 본문 앞부분에 있습니다.
_SLACK_EXCERPT_CHARS = max(0, _parse_int(os.getenv("SLACK_EXCERPT_CHARS"), 120))

_HTML_TAG = re.compile(r"<[^<>]+>")


_UPLOADED_IMAGE = re.compile(
    r"""<img\b[^>]{0,2000}?\bsrc=["']([^"'\s]{0,300}?/wp-content/uploads/"""
    r"""[^"'\s]{1,300}?\.(?:jpe?g|png|gif))["']""",
    re.I,
)
_SEMINAR_BOARD = "세미나 게시판"
# WordPress가 모든 글 본문 끝에 붙이는 꼬리. 이것만 있는 본문은 글자가 없는 글입니다.
_WP_FOOTER_ONLY = re.compile(r"The post .+ appeared first on .+")


def entry_poster(entry: Entry) -> str:
    """메시지에 함께 보여 줄 포스터 주소(없으면 빈 문자열).

    세미나 글은 일시·장소가 본문이 아니라 포스터에만 있는 경우가 대부분입니다. 그래서 세미나
    게시판 글과, 본문에 글자가 전혀 없는 글에만 붙입니다. 이 사이트에 올린 이미지만 씁니다.
    """
    body = _entry_body(entry)
    text = _html_to_text(body)
    if (
        _SEMINAR_BOARD not in entry_categories(entry)
        and text
        and not _WP_FOOTER_ONLY.fullmatch(text)
    ):
        return ""
    link = entry_link(entry)
    for src in _UPLOADED_IMAGE.findall(body):
        try:
            url = urljoin(link, html.unescape(src))
            parts = urlsplit(url)
            if parts.scheme == "https" and parts.netloc == urlsplit(link).netloc:
                return url
        except ValueError:  # 깨진 주소(https://[…) 하나 때문에 글 전송이 막히면 안 됩니다.
            continue
    return ""


def _html_to_text(raw: str) -> str:
    return " ".join(html.unescape(_HTML_TAG.sub(" ", raw)).split())


def _entry_body(entry: Entry) -> str:
    """글 본문 HTML(content:encoded). 없으면 요약."""
    for part in entry.get("content") or []:
        value = part.get("value") if isinstance(part, Mapping) else None
        if isinstance(value, str) and value.strip():
            return value
    raw = entry.get("summary") or entry.get("description") or ""
    return raw if isinstance(raw, str) else ""


_BLOCK_END = re.compile(r"</(?:p|div|li|h[1-6])>|<br\b", re.I)


def _without_repeated_title(entry: Entry, text: str) -> str:
    """본문 첫 문단이 제목을 그대로 되풀이한 글이면 요약에서 그 부분을 뗍니다."""
    title = "".join(entry_title(entry).split())
    blocks = ("".join(_html_to_text(b).split()) for b in _BLOCK_END.split(_entry_body(entry)))
    if not title or next(filter(None, blocks), "") != title:
        return text
    m = re.match(r"\s*".join(map(re.escape, title)) + r"\s+(?=\S)", text)
    return text[m.end() :] if m else text


def _without_courtesy_lead(entry: Entry, text: str) -> str:
    """ "…을 아래와 같이 안내하오니 참고 바랍니다." 같은 첫 문장을 뗍니다.

    제목을 되풀이할 뿐이라 정작 필요한 대상·기간·방법이 120자 밖으로 밀려납니다. 날짜가 든
    문장과, 첫 문장에 연사·주제가 있는 세미나 글은 그대로 둡니다.
    """
    lead = _COURTESY_LEAD.match(text)
    if (
        lead is None
        or len(text) - lead.end() < 40
        or _LEAD_HAS_DATE.search(lead.group(0))
        or _SEMINAR_BOARD in entry_categories(entry)
    ):
        return text
    return text[lead.end() :]


def entry_excerpt(entry: Entry, limit: int) -> str:
    """본문 요약(summary) 앞부분을 평문으로(HTML 태그·엔티티·공백 정리, limit자에서 자름)."""
    if limit <= 0:
        return ""
    raw = entry.get("summary") or entry.get("description") or ""
    if not isinstance(raw, str):
        return ""
    text = _html_to_text(raw).strip(" |")
    # WordPress가 붙이는 "더 보기" 꼬리는 정보가 없으므로 뗍니다.
    if len(text) < 2000:  # 더 길면 꼬리는 어차피 잘려 나가고, 긴 글에서는 이 정규식이 느립니다.
        text = re.sub(
            r"\s*(\[(?:…|&hellip;|\.\.\.)\]|The post .+ appeared first on .+)$", "", text
        ).strip()
    text = _without_courtesy_lead(entry, _without_repeated_title(entry, text))
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space >= limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,.·|") + "…"


# 본문에서 "신청기한: 2026. 12. 11.(금) 18:00", "접수기간: 11. 16.(월) ~ 11. 27.(금)" 같은 부분.
# '지원기간'·'등록기간'은 장학금 지급 기간이나 학기 기간인 경우가 많아 넣지 않습니다.
_DATE = (
    r"(?:(?:20)?\d\d\s*[.년]\s*(?=\d{1,2}\s*[.월]\s*\d))?"
    r"(?:1[0-2]|0?[1-9])\s*[.월]\s*(?:3[01]|[12]\d|0?[1-9])(?!\d)\s*[일.]?"
    r"\s*(?:\([월화수목금토일](?:요일)?\))?"
    r"(?:,?\s*(?:(?:오전|오후|낮|밤)\s*)?\d{1,2}(?::\d{2}|\s*시(?:\s*\d{1,2}\s*분)?)|\s*(?:자정|정오))?"
)
_DEADLINE = re.compile(
    r"((?:신청|접수|제출|모집|조사)\s?(?:기한|기간|마감)|지원\s?(?:기한|마감))(?:\s*및\s*방법)?\s*[:：]?\s*"
    rf"((?:1차\s*[:：]\s*)?(?:[~～]\s*)?{_DATE}(?P<end>\s*[~～–-]\s*{_DATE})?)"
)
# 날짜 뒤에 이것이 이어지면 앞 날짜는 시작일이거나(끝나는 날을 해석하지 못한 경우) 날짜가 아닙니다.
_RANGE_CONTINUES = re.compile(rf"\s*(?:[~～–-]|부터|명)|.{{0,15}}?[~～–—-]\s*{_DATE}")
# 기한이 바뀌었다는 표시("→ 12. 18.", "연장: …"). 앞의 옛 기한을 보여 주지 않습니다.
_DEADLINE_CHANGED = re.compile(r"(?:까지)?\s*(?:→|\(?(?:기한\s*)?(?:연장|변경))")
# "10. 13. 18시까지이나, 확인을 위해 10. 12.까지 받습니다"처럼 더 이른 기한이 뒤따르는 글.
_DEADLINE_EXCEPTION = re.compile(r".{0,80}?까지(?:이나|이지만|지만)[\s,]")
_COURTESY_LEAD = re.compile(
    r"[^.!?]{10,160}?(?:바랍니다|안내\s?드립니다|안내합니다|안내해\s?드립니다|알려\s?드립니다"
    r"|개최합니다|운영합니다|선발합니다|공고합니다)\.\s+(?=\S)"
)
_LEAD_HAS_DATE = re.compile(_DATE + r"|\d{1,2}\s*/\s*\d{1,2}|\d{1,2}:\d{2}|\d{1,2}\s*시|까지|요일")
_STRUCK_TEXT = re.compile(r"<(s|del|strike)\b[^<>]*>(?:(?!<\1\b).)*?</\1>", re.I | re.S)


def entry_deadline(entry: Entry) -> str:
    """본문에 적힌 신청·접수 기한("신청기한: 2026. 12. 11.(금)"). 확실하지 않으면 빈 문자열.

    시작일이나 옛 기한을 마감일처럼 보여 주면 안 보여 주는 것보다 해로우므로, 끝나는 날을
    해석하지 못했거나 기한이 바뀐 것으로 보이면 표시하지 않습니다.
    """
    text = _html_to_text(_STRUCK_TEXT.sub(" ", _entry_body(entry)))
    text = re.sub("[∼〜]", "~", text)
    for m in _DEADLINE.finditer(text):
        label, value = m.group(1), m.group(2).strip()
        if _DEADLINE_CHANGED.match(text, m.end()) or _DEADLINE_EXCEPTION.match(text, m.end()):
            return ""
        if not m.group("end") and not value.startswith(("~", "～")):
            if label.endswith("기간") or _RANGE_CONTINUES.match(text, m.end()):
                continue
        return f"{label}: {value}"
    return ""


def _deadline_not_in(entry: Entry, excerpt: str) -> str:
    """메시지에 따로 보여 줄 기한. 본문 앞부분에 이름표까지 이미 보이면 빈 문자열."""
    deadline = entry_deadline(entry)
    return "" if entry_deadline({"summary": excerpt}) == deadline else deadline


# WordPress가 모든 글에 기본으로 붙이는 카테고리. 정보가 없으므로 표시하지 않습니다.
_GENERIC_CATEGORIES = frozenset({"분류되지 않음", "uncategorized", "미분류"})


def entry_categories(entry: Entry) -> list[str]:
    """글의 게시판(카테고리) 이름들. 기본 카테고리는 빼고, 순서는 유지하며 중복을 없앱니다."""
    names: list[str] = []
    for tag in entry.get("tags") or []:
        term = (tag.get("term") or "").strip() if isinstance(tag, Mapping) else ""
        if term and term.lower() not in _GENERIC_CATEGORIES and term not in names:
            names.append(term)
    return names


def _clean_feed_title(title: str) -> str:
    """카테고리 피드 제목의 'Archives - 사이트명' 꼬리를 떼어 게시판 이름만 남깁니다.

    예: "장학/국제 Archives - 협동과정 인공지능 전공" → "장학/국제"
    """
    title = title.strip()
    head, sep, _site = title.partition(" Archives - ")
    return head.strip() if sep and head.strip() else title


def entry_link(entry: Entry) -> str:
    return (entry.get("link") or "").strip()


def entry_pub(entry: Entry) -> str:
    return (entry.get("published") or entry.get("updated") or "").strip()


def entry_published_dt(entry: Entry) -> datetime | None:
    """항목의 발행 시각을 UTC datetime으로 반환합니다(해석 불가하면 None).

    feedparser는 `published_parsed`/`updated_parsed`에 time.struct_time을 담아
    주며, 테스트에서는 같은 자리에 평범한 튜플을 넣어도 동작합니다.
    """
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if not parsed:
            continue
        try:
            y, mo, d, h, mi, s = (int(v) for v in tuple(parsed)[:6])
        except (TypeError, ValueError):
            continue
        try:
            return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _newest_published_iso(entries: list[Entry]) -> str | None:
    """항목들 중 가장 최신 발행 시각을 ISO 문자열로 반환합니다."""
    stamps = [dt for dt in (entry_published_dt(e) for e in entries) if dt is not None]
    if not stamps:
        return None
    return max(stamps).isoformat()


def _parse_iso_utc(value: str | None) -> datetime | None:
    """ISO 문자열을 UTC datetime으로 해석합니다(실패하면 None)."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


# ---------------------------------------------------------------------------
# 전송 이력과 새 글 판정
# ---------------------------------------------------------------------------


def _prune_sent_articles(sent_articles: dict[str, str]) -> dict[str, str]:
    """오래된 전송 이력을 제거하고, 개수 상한을 넘으면 오래된 것부터 버립니다."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=_SENT_ARTICLES_MAX_AGE_DAYS)
    kept: list[tuple[str, str, datetime]] = []
    for key, ts in sent_articles.items():
        dt = _parse_iso_utc(ts) if isinstance(ts, str) else None
        if dt is not None and dt >= cutoff:
            # 예전에 `?p=번호`로 기록된 이력도 바뀐 주소와 맞도록 통일합니다.
            kept.append((_canonical_post_url(key), ts, dt))

    if len(kept) > _SENT_ARTICLES_MAX_KEYS:
        # 최신 항목이 중복 방지에 더 중요하므로 오래된 것부터 잘라냅니다.
        kept.sort(key=lambda item: item[2], reverse=True)
        kept = kept[:_SENT_ARTICLES_MAX_KEYS]

    return {key: ts for key, ts, _ in kept}


def _entry_already_sent(
    entry: Entry,
    sent_ids: set[str],
    sent_articles: dict[str, str],
) -> bool:
    """한 번이라도 보낸 글인지 uid와 link 모두로 확인합니다."""
    uid = entry_uid(entry)
    link = _canonical_post_url(entry_link(entry))
    if uid in sent_ids or uid in sent_articles:
        return True
    if link and (link in sent_ids or link in sent_articles):
        return True
    return False


def _mark_entries_sent(
    entries: Iterable[Entry],
    sent_ids: set[str],
    sent_articles: dict[str, str],
) -> None:
    """보낸 글의 uid와 link를 모두 기록합니다."""
    now = _now_iso()
    for e in entries:
        uid = entry_uid(e)
        link = _canonical_post_url(entry_link(e))
        sent_ids.add(uid)
        sent_articles[uid] = now
        if link:
            sent_ids.add(link)
            sent_articles[link] = now


def _new_entries_by_published(
    entries: list[Entry],
    last_published: str | None,
) -> list[Entry] | None:
    """발행 시각을 기준으로 새 글을 가려냅니다(오래된 글부터).

    기준 시각이 없거나 항목 중 날짜를 해석할 수 없는 것이 있으면 None을 돌려
    호출자가 기존 ON_STATE_MISS 경로를 쓰도록 합니다. 일부만 날짜가 있는
    피드에서 섣불리 판단해 과다 전송하는 것을 막기 위함입니다.
    """
    cutoff = _parse_iso_utc(last_published)
    if cutoff is None:
        return None

    dated: list[tuple[Entry, datetime]] = []
    for e in entries:
        dt = entry_published_dt(e)
        if dt is None:
            return None
        dated.append((e, dt))

    newer = [(e, dt) for e, dt in dated if dt > cutoff]
    newer.sort(key=lambda item: item[1])  # 오래된 글부터 알림
    return [e for e, _ in newer]


def compute_new_entries(
    entries: list[Entry],
    last_seen_id: str | None,
    last_published: str | None = None,
) -> tuple[list[Entry], str | None, bool]:
    """
    returns: (new_entries_oldest_first, newest_id, last_seen_found_in_feed)

    `last_seen_id`를 피드에서 찾으면 그 위치를 기준으로 새 글을 가립니다.
    찾지 못한 경우(기준 글이 삭제되었거나 피드 표시 개수를 넘겨 밀려난 경우)
    `last_published`가 주어지면 발행 시각으로 새 글을 복구해 누락을 막습니다.
    복구에 성공하면 found=True로 돌려주어 호출자가 ON_STATE_MISS 경로로
    빠지지 않게 합니다. 중복은 sent_articles 이력이 따로 막아 줍니다.
    """
    if not entries:
        return [], None, True

    newest_id = entry_uid(entries[0])
    if last_seen_id is None:
        return [], newest_id, True

    new_entries: list[Entry] = []
    found = False
    for e in entries:
        if _is_bookmark(e, last_seen_id):
            found = True
            break
        new_entries.append(e)

    if found:
        new_entries.reverse()  # 오래된 글부터 알림
        return new_entries, newest_id, True

    recovered = _new_entries_by_published(entries, last_published)
    if recovered is not None:
        LOG.warning(
            "기준 글이 피드에 없어 발행 시각으로 복구했습니다: last_id=%s, 복구된 새 글=%d건",
            last_seen_id,
            len(recovered),
        )
        return recovered, newest_id, True

    return [], newest_id, False


# ---------------------------------------------------------------------------
# Slack 메시지와 전송
# ---------------------------------------------------------------------------

# gsai.snu.ac.kr의 RSS 발행 시각(pubDate)은 한국 시각을 UTC(+0000)로 잘못 표시합니다.
# 글 페이지의 article:published_time과 article:modified_time을 대조하면, 수정하지 않은 글
# 13개 모두 발행 시각이 수정 시각(올바른 UTC)보다 정확히 9시간 늦습니다(2026-12 확인).
# 그대로 UTC로 믿고 KST로 바꾸면 9시간이 두 번 더해져 오후 3시 이후 글이 다음 날로 표시됩니다.
# 표시할 때만 이 값으로 보정합니다(모든 글이 같은 만큼 밀려 있어 글끼리 비교하는 로직은 무관).
# 사이트가 시간대 설정을 고치면 FEED_PUBDATE_IS_KST=false로 끄세요.
_FEED_PUBDATE_IS_KST = _parse_bool(os.getenv("FEED_PUBDATE_IS_KST"), True)


def entry_published_kst(entry: Entry) -> datetime | None:
    """화면에 보여 줄 발행 시각(KST)."""
    dt = entry_published_dt(entry)
    if dt is None:
        return None
    if _FEED_PUBDATE_IS_KST:
        return dt.replace(tzinfo=_KST)
    return dt.astimezone(_KST)


def _format_date_kr(pub_str: str, entry: Entry) -> str:
    """발행 날짜를 한국식(2026. 12. 08)으로. 시각을 해석할 수 없으면 원문 앞 10자."""
    published = entry_published_kst(entry)
    if published is not None:
        return published.strftime("%Y. %m. %d")
    return pub_str[:10] if pub_str else ""


def _slack_escape(text: str) -> str:
    """Slack mrkdwn 규칙대로 &, <, >를 이스케이프합니다.

    Slack은 <...>를 링크/멘션(<!channel>, <@U...>)으로 해석하므로, 제목에 이 문자가
    있으면 글자가 사라지거나 엉뚱한 링크·전체 알림이 될 수 있습니다.
    """
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slack_title(title: str) -> str:
    """굵게(*...*) 감싸 넣을 제목. 이스케이프에 더해 서식 기호를 비슷한 전각 문자로 바꿉니다.

    제목 속 '*'는 굵게 구간을 끊고, '~'는 두 번 나오면 그 사이가 취소선이 됩니다.
    마감일 표기(~11/30)에 '~'가 흔해서, 한글 문서에서 같은 뜻으로 쓰는 '～'로 바꿉니다.
    """
    return _slack_escape(title).replace("*", "＊").replace("~", "～")


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _now_kst_str() -> str:
    """현재 KST 시각을 포맷팅합니다."""
    kst = timezone(timedelta(hours=9))
    now = datetime.now(kst)
    return now.strftime("%Y. %m. %d  %H:%M KST")


def format_slack_payload(
    feed_title: str,
    items: list[Entry],
    *,
    feed_url: str,
    site_url: str,
    index: int,
    total: int,
) -> dict[str, Any]:
    """Slack Block Kit 기반 프리미엄 페이로드를 생성합니다."""
    count = len(items)
    feed_title = _clean_feed_title(feed_title)
    subtitle = f"🔔 {count}건의 새로운 글"
    if total > 1:
        subtitle += f"  ({index}/{total})"

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                # header는 plain_text이고 최대 150자입니다.
                "text": _truncate(f"📢 {feed_title} 새 글", 150),
                "emoji": True,
            },
        },
        {
            "type": "context",
            "elements": [
                {"type": "mrkdwn", "text": subtitle},
            ],
        },
        {"type": "divider"},
    ]

    has_poster = False
    for e in items:
        title = entry_title(e) or "(제목 없음)"
        link = entry_link(e)
        pub = entry_pub(e)
        date_str = _format_date_kr(pub, e)

        meta = [f"🏷️ {_slack_escape(', '.join(cats))}"] if (cats := entry_categories(e)) else []
        if date_str:
            meta.append(f"📅 {date_str}")

        section_text = f"> *{_slack_title(title)}*"
        if meta:
            section_text += "\n> " + "  ·  ".join(meta)
        excerpt = entry_excerpt(e, _SLACK_EXCERPT_CHARS)
        if deadline := _deadline_not_in(e, excerpt):
            section_text += f"\n> ⏰ {_slack_title(deadline)}"
        if excerpt:
            section_text += f"\n> {_slack_title(excerpt)}"

        section: dict[str, Any] = {
            "type": "section",
            "text": {"type": "mrkdwn", "text": section_text},
        }
        if link:
            section["accessory"] = {
                "type": "button",
                "text": {"type": "plain_text", "text": "확인하기", "emoji": True},
                "url": link,
                "style": "primary",
            }
        blocks.append(section)

        # Slack은 메시지를 받는 동안 이미지를 내려받으므로, 느려지지 않게 메시지당 하나만 넣습니다.
        if not has_poster and (poster := entry_poster(e)):
            has_poster = True
            blocks.append(
                {
                    "type": "image",
                    "image_url": poster,
                    "alt_text": _truncate(f"포스터: {title}", 500),
                }
            )

    # 하단 영역
    view_url = site_url or feed_url.split("/feed")[0] or feed_url
    blocks.extend(
        [
            {"type": "divider"},
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "📋 전체 글 보기", "emoji": True},
                        "url": view_url,
                    },
                ],
            },
            {
                "type": "context",
                "elements": [
                    {"type": "mrkdwn", "text": f"🏫 GSAI Notice Bot  ｜  {_now_kst_str()}"},
                ],
            },
        ]
    )

    # 메시지 맨 위 한 줄이자 모바일 푸시/데스크톱 알림에 보이는 문구입니다. 게시판 이름만
    # 있으면 무슨 글인지 알 수 없으므로 첫 글 제목을 넣습니다.
    first_title = entry_title(items[0]) if items else ""
    if not first_title:
        fallback = f"📢 {_slack_escape(feed_title)} 새 글 {count}건"
    elif count == 1:
        fallback = f"📢 {_slack_escape(first_title)}"
    else:
        fallback = f"📢 {_slack_escape(first_title)} 외 {count - 1}건"
    return {
        "text": fallback,
        "unfurl_links": False,
        "unfurl_media": False,
        "attachments": [{"color": "#003876", "blocks": blocks}],
    }


class SlackRejectedError(RuntimeError):
    """Slack이 메시지 자체를 거부함(HTTP 4xx, 429 제외). 같은 내용으로 재시도해도 실패합니다."""


def _fallback_payload(feed_title: str, items: list[Entry]) -> dict[str, Any]:
    """Block Kit 없이 제목·링크만 담은 최소 메시지. 블록이 거부될 때 대신 보냅니다."""
    lines = [f"📢 {_slack_escape(_clean_feed_title(feed_title))} 새 글 {len(items)}건"]
    for e in items:
        title = _slack_escape(entry_title(e) or "(제목 없음)")
        link = entry_link(e)
        lines.append(f"• {title}" + (f"\n  {_slack_escape(link)}" if link else ""))
    return {"text": "\n".join(lines), "unfurl_links": False, "unfurl_media": False}


def _without_images(payload: dict[str, Any]) -> dict[str, Any] | None:
    """이미지 블록을 뺀 같은 메시지. 이미지가 없었으면 None."""
    attachments = [
        {**a, "blocks": [b for b in a["blocks"] if b["type"] != "image"]}
        for a in payload.get("attachments", [])
    ]
    return (
        None
        if attachments == payload.get("attachments", [])
        else {**payload, "attachments": attachments}
    )


def send_to_slack(
    webhook_url: str,
    payload: dict[str, Any],
    *,
    dry_run: bool,
    retries: int = _HTTP_RETRIES,
) -> None:
    if dry_run:
        for att in payload.get("attachments", []):
            for block in att.get("blocks", []):
                btype = block.get("type")
                if btype == "header":
                    print(f"\n  {block['text']['text']}")
                elif btype == "context":
                    for el in block["elements"]:
                        print(f"  {el.get('text', '')}")
                elif btype == "section":
                    print(f"  {html.unescape(block['text']['text'])}")
                elif btype == "image":
                    print(f"  🖼️ {block['image_url']}")
                elif btype == "divider":
                    print(f"  {'─' * 40}")
                elif btype == "actions":
                    for el in block["elements"]:
                        print(f"         [ {el['text']['text']} ]")
        print()
        return

    if requests is None:  # pragma: no cover
        raise RuntimeError(
            "requests 라이브러리가 설치되지 않았습니다. pip install -r requirements.txt"
        )

    # Webhook URL 자체가 비밀(경로에 토큰 포함)이므로, URL이 담길 수 있는 requests
    # 예외 메시지나 HTTPError를 그대로 올리지 않습니다. 그대로 올리면 호출자의
    # LOG.exception이 Actions 로그에 URL을 남깁니다. 원인만 남긴 예외로 바꿉니다.
    request_error = getattr(requests, "RequestException", None) or getattr(
        getattr(requests, "exceptions", None), "RequestException", None
    )
    catchable: tuple[type[BaseException], ...] = _retryable_exceptions()
    if isinstance(request_error, type) and issubclass(request_error, BaseException):
        catchable = (*catchable, request_error)
    try:
        resp = _request_with_retry(
            requests.post, webhook_url, json=payload, timeout=20, retries=retries
        )
    except catchable as e:
        raise RuntimeError(f"Slack 요청 실패: {type(e).__name__}") from None

    status = getattr(resp, "status_code", 0)
    if isinstance(status, int) and status >= 400:
        body = (getattr(resp, "text", "") or "")[:200]
        if 400 <= status < 500 and status != 429:
            raise SlackRejectedError(f"Slack HTTP {status}: {body}")
        raise RuntimeError(f"Slack HTTP {status}: {body}")


# ---------------------------------------------------------------------------
# Notion
# ---------------------------------------------------------------------------


def _normalize_notion_page_id(page_id_or_url: str) -> str:
    """
    Notion 페이지 ID를 정규화합니다.
    URL 형식: https://www.notion.so/Notice-0123456789abcdef0123456789abcdef
    -> 페이지 ID: 0123456789abcdef0123456789abcdef (하이픈 제거, 32자 hex)
    """
    s = (page_id_or_url or "").strip()
    if not s:
        return ""

    # 쿼리 파라미터(?)와 프래그먼트(#)를 제거한 뒤 정규식으로 페이지 ID를 추출합니다.
    working = s.split("?", 1)[0].split("#", 1)[0].lower()

    # 1) 하이픈이 포함된 8-4-4-4-12 UUID 형태를 우선 매칭합니다.
    #    슬러그 자체에 하이픈이 여러 개 있어도(예: My-Cool-Page-Title-<32hex>) 안전합니다.
    uuid_match = re.search(
        r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
        working,
    )
    if uuid_match:
        return uuid_match.group(1).replace("-", "")

    # 2) 하이픈 없는 32자 hex 런을 매칭합니다.
    #    예: https://www.notion.so/My-Cool-Page-Title-<32hex>
    #    앞뒤가 hex가 아닌 경계로 감싸도록 앵커링해, 33자 이상 이어지는 긴 hex 런에서
    #    앞 32자만 잘라내 잘못된 ID를 만들지 않도록 합니다(이 경우 아래로 폴백).
    hex_match = re.search(r"(?<![0-9a-f])([0-9a-f]{32})(?![0-9a-f])", working)
    if hex_match:
        return hex_match.group(1)

    # 3) 입력 전체(하이픈 제거)가 정확히 32자 hex인 경우 그대로 사용합니다.
    cleaned = working.replace("-", "")
    if len(cleaned) == 32 and all(c in "0123456789abcdef" for c in cleaned):
        return cleaned

    # 그 외의 경우 원본(공백 제거본)을 그대로 반환합니다. (에러는 호출하는 쪽에서 처리)
    return s


def send_to_notion(
    *,
    token: str,
    page_id: str,
    feed_title: str,
    items: list[Entry],
    dry_run: bool = False,
) -> None:
    """
    Notion 페이지에 새 글 목록을 블록으로 추가합니다.
    """
    if Client is None:
        raise RuntimeError(
            "notion-client 라이브러리가 설치되지 않았습니다. pip install notion-client"
        )

    if dry_run:
        print(f"[DRY-RUN] Notion 전송: {len(items)}개 글")
        return

    normalized_page_id = _normalize_notion_page_id(page_id)
    if not normalized_page_id:
        raise ValueError("Notion 페이지 ID가 비어 있습니다(NOTION_PAGE_ID)")

    # 정규화된 페이지 ID가 32자 hex가 아니면 에러
    if len(normalized_page_id) != 32 or not all(
        c in "0123456789abcdef" for c in normalized_page_id.lower()
    ):
        # 값 자체는 공개 로그에 남기지 않습니다.
        raise ValueError("Notion 페이지 ID 형식이 올바르지 않습니다(NOTION_PAGE_ID, 32자 hex)")

    client = Client(auth=token)

    # 각 글을 Notion 블록으로 추가
    blocks: list[dict[str, Any]] = []

    # 헤더 블록
    header_text = f"📰 {feed_title} 새 글 {len(items)}개"

    blocks.append(
        {
            "object": "block",
            "type": "heading_2",
            "heading_2": {"rich_text": [{"type": "text", "text": {"content": header_text}}]},
        }
    )

    # 구분선 추가
    blocks.append({"object": "block", "type": "divider", "divider": {}})

    # 각 글을 callout 블록으로 추가 (더 예쁘게 표시)
    for idx, entry in enumerate(items):
        title = entry_title(entry) or "(제목 없음)"
        link = entry_link(entry)
        pub = entry_pub(entry)

        # Slack 메시지와 같은 한국 시각으로 표시합니다(entry_published_kst 참고).
        published = entry_published_kst(entry)
        if published is not None:
            date_str = published.strftime("%Y-%m-%d %H:%M KST")
        else:
            date_str = pub[:16]
        categories = entry_categories(entry)
        excerpt = entry_excerpt(entry, _SLACK_EXCERPT_CHARS)

        # Callout 블록의 rich_text 구성
        rich_text_parts: list[dict[str, Any]] = []

        # 제목 (bold)
        rich_text_parts.append(
            {
                "type": "text",
                "text": {"content": title},
                "annotations": {"bold": True},
            }
        )

        # 게시판(카테고리)과 본문 앞부분 — Slack 메시지와 같은 정보
        if categories:
            rich_text_parts.append(
                {
                    "type": "text",
                    "text": {"content": f"\n🏷️ {', '.join(categories)}"},
                    "annotations": {"bold": False},
                }
            )
        if deadline := _deadline_not_in(entry, excerpt):
            rich_text_parts.append(
                {
                    "type": "text",
                    "text": {"content": f"\n⏰ {deadline}"},
                    "annotations": {"bold": False},
                }
            )
        if excerpt:
            rich_text_parts.append(
                {
                    "type": "text",
                    "text": {"content": f"\n{excerpt}"},
                    "annotations": {"bold": False, "color": "gray"},
                }
            )

        # 날짜가 있으면 추가
        if date_str:
            rich_text_parts.append(
                {
                    "type": "text",
                    "text": {"content": f"\n📅 {date_str}"},
                    "annotations": {"bold": False},
                }
            )

        # 링크가 있으면 별도 줄로 추가
        if link:
            rich_text_parts.append(
                {
                    "type": "text",
                    "text": {"content": "\n🔗 "},
                    "annotations": {"bold": False},
                }
            )
            rich_text_parts.append(
                {
                    "type": "text",
                    "text": {"content": "원문 보기", "link": {"url": link}},
                    "annotations": {"bold": False},
                }
            )

        # Slack과 달리 이미지 대신 링크를 답니다(이미지 블록이 거부되면 묶음 전체가 실패하므로).
        # Notion의 링크 주소는 2000자까지입니다.
        if (poster := entry_poster(entry)) and len(poster) <= 2000:
            label = "포스터(일시·장소)" if _SEMINAR_BOARD in categories else "본문 이미지"
            rich_text_parts.append({"type": "text", "text": {"content": "  ·  🖼️ "}})
            rich_text_parts.append(
                {"type": "text", "text": {"content": label, "link": {"url": poster}}}
            )

        # Callout 블록 생성 (색상: blue)
        blocks.append(
            {
                "object": "block",
                "type": "callout",
                "callout": {
                    "rich_text": rich_text_parts,
                    "icon": {"emoji": "📰"},
                    "color": "blue",
                },
            }
        )

        # 마지막 글이 아니면 구분선 추가 (선택적)
        if idx < len(items) - 1:
            blocks.append({"object": "block", "type": "divider", "divider": {}})

    # Notion API로 블록 추가 (한 번의 append 호출당 최대 100개 블록까지 가능)
    # 100개를 초과하면 순서를 유지한 채 여러 번 나눠서 append합니다.
    chunks = list(_chunked(blocks, 100))
    try:
        LOG.debug("Notion API 호출: blocks=%d개, append 호출=%d회", len(blocks), len(chunks))
        for chunk in chunks:
            client.blocks.children.append(block_id=normalized_page_id, children=chunk)
        LOG.info("Notion 전송 완료: %d개 글을 페이지에 추가했습니다.", len(items))
    except Exception as e:
        error_msg = str(e)
        LOG.error("Notion API 실패: %s", error_msg)
        # 더 자세한 에러 정보 출력
        if hasattr(e, "response") and hasattr(e.response, "text"):
            LOG.error("Notion API 응답: %s", e.response.text[:500])
        raise RuntimeError(f"Notion API 실패: {error_msg}") from None


# ---------------------------------------------------------------------------
# 전송 묶음 처리(Slack → Notion)
# ---------------------------------------------------------------------------


def _message_chunks(items: list[Entry], size: int) -> list[list[Entry]]:
    """글을 size개씩 메시지로 나누되, 포스터가 붙는 글은 메시지마다 하나만 넣습니다.

    이미지는 메시지당 하나뿐이라, 세미나 둘이 한 메시지에 들어가면 뒤 글은 일시·장소가 적힌
    포스터가 빠집니다.
    """
    chunks: list[list[Entry]] = []
    has_poster = False
    for e in items:
        poster = bool(entry_poster(e))
        if not chunks or len(chunks[-1]) >= size or (poster and has_poster):
            chunks.append([])
            has_poster = False
        chunks[-1].append(e)
        has_poster = has_poster or poster
    return chunks


def _dispatch_items(
    cfg: Config,
    feed_title: str,
    items: list[Entry],
    *,
    feed_url: str,
    site_url: str,
    summary: _RunSummary,
    on_sent: Callable[[list[Entry]], None] | None = None,
) -> None:
    """
    항목들을 max_items_per_message 단위로 나눠 Slack으로 보내고,
    이어서 Notion으로도(설정된 경우) 베스트에포트로 전송합니다.

    Notion 전송 실패는 Slack 경로를 실패시키지 않습니다(경고만 남김).
    Slack 전송이 실패하면 예외가 그대로 전파됩니다.

    전송 집계: 각 청크의 Slack 전송이 성공한 직후 그 청크 항목 수를
    summary.items_sent에 더합니다. 이렇게 하면 여러 청크 중 뒤쪽 청크에서
    Slack 전송이 실패해 예외가 전파되더라도, 이미 전달된 청크 수만큼은
    정확히 집계에 반영됩니다(부분 전송 정확도).

    `on_sent`는 각 청크의 Slack 전송이 성공한 직후 그 청크로 호출됩니다.
    호출자는 여기서 전송 이력을 기록해, 뒤쪽 청크가 실패해도 앞서 전달된
    글이 다음 실행에서 다시 전송되지 않게 합니다.
    """
    chunks = _message_chunks(items, cfg.max_items_per_message)
    for idx, chunk in enumerate(chunks, start=1):
        try:
            payload = format_slack_payload(
                feed_title,
                chunk,
                feed_url=feed_url,
                site_url=site_url,
                index=idx,
                total=len(chunks),
            )
        except Exception as e:
            # 이상한 글 하나 때문에 그 피드의 알림이 매번 막히지 않게 제목과 링크만이라도 보냅니다.
            LOG.warning("메시지를 꾸미지 못해 단순 형식으로 보냅니다: %s", e, exc_info=True)
            payload = _fallback_payload(feed_title, chunk)
        delivered = False
        if not cfg.dry_run and (plain := _without_images(payload)) is not None:
            # 이미지가 든 메시지는 재시도 없이 한 번만 보냅니다. Slack이 포스터를 느리게 받아
            # 응답이 늦으면 메시지는 이미 올라갔는데 실패로 보여, 재시도할 때마다 같은 글이 또
            # 올라가기 때문입니다. 실패하면 이미지만 빼고 평소 방식으로 보냅니다.
            try:
                send_to_slack(cfg.slack_webhook_url or "", payload, dry_run=False, retries=0)
                delivered = True
            except Exception as e:
                LOG.warning("포스터를 넣은 메시지를 보내지 못해 이미지 없이 다시 보냅니다: %s", e)
                payload = plain
        try:
            if not delivered:
                send_to_slack(cfg.slack_webhook_url or "", payload, dry_run=cfg.dry_run)
        except SlackRejectedError as e:
            # Slack이 메시지를 거부하면(형식 문제 등) 같은 내용은 매 실행 다시 거부되어,
            # 그 피드의 이후 글이 영영 전달되지 않습니다. 제목·링크만 담은 최소 메시지로
            # 한 번 더 보내고, 이것도 거부되면 실패로 처리합니다.
            LOG.warning("Slack이 메시지를 거부해 단순 형식으로 다시 보냅니다: %s", e)
            _gh_annotation("warning", f"Slack이 메시지 형식을 거부해 단순 형식으로 보냄: {e}")
            send_to_slack(
                cfg.slack_webhook_url or "",
                _fallback_payload(feed_title, chunk),
                dry_run=cfg.dry_run,
            )

        # 이 청크의 Slack 전송이 성공했으므로 즉시 집계에 반영합니다.
        # (이후 청크에서 실패해도 이미 전달된 항목 수는 보존됩니다.)
        summary.items_sent += len(chunk)
        if on_sent is not None:
            on_sent(chunk)

        # Notion 전송
        if cfg.notion_token and cfg.notion_page_id:
            # 토큰/페이지 ID는 일부라도 로그에 남기지 않습니다(Actions 로그 공개 범위).
            LOG.info("Notion 전송 시도: %d건", len(chunk))
            try:
                send_to_notion(
                    token=str(cfg.notion_token),
                    page_id=str(cfg.notion_page_id),
                    feed_title=feed_title,
                    items=chunk,
                    dry_run=cfg.dry_run,
                )
            except Exception as e:
                LOG.warning("Notion 전송 실패 (Slack은 정상 전송됨): %s", e, exc_info=True)
                # Notion은 부가 기능이라 실행이 초록으로 끝나므로, 실패를 실행 페이지에 드러냅니다.
                summary.notion_failures += 1
                _gh_annotation(
                    "warning", f"Notion 전송 실패({type(e).__name__}) — Slack은 정상 전송됨"
                )
        else:
            # 미설정은 실행 시작 때 한 번만 알립니다(예전에는 메시지마다 경고 2줄씩).
            LOG.debug("Notion 미설정 — 이 청크는 Slack으로만 보냈습니다.")


# ---------------------------------------------------------------------------
# 실행 결과 표시(GitHub Actions 요약·오류 표시)
# ---------------------------------------------------------------------------


@dataclass
class _RunSummary:
    """한 번의 run_once 실행 동안의 집계 값을 담는 가변 카운터입니다."""

    feeds_checked: int = 0
    items_sent: int = 0
    fetch_failures: int = 0
    slack_failures: int = 0
    state_recoveries: int = 0
    extra_pages: int = 0
    notion_failures: int = 0
    # 실행 결과 요약(GitHub Actions 실행 페이지)용 피드별 기록
    feed_labels: dict[str, str] = field(default_factory=dict)
    feed_sent: dict[str, int] = field(default_factory=dict)
    feed_errors: dict[str, str] = field(default_factory=dict)
    sent: list[tuple[str, str]] = field(default_factory=list)
    # 이번 실행에서 못 읽은 피드와 원인(장애 알림용). Slack 전송 실패는 포함하지 않습니다.
    unreadable: dict[str, str] = field(default_factory=dict)
    # 이전 페이지(?paged=N)를 읽다 실패한 피드
    pages_unread: set[str] = field(default_factory=set)


def _gh_annotation(level: str, message: str) -> None:
    """GitHub Actions 실행 페이지 상단에 경고/오류를 표시합니다(Actions 밖에서는 무시)."""
    if os.getenv("GITHUB_ACTIONS") != "true":
        return
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::{level}::{escaped}", flush=True)


def _md_plain(text: str) -> str:
    """피드에서 온 글자가 실행 요약에서 링크·이미지·HTML로 해석되지 않게 합니다."""
    text = html.escape(" ".join(text.split()), quote=False)
    return text.replace("[", "\\[").replace("]", "\\]")


def _md_cell(text: str) -> str:
    return _md_plain(text).replace("|", "\\|")


def _write_step_summary(lines: list[str]) -> None:
    """GITHUB_STEP_SUMMARY가 있으면 마크다운을 덧붙입니다(실패해도 실행에는 영향 없음)."""
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as e:
        LOG.warning("실행 요약을 쓰지 못했습니다: %s", e)


def _run_summary_markdown(
    cfg: Config, summary: _RunSummary, exit_code: int, history: int
) -> list[str]:
    lines = ["## 📢 GSAI 알림 실행 결과", "", "| 게시판 | 결과 |", "|---|---|"]
    for url in cfg.feed_urls:
        label = _md_cell(summary.feed_labels.get(url) or url)
        if url in summary.feed_errors:
            result = f"❌ {_md_cell(summary.feed_errors[url])}"
        elif summary.feed_sent.get(url):
            result = f"✅ {summary.feed_sent[url]}건 전송"
        else:
            result = "➖ 새 글 없음"
        lines.append(f"| {label} | {result} |")
    lines.append("")
    if summary.sent:
        lines.append(f"**보낸 글 {len(summary.sent)}건**")
        lines.append("")
        for title, link in summary.sent:
            text = _md_plain(title or "(제목 없음)")
            link = quote(link, safe=":/?#@!$&'*+,;=%~")
            lines.append(f"- [{text}]({link})" if link else f"- {text}")
        lines.append("")
    if summary.notion_failures:
        lines.append(f"⚠️ Notion 전송 실패 {summary.notion_failures}회 (Slack은 정상 전송됨)")
        lines.append("")
    if summary.state_recoveries:
        lines.append(f"ℹ️ 기준 글이 사라져 발행 시각으로 복구한 피드 {summary.state_recoveries}개")
        lines.append("")
    if summary.extra_pages:
        lines.append(
            f"ℹ️ 최신 10개 밖으로 밀려난 글을 찾으려고 이전 페이지를 {summary.extra_pages}번 더 읽음"
        )
        lines.append("")
    lines.append(f"종료 코드 `{exit_code}` · 전송 이력 {history}건")
    return lines


# ---------------------------------------------------------------------------
# 피드별 처리와 실행
# ---------------------------------------------------------------------------


def _feed_state_record(newest_id: str | None, entries: list[Entry]) -> dict[str, Any]:
    """피드 상태 레코드를 만듭니다(기준 글 id + 최신 발행 시각)."""
    record: dict[str, Any] = {"last_id": newest_id, "updated_at": _now_iso()}
    newest_published = _newest_published_iso(entries)
    if newest_published:
        record["last_published"] = newest_published
    return record


def _feed_state_changed(current: Mapping[str, Any], desired: Mapping[str, Any]) -> bool:
    """updated_at을 뺀 실질 필드가 달라졌는지 확인합니다.

    변화가 없는데도 updated_at만 갱신하면 state.json이 매 실행 바뀌어
    의미 없는 커밋이 쌓이므로, 기록 전에 이 검사를 통과해야 합니다.
    """
    return any(current.get(key) != desired.get(key) for key in ("last_id", "last_published"))


# 기준 글이 피드 첫 페이지(최신 10개)에 없을 때 더 읽을 이전 페이지 수(기본 3 → 최대 40개).
_FEED_EXTRA_PAGES = max(0, _parse_int(os.getenv("FEED_EXTRA_PAGES"), 3))


def _paged_url(feed_url: str, page: int) -> str:
    """WordPress 피드의 n번째 페이지 주소(?paged=n). 기존 쿼리는 유지합니다."""
    parts = urlsplit(feed_url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "paged"]
    query.append(("paged", str(page)))
    return urlunsplit(parts._replace(query=urlencode(query)))


def _extend_with_older_pages(
    cfg: Config,
    feed_url: str,
    entries: list[Entry],
    last_seen_id: str,
    last_published: str | None,
    summary: _RunSummary,
) -> list[Entry]:
    """기준 글이 첫 페이지에 없을 때 이전 페이지를 이어 읽습니다.

    실행 간격(GitHub 예약은 실측 최대 26시간)에 한 피드에 10개 넘게 올라오면 기준 글과 그 사이
    글들이 첫 페이지 밖으로 밀려나, 첫 페이지만 보면 밀려난 글을 영영 놓칩니다.
    기준 글을 찾거나, 지난 실행의 최신 발행 시각보다 오래된 글까지 읽으면 멈춥니다.
    (기준 글이 삭제되었을 뿐이면 첫 페이지가 이미 그 시각을 넘으므로 추가 요청이 없습니다.)
    이전 페이지를 못 가져오면 지금까지 읽은 것으로 진행하되, 호출자가 기준점을 옮기지 않아
    다음 실행에서 다시 읽습니다.
    """
    cutoff = _parse_iso_utc(last_published)
    combined = list(entries)
    seen = {entry_uid(e) for e in combined}
    for page in range(2, 2 + _FEED_EXTRA_PAGES):
        oldest = entry_published_dt(combined[-1]) if combined else None
        if cutoff is not None and oldest is not None and oldest <= cutoff:
            break
        try:
            parsed = fetch_feed(_paged_url(feed_url, page), verify_ssl=cfg.verify_ssl)
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status == 404 or "항목이 없습니다" in str(e):
                # WordPress는 마지막 페이지 다음을 404(또는 빈 피드)로 답합니다. 정상 종료입니다.
                LOG.info("이전 페이지 %d가 없어 여기까지 읽었습니다: %s", page, feed_url)
            else:
                LOG.warning("이전 페이지 %d를 가져오지 못했습니다(%s): %s", page, feed_url, e)
                summary.pages_unread.add(feed_url)
            break
        older = [e for e in (parsed.entries or []) if entry_uid(e) not in seen]
        if not older:
            break
        summary.extra_pages += 1
        combined.extend(older)
        seen.update(entry_uid(e) for e in older)
        LOG.info("기준 글이 첫 페이지에 없어 %d페이지를 더 읽었습니다: %s", page, feed_url)
        if any(_is_bookmark(e, last_seen_id) for e in older):
            break
    return combined


def _process_feed(
    cfg: Config,
    feed_url: str,
    feeds: dict[str, Any],
    sent_ids: set[str],
    sent_articles: dict[str, str],
    summary: _RunSummary,
) -> int:
    """
    한 피드를 처리하고 이 피드의 종료 코드 기여분을 반환합니다.
    0 성공, 2 가져오기 실패, 3 Slack 전송 실패.

    전송한 항목 수는 summary.items_sent 에 누적됩니다.
    """
    LOG.info("피드 확인: %s", feed_url)

    def mark_sent(chunk: list[Entry]) -> None:
        # Slack 전송이 성공한 청크를 즉시 이력에 남깁니다(부분 실패 시 재전송 방지).
        _mark_entries_sent(chunk, sent_ids, sent_articles)
        summary.feed_sent[feed_url] = summary.feed_sent.get(feed_url, 0) + len(chunk)
        summary.sent.extend((entry_title(e), entry_link(e)) for e in chunk)

    def slack_failed(feed_title: str, e: Exception) -> int:
        LOG.exception("Slack 전송 실패: %s (%s)", feed_title, e)
        summary.feed_errors[feed_url] = f"Slack 전송 실패: {e}"
        _gh_annotation("error", f"Slack 전송 실패 [{feed_title}]: {e}")
        return 3

    try:
        parsed = fetch_feed(feed_url, verify_ssl=cfg.verify_ssl)
    except Exception as e:
        LOG.exception("피드 가져오기 실패: %s (%s)", feed_url, e)
        summary.feed_errors[feed_url] = f"가져오기 실패: {e}"
        summary.unreadable[feed_url] = _outage_cause(e)
        _gh_annotation("error", f"피드 가져오기 실패 [{feed_url}]: {e}")
        return 2

    feed_title = _clean_feed_title(parsed.feed.get("title") or feed_url)
    summary.feed_labels[feed_url] = feed_title
    site_url = (parsed.feed.get("link") or "").strip()
    entries = list(parsed.entries or [])

    feed_state = feeds.get(feed_url) or {}
    last_seen_id = feed_state.get("last_id")
    last_published = feed_state.get("last_published")

    # 첫 실행: 기준점만 찍거나, 옵션으로 최신 N개를 보냅니다.
    if last_seen_id is None:
        initial_items: list[Entry] = []
        if entries and cfg.initial_notify_count > 0:
            initial_items = [
                e
                for e in reversed(entries[: cfg.initial_notify_count])
                if not _entry_already_sent(e, sent_ids, sent_articles)
            ]
            try:
                _dispatch_items(
                    cfg,
                    feed_title,
                    initial_items,
                    feed_url=feed_url,
                    site_url=site_url,
                    summary=summary,
                    on_sent=mark_sent,
                )
            except Exception as e:
                return slack_failed(feed_title, e)

        _mark_entries_sent(initial_items, sent_ids, sent_articles)
        newest_id = entry_uid(entries[0]) if entries else None
        feeds[feed_url] = _feed_state_record(newest_id, entries)
        LOG.info("첫 실행 기준점 저장: %s", newest_id)
        return 0

    first_page = entries
    if not any(_is_bookmark(e, last_seen_id) for e in entries):
        entries = _extend_with_older_pages(
            cfg, feed_url, entries, last_seen_id, last_published, summary
        )

    bookmark_seen = any(_is_bookmark(e, last_seen_id) for e in entries)
    # 이전 페이지를 읽다 실패해 기준 글까지 닿지 못했으면 기준점을 그대로 둡니다. 다음 실행이 다시
    # 읽고, 이번에 보낸 글은 전송 이력이 걸러 줍니다. 옮기면 못 읽은 글을 영영 놓칩니다.
    keep_bookmark = feed_url in summary.pages_unread and not bookmark_seen

    new_entries, newest_id, found = compute_new_entries(entries, last_seen_id, last_published)
    if found and new_entries and not bookmark_seen and not keep_bookmark:
        # 기준 글이 사라졌지만 발행 시각으로 복구된 경우입니다.
        summary.state_recoveries += 1
    # 다른 피드 또는 이전 실행에서 이미 보낸 글 제거 (uid+link 이중 검사)
    new_entries = [e for e in new_entries if not _entry_already_sent(e, sent_ids, sent_articles)]

    if not found:
        LOG.warning(
            "상태 불일치: 마지막 ID가 피드에 없습니다. last_id=%s, feed=%s",
            last_seen_id,
            feed_url,
        )
        items: list[Entry] = []
        if cfg.on_state_miss == "send" and first_page:
            # 첫 페이지(최신 10개)를 새 글로 간주(다른 피드에서 보낸 건 제외). 이전 페이지까지
            # 보내면 기준 글을 못 찾은 것만으로 최대 40개의 옛 글이 한꺼번에 나갑니다.
            items = [
                e
                for e in reversed(first_page)
                if not _entry_already_sent(e, sent_ids, sent_articles)
            ]
            try:
                _dispatch_items(
                    cfg,
                    feed_title,
                    items,
                    feed_url=feed_url,
                    site_url=site_url,
                    summary=summary,
                    on_sent=mark_sent,
                )
            except Exception as e:
                return slack_failed(feed_title, e)

        _mark_entries_sent(items, sent_ids, sent_articles)
        # 어쨌든 최신 기준점으로 재설정(다음 실행부터 정상 동작)
        if not keep_bookmark:
            feeds[feed_url] = _feed_state_record(newest_id, entries)
        return 0

    if not new_entries:
        LOG.info("새 글 없음: %s", feed_title)
        # 중복 필터링으로 비워진 경우에는 기준점을 전진시켜야 다음 실행에서
        # 같은 글을 다시 보내지 않습니다. 반대로 실제 변화가 없으면 기록하지
        # 않습니다(매 실행 state.json이 바뀌어 불필요한 커밋이 쌓이므로).
        desired = _feed_state_record(newest_id, entries)
        # 기준 글이 사라지고 더 새로운 글도 없으면(잠시 비공개, 낡은 캐시) 그대로 둡니다. 옛 글로
        # 되돌리면 그 글이 다시 나타났을 때 새 글로 오인하고, state.json도 오락가락합니다.
        seen_until = _parse_iso_utc(last_published)
        now_until = _parse_iso_utc(desired.get("last_published"))
        went_back = (
            not bookmark_seen
            and seen_until is not None
            and now_until is not None
            and now_until <= seen_until
        )
        if (
            newest_id
            and not keep_bookmark
            and not went_back
            and _feed_state_changed(feed_state, desired)
        ):
            feeds[feed_url] = desired
        return 0

    # 새 글이 있으면, Slack 전송 성공 후 상태를 업데이트합니다(누락 방지).
    try:
        _dispatch_items(
            cfg,
            feed_title,
            new_entries,
            feed_url=feed_url,
            site_url=site_url,
            summary=summary,
            on_sent=mark_sent,
        )
    except Exception as e:
        return slack_failed(feed_title, e)

    _mark_entries_sent(new_entries, sent_ids, sent_articles)
    if keep_bookmark:
        LOG.info("이전 페이지를 못 읽어 기준점을 옮기지 않습니다: %s", feed_url)
        return 0
    feeds[feed_url] = _feed_state_record(newest_id, entries)
    LOG.info("상태 업데이트: %s -> %s", last_seen_id, newest_id)
    return 0


# 이 시간 넘게 계속 못 읽어야 Slack으로 알립니다. 몇 시간짜리 짧은 장애는 저절로 풀립니다.
_OUTAGE_ALERT_AFTER = timedelta(hours=12)


def _outage_cause(e: Exception) -> str:
    if "WAF" in str(e):
        return "학교 방화벽 차단"
    if getattr(getattr(e, "response", None), "status_code", None) == 404:
        return "주소 없음(404)"
    return "사이트 장애 또는 연결 실패"


def _is_main_feed(feed_url: str) -> bool:
    """모든 게시판의 글이 함께 올라오는 전체 피드(https://…/feed/)인지."""
    return urlsplit(feed_url).path.strip("/") == "feed"


def _send_notice(cfg: Config, lines: list[str]) -> bool:
    """새 글이 아닌 운영 안내를 보냅니다. 실패해도 실행 결과에 영향을 주지 않습니다."""
    text = "\n".join(lines)
    if cfg.dry_run:
        print(f"\n{text}\n")
        return True
    payload = {"text": text, "unfurl_links": False, "unfurl_media": False}
    try:
        send_to_slack(cfg.slack_webhook_url or "", payload, dry_run=False)
    except Exception as e:
        LOG.warning("장애 안내를 보내지 못했습니다(다음 실행에서 다시 시도): %s", e)
        return False
    return True


def _report_outages(cfg: Config, state: dict[str, Any], summary: _RunSummary) -> None:
    """오래 못 읽는 피드를 Slack에 한 번 알리고, 다시 읽히면 한 번 알립니다.

    조용한 것이 "새 글 없음"인지 고장인지 Slack만 봐서는 알 수 없기 때문입니다. 기록은 첫
    실패, 알림, 복구 때만 바뀌므로 장애가 길어져도 커밋이 쌓이지 않습니다.
    """
    now = datetime.now(timezone.utc)
    titles = state.get("feed_titles")
    titles = {**(titles if isinstance(titles, dict) else {}), **summary.feed_labels}
    state["feed_titles"] = {u: titles[u] for u in cfg.feed_urls if u in titles}

    def name(url: str) -> str:
        return _slack_escape(str(titles.get(url) or url))

    saved = state.get("feed_failures")
    records: dict[str, dict[str, Any]] = {}
    due: list[tuple[str, datetime]] = []
    recovered: dict[str, dict[str, Any]] = {}
    for url in cfg.feed_urls:
        old = saved.get(url) if isinstance(saved, dict) else None
        since = _parse_iso_utc(old.get("since")) if isinstance(old, dict) else None
        alerted = isinstance(old, dict) and since is not None and old.get("alerted") is True
        if url in summary.unreadable:
            since = since or now
            records[url] = {"since": since.isoformat(), "alerted": alerted}
            if not alerted and now - since >= _OUTAGE_ALERT_AFTER:
                due.append((url, since))
        elif alerted and isinstance(old, dict):
            recovered[url] = old

    if due:
        lines = ["⚠️ *GSAI 알림 봇: 게시판을 읽지 못하고 있습니다*"]
        details = {
            url: f"{summary.unreadable[url]}, {since.astimezone(_KST):%m/%d %H:%M}부터"
            for url, since in due
        }
        if len(details) == len(set(cfg.feed_urls)) > 1 and len(set(details.values())) == 1:
            # 사이트 전체가 막히면 같은 줄이 피드 수만큼 되풀이되므로 한 줄로 줄입니다.
            lines.append(f"• 모든 게시판 — {next(iter(details.values()))}")
        else:
            lines.extend(f"• {name(url)} — {detail}" for url, detail in details.items())
        if any(_is_main_feed(u) and u not in summary.unreadable for u in cfg.feed_urls):
            lines.append(
                "새 글은 전체 피드로 계속 알립니다. 이 게시판의 주소가 바뀌었는지 확인해 주세요."
            )
        else:
            lines.append(
                "그동안 새 글 알림이 오지 않을 수 있으니 급한 공지는 홈페이지에서 확인하세요. "
                "계속 다시 시도하며, 복구되면 알려 드립니다."
            )
        server, repo, run = (
            os.getenv(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
        )
        if server and repo and run:
            lines.append(f"<{server}/{repo}/actions/runs/{run}|실행 기록 보기>")
        if _send_notice(cfg, lines):
            for url, _since in due:
                records[url]["alerted"] = True

    if recovered:
        everything = len(recovered) == len(set(cfg.feed_urls)) > 1
        names = "모든 게시판" if everything else ", ".join(name(u) for u in recovered)
        if not _send_notice(cfg, [f"✅ GSAI 알림 봇: 다시 정상적으로 읽고 있습니다 — {names}"]):
            records.update(recovered)

    if records:
        state["feed_failures"] = records
    else:
        state.pop("feed_failures", None)


def run_once(cfg: Config) -> int:
    now = _now_kst()
    if cfg.quiet_hours is not None and _in_quiet_hours(now.hour, cfg.quiet_hours):
        # 피드도 상태도 건드리지 않습니다. 이 시간대에 올라온 글은 다음 실행에서 보냅니다.
        start, end = cfg.quiet_hours
        LOG.info(
            "조용한 시간(%02d:00~%02d:00 KST)이라 건너뜁니다. 현재 %s",
            start,
            end,
            now.strftime("%H:%M KST"),
        )
        _write_step_summary(
            [
                "## 📢 GSAI 알림 실행 결과",
                "",
                f"🌙 조용한 시간({start:02d}:00~{end:02d}:00 KST)이라 건너뛰었습니다. "
                f"현재 {now.strftime('%H:%M KST')}",
            ]
        )
        return 0

    try:
        state = load_state(cfg.state_file, strict=True)
    except StateFileError as e:
        # 아무것도 보내지 않고, 파일도 건드리지 않은 채 실패합니다.
        LOG.error("%s — git 기록에서 이전 state.json을 복구하세요. 전송을 중단합니다.", e)
        _gh_annotation("error", f"state.json 손상: {e}")
        _write_step_summary(
            [
                "## 📢 GSAI 알림 실행 결과",
                "",
                f"❌ state.json 손상 — 아무것도 보내지 않았습니다: {_md_cell(str(e))}",
            ]
        )
        return 4
    if not cfg.dry_run:
        try:
            _check_state_writable(cfg.state_file)
        except OSError as e:
            # 보낸 기록을 남길 수 없으면 같은 글을 매 실행 다시 보내게 되므로 보내기 전에 멈춥니다.
            LOG.error("상태 파일을 쓸 수 없어 전송을 중단합니다(%s): %s", cfg.state_file, e)
            _gh_annotation("error", f"상태 파일을 쓸 수 없음: {e}")
            return 4
    feeds: dict[str, Any] = state.setdefault("feeds", {})

    # 영구 전송 이력: 이전 실행에서 보낸 글도 중복 방지 (uid+link 모두 기록)
    raw_history = state.get("sent_articles")
    sent_articles: dict[str, str] = _prune_sent_articles(
        raw_history if isinstance(raw_history, dict) else {}
    )
    # 같은 dict 객체를 state에 걸어 두어, 전송 직후 기록된 이력이 저장에 바로 반영되게 합니다.
    state["sent_articles"] = sent_articles

    # 바뀐 것이 있을 때만 씁니다. 400일 지난 이력 정리처럼 동작에 영향 없는 변화만으로
    # state.json이 바뀌면 의미 없는 커밋이 생기므로, 그런 정리는 다음 실제 변화 때 함께
    # 반영됩니다(남아 있는 오래된 항목은 읽을 때 걸러지므로 무해합니다). 반면 이력이
    # 없거나 형식이 깨진 경우의 정리는 실제 변화로 보고 씁니다. 파일이 없으면 항상 만듭니다.
    baseline = _state_fingerprint(
        {**state, "sent_articles": sent_articles if isinstance(raw_history, dict) else raw_history}
    )

    def persist() -> None:
        if cfg.dry_run:  # 연습 실행이 새 글을 '보낸 글'로 기록하면 실제 실행에서 빠집니다.
            return
        if not cfg.state_file.exists() or _state_fingerprint(state) != baseline:
            save_state(cfg.state_file, state)

    if not (cfg.notion_token and cfg.notion_page_id):
        LOG.info("Notion 미설정(NOTION_TOKEN/NOTION_PAGE_ID) — Slack으로만 보냅니다.")

    overall_exit = 0
    sent_ids: set[str] = set()  # 피드 간 중복 알림 방지 (uid + link)
    summary = _RunSummary()

    # 피드마다 저장합니다. 실행이 중간에 끊겨도(취소, 러너 종료, 예외) 그때까지
    # Slack에 보낸 글은 기록이 남아 다음 실행에서 다시 보내지 않습니다.
    try:
        for feed_url in cfg.feed_urls:
            summary.feeds_checked += 1
            exit_code = _process_feed(cfg, feed_url, feeds, sent_ids, sent_articles, summary)
            if exit_code == 2:
                summary.fetch_failures += 1
            elif exit_code == 3:
                summary.slack_failures += 1
            if exit_code:
                overall_exit = exit_code
            persist()
        try:
            _report_outages(cfg, state, summary)
        except Exception as e:  # 부가 기능이므로 알림 자체의 결과를 바꾸지 않습니다.
            LOG.exception("장애 안내 처리 실패: %s", e)
    finally:
        persist()

    LOG.info(
        "run summary: feeds=%d items_sent=%d fetch_failures=%d slack_failures=%d "
        "state_recoveries=%d sent_history=%d exit=%d",
        summary.feeds_checked,
        summary.items_sent,
        summary.fetch_failures,
        summary.slack_failures,
        summary.state_recoveries,
        len(sent_articles),
        overall_exit,
    )
    _write_step_summary(_run_summary_markdown(cfg, summary, overall_exit, len(sent_articles)))
    return overall_exit


class _OneLineFormatter(logging.Formatter):
    """피드에서 온 줄바꿈이 `::error::` 같은 Actions 명령 줄을 만들지 못하게 합니다."""

    def format(self, record: logging.LogRecord) -> str:
        return super().format(record).replace("\r", " ").replace("\n", "\n| ")


def main() -> int:
    handler = logging.StreamHandler()
    handler.setFormatter(_OneLineFormatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    level = logging.getLevelName((os.getenv("LOG_LEVEL") or "INFO").strip().upper())
    logging.basicConfig(level=level if isinstance(level, int) else logging.INFO, handlers=[handler])
    # HTTP 라이브러리는 요청 주소를 로그에 적습니다. 주소에 Notion 페이지 ID(httpx, INFO)와
    # Slack webhook 경로(urllib3, DEBUG)가 들어 있으므로 LOG_LEVEL과 무관하게 경고부터만 남깁니다.
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        cfg = load_config()
    except Exception as e:
        print(f"[config error] {e}", file=sys.stderr)
        # 시크릿 누락 같은 설정 오류는 실행 페이지에서 바로 보이게 합니다.
        _gh_annotation("error", f"설정 오류: {e}")
        _write_step_summary(["## 📢 GSAI 알림 실행 결과", "", f"❌ 설정 오류: {_md_cell(str(e))}"])
        return 1
    return run_once(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
