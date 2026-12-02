"""GitHub Actions 실행 페이지 요약(Job Summary)과 경고/오류 표시(annotation) 테스트.

Notion 실패는 실행을 실패시키지 않아(초록) 로그를 열지 않으면 알 수 없었고, 어떤 글이
나갔는지·어느 피드가 실패했는지도 로그를 뒤져야 했습니다.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

import gsai_notifier as gn


class _Parsed:
    def __init__(self, entries, title="장학/국제 Archives - 협동과정 인공지능 전공"):
        self.feed = {"title": title, "link": "https://example.com"}
        self.entries = entries


def _cfg(state_file: Path, feed_urls, **kw) -> gn.Config:
    params = dict(
        slack_webhook_url="https://hooks.slack.com/x",
        feed_urls=feed_urls,
        state_file=state_file,
        initial_notify_count=0,
        max_items_per_message=10,
        on_state_miss="skip",
        verify_ssl=True,
        dry_run=True,
        notion_token=None,
        notion_page_id=None,
    )
    params.update(kw)
    return gn.Config(**params)


@pytest.fixture
def actions_env(tmp_path, monkeypatch):
    summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    return summary


@pytest.fixture
def two_feeds(tmp_path, monkeypatch):
    """feed.a: 새 글 1건, feed.b: 가져오기 실패."""
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "version": 1,
                "feeds": {
                    "https://feed.a/": {"last_id": "old"},
                    "https://feed.b/": {"last_id": "x"},
                },
            }
        ),
        encoding="utf-8",
    )

    def fake_fetch(url, *, verify_ssl):
        if url == "https://feed.b/":
            raise RuntimeError("방화벽(WAF)에 차단되었습니다")
        return _Parsed(
            [
                {"id": "n", "link": "https://x/18700/", "title": "장학금 | 안내 [필독]"},
                {"id": "old"},
            ]
        )

    monkeypatch.setattr(gn, "fetch_feed", fake_fetch)
    monkeypatch.setattr(gn, "send_to_slack", lambda *a, **k: None)
    monkeypatch.setattr(gn, "send_to_notion", lambda **k: None)
    return state_file


def test_summary_table_and_sent_list(actions_env, two_feeds, capsys):
    cfg = _cfg(two_feeds, ["https://feed.a/", "https://feed.b/"])
    assert gn.run_once(cfg) == 2

    md = actions_env.read_text(encoding="utf-8")
    assert "## 📢 GSAI 알림 실행 결과" in md
    assert "| 장학/국제 | ✅ 1건 전송 |" in md
    assert "| https://feed.b/ | ❌ 가져오기 실패: 방화벽(WAF)에 차단되었습니다 |" in md
    # 표·링크를 깨는 문자는 이스케이프합니다.
    assert "- [장학금 | 안내 \\[필독\\]](https://x/18700/)" in md
    assert "종료 코드 `2`" in md

    out = capsys.readouterr().out
    assert "::error::피드 가져오기 실패 [https://feed.b/]: 방화벽(WAF)에 차단되었습니다" in out


def test_no_new_posts_row(actions_env, tmp_path, monkeypatch):
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps({"version": 1, "feeds": {"https://feed.a/": {"last_id": "old"}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gn, "fetch_feed", lambda url, *, verify_ssl: _Parsed([{"id": "old"}]))
    assert gn.run_once(_cfg(state_file, ["https://feed.a/"])) == 0
    md = actions_env.read_text(encoding="utf-8")
    assert "| 장학/국제 | ➖ 새 글 없음 |" in md
    assert "보낸 글" not in md


def test_notion_failure_is_visible_but_run_stays_green(actions_env, two_feeds, monkeypatch, capsys):
    def boom(**_k):
        raise RuntimeError("API token is invalid")

    monkeypatch.setattr(gn, "send_to_notion", boom)
    cfg = _cfg(two_feeds, ["https://feed.a/"], notion_token="t", notion_page_id="p")
    assert gn.run_once(cfg) == 0

    out = capsys.readouterr().out
    assert "::warning::Notion 전송 실패(RuntimeError) — Slack은 정상 전송됨" in out
    assert "Notion 전송 실패 1회" in actions_env.read_text(encoding="utf-8")


def test_slack_failure_annotation(actions_env, two_feeds, monkeypatch, capsys):
    def boom(*_a, **_k):
        raise RuntimeError("Slack HTTP 404: no_service")

    monkeypatch.setattr(gn, "send_to_slack", boom)
    assert gn.run_once(_cfg(two_feeds, ["https://feed.a/"])) == 3
    assert (
        "::error::Slack 전송 실패 [장학/국제]: Slack HTTP 404: no_service"
        in capsys.readouterr().out
    )
    assert "❌ Slack 전송 실패: Slack HTTP 404: no_service" in actions_env.read_text(
        encoding="utf-8"
    )


def test_quiet_hours_summary(actions_env, tmp_path, monkeypatch):
    monkeypatch.setattr(gn, "_now_kst", lambda: datetime(2026, 12, 2, 3, 5, tzinfo=gn._KST))
    cfg = _cfg(tmp_path / "state.json", ["https://feed.a/"], quiet_hours=(22, 8))
    assert gn.run_once(cfg) == 0
    assert "🌙 조용한 시간(22:00~08:00 KST)이라 건너뛰었습니다" in actions_env.read_text(
        encoding="utf-8"
    )


def test_corrupt_state_summary_and_error_on_stdout(actions_env, tmp_path, capsys):
    state_file = tmp_path / "state.json"
    state_file.write_text("{broken", encoding="utf-8")
    assert gn.run_once(_cfg(state_file, ["https://feed.a/"])) == 4
    assert "::error::state.json 손상" in capsys.readouterr().out
    assert "❌ state.json 손상" in actions_env.read_text(encoding="utf-8")


def test_outside_actions_nothing_is_written(two_feeds, monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert gn.run_once(_cfg(two_feeds, ["https://feed.a/", "https://feed.b/"])) == 2
    assert "::" not in capsys.readouterr().out


def test_annotation_escapes_newlines_and_percent(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    gn._gh_annotation("warning", "50% 실패\n둘째 줄")
    assert capsys.readouterr().out == "::warning::50%25 실패%0A둘째 줄\n"


def test_summary_write_failure_does_not_break_run(two_feeds, monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "no-such-dir" / "s.md"))
    assert gn.run_once(_cfg(two_feeds, ["https://feed.a/"])) == 0
