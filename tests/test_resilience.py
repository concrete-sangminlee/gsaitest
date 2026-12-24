"""비정상 피드·환경에서도 글이 빠지거나 반복되지 않는지 검증합니다."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import FakeParsed, install_feeds, make_config, read_state

import gsai_notifier as gn

FEED = "https://feed.a/"


def _entry(num: int, day: int) -> dict:
    return {
        "id": f"g{num}",
        "link": f"https://gsai.snu.ac.kr/{num}/",
        "title": f"글 {num}",
        "published_parsed": (2026, 11, day, 0, 0, 0, 0, 0, 0),
    }


@pytest.fixture
def bot(tmp_path, monkeypatch):
    """글 5개짜리 피드에서 기준점을 잡아 둔 봇. pages를 바꿔 가며 run()합니다."""
    posts = {n: _entry(n, n) for n in range(1, 30)}
    env = SimpleNamespace(
        sent=[],
        pages={FEED: FakeParsed([posts[n] for n in (5, 4, 3, 2, 1)])},
        posts=posts,
        state=tmp_path / "state.json",
    )
    monkeypatch.setattr(gn, "send_to_slack", lambda _u, p, **_k: env.sent.append(p["text"]))

    def run(**overrides) -> int:
        install_feeds(monkeypatch, env.pages)
        return gn.run_once(make_config(env.state, **overrides))

    env.run = run
    assert run() == 0
    return env


def test_latest_post_hidden_then_restored_is_not_resent(bot):
    """기록이 남아 있지 않은 옛 글이라도 잠시 비공개였다 돌아온 것을 새 글로 보내지 않습니다."""
    before = bot.state.read_bytes()
    full = bot.pages[FEED]
    bot.pages[FEED] = FakeParsed(full.entries[1:])
    assert bot.run() == 0
    bot.pages[FEED] = full
    assert bot.run() == 0
    assert bot.sent == []
    assert bot.state.read_bytes() == before


def test_new_post_after_latest_was_deleted_is_sent(bot):
    p = bot.posts
    bot.pages[FEED] = FakeParsed([p[4], p[3], p[2]])
    assert bot.run() == 0
    bot.pages[FEED] = FakeParsed([p[6], p[4], p[3]])
    assert bot.run() == 0
    assert bot.sent == ["📢 글 6"]


def test_failed_older_page_is_read_again_next_run(bot):
    p = bot.posts
    page2 = f"{FEED}?paged=2"
    bot.pages = {FEED: FakeParsed([p[9], p[8]]), page2: RuntimeError("HTTP 503")}
    assert bot.run() == 0
    assert len(bot.sent) == 1
    bot.pages[page2] = FakeParsed([p[7], p[6], p[5]])
    assert bot.run() == 0
    assert len(bot.sent) == 2
    assert "글 6" in bot.sent[1]
    assert bot.run() == 0
    assert len(bot.sent) == 2
    assert read_state(bot.state)["feeds"][FEED]["last_id"].endswith("/9/")


def test_dry_run_does_not_consume_new_posts(bot):
    before = bot.state.read_bytes()
    bot.pages[FEED] = FakeParsed([bot.posts[6], bot.posts[5]])
    assert bot.run(dry_run=True) == 0
    assert bot.state.read_bytes() == before
    bot.sent.clear()
    assert bot.run() == 0
    assert bot.sent == ["📢 글 6"]


def test_dry_run_never_calls_slack_or_notion(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(gn.requests, "post", lambda *a, **k: calls.append("slack"))
    monkeypatch.setattr(gn, "Client", lambda **k: calls.append("notion"))
    post = _entry(2, 2) | {
        "tags": [{"term": "세미나 게시판"}],
        "content": [{"value": '<img src="/wp-content/uploads/a.jpg">'}],
    }
    assert gn.entry_poster(post)
    cfg = make_config(tmp_path / "s", dry_run=True, notion_token="t", notion_page_id="0" * 32)
    gn._dispatch_items(cfg, "T", [post], feed_url="f", site_url="", summary=gn._RunSummary())
    assert calls == []


def test_unwritable_state_stops_before_sending(bot, monkeypatch):
    """보낸 기록을 남길 수 없으면 같은 글을 매 실행 다시 보내게 됩니다."""

    def denied(_path):
        raise PermissionError("denied")

    monkeypatch.setattr(gn, "_check_state_writable", denied)
    bot.pages[FEED] = FakeParsed([bot.posts[6], bot.posts[5]])
    assert bot.run() == 4
    assert bot.sent == []


def test_check_state_writable_leaves_nothing_behind(tmp_path):
    gn._check_state_writable(tmp_path / "sub" / "state.json")
    assert list((tmp_path / "sub").iterdir()) == []
    (tmp_path / "file").write_text("")
    with pytest.raises(OSError):
        gn._check_state_writable(tmp_path / "file" / "state.json")


def test_post_that_breaks_formatting_is_sent_in_simple_form(bot, monkeypatch):
    def boom(*_a, **_k):
        raise OverflowError("date value out of range")

    monkeypatch.setattr(gn, "format_slack_payload", boom)
    bot.pages[FEED] = FakeParsed([bot.posts[6], bot.posts[5]])
    assert bot.run() == 0
    assert len(bot.sent) == 1 and "글 6" in bot.sent[0]


# --- 피드 응답 ---

RSS = (
    '<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>게시판</title>'
    "<item><title>새 글</title><link>https://gsai.snu.ac.kr/2/</link></item>"
    "<item><title>옛 글</title><link>https://gsai.snu.ac.kr/1/</link></item></channel></rss>"
).encode()


def _fetch(monkeypatch, body: bytes):
    pytest.importorskip("feedparser")
    resp = SimpleNamespace(status_code=200, content=body, raise_for_status=lambda: None)
    monkeypatch.setattr(gn.requests, "get", lambda *a, **k: resp)
    return gn.fetch_feed("https://x/feed/", verify_ssl=True)


def test_one_invalid_byte_does_not_garble_other_titles(monkeypatch):
    parsed = _fetch(monkeypatch, RSS.replace("옛 글".encode(), b"\xff"))
    assert parsed.feed.title == "게시판"
    assert parsed.entries[0].title == "새 글"


def test_truncated_response_is_a_failure(monkeypatch):
    assert len(_fetch(monkeypatch, RSS).entries) == 2
    with pytest.raises(RuntimeError, match="끊겼습니다"):
        _fetch(monkeypatch, RSS[: RSS.index(b"</link>") + 7])


def test_minor_xml_error_in_complete_feed_is_accepted(monkeypatch):
    parsed = _fetch(monkeypatch, RSS.replace("옛 글".encode(), b"a\x08b"))
    assert parsed.entries[0].title == "새 글"


def test_fetch_feed_request_contract(monkeypatch):
    seen: dict = {}

    def fake_get(url, **kwargs):
        seen.update(kwargs, url=url)
        return SimpleNamespace(
            status_code=200, content=RSS, raise_for_status=lambda: seen.update(checked=True)
        )

    pytest.importorskip("feedparser")
    monkeypatch.setattr(gn.requests, "get", fake_get)
    gn.fetch_feed("https://x/feed/", verify_ssl=False)
    assert seen["headers"]["User-Agent"] == gn._USER_AGENT
    assert gn._USER_AGENT.startswith("Mozilla/5.0")
    assert 0 < seen["timeout"] <= 60
    assert seen["verify"] is False
    assert seen["checked"]


# --- 로그·실행 요약에 섞이는 피드 글자 ---


def test_untitled_post_does_not_let_feed_title_mention_everyone():
    payload = gn.format_slack_payload(
        "<!channel>", [{"link": "https://x/1/"}], feed_url="f", site_url="", index=1, total=1
    )
    assert "<!channel>" not in payload["text"]


def test_log_lines_cannot_start_with_an_actions_command():
    record = logging.LogRecord("x", logging.INFO, "", 0, "a\n::error::b\r\n::c", None, None)
    lines = gn._OneLineFormatter("%(message)s").format(record).splitlines()
    assert lines[0] == "a" + "" and not any(line.startswith("::") for line in lines)


def test_run_summary_shows_feed_text_literally(tmp_path):
    summary = gn._RunSummary(
        feed_labels={FEED: "[a](http://evil) <img src=x>|"},
        sent=[("<b>[t]</b>", "https://x/1) [b](http://evil")],
    )
    text = "\n".join(gn._run_summary_markdown(make_config(tmp_path / "s"), summary, 0, 0))
    assert "\\[a\\](http://evil) &lt;img src=x&gt;\\|" in text
    assert "&lt;b&gt;\\[t\\]&lt;/b&gt;" in text
    assert "[b](http://evil" not in text


# --- 설정 ---


@pytest.mark.parametrize("value", ["", "verbose", "10", "debug"])
def test_any_log_level_value_starts(monkeypatch, value):
    monkeypatch.setenv("LOG_LEVEL", value)
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setattr(gn, "run_once", lambda _cfg: 0)
    assert gn.main() == 0


def _import_time_values(cwd: Path) -> list[str]:
    code = (
        "import gsai_notifier as g;"
        "print(g._SLACK_EXCERPT_CHARS, g._FEED_EXTRA_PAGES, g._HTTP_RETRIES, g._USER_AGENT[:11])"
    )
    env = {k: v for k, v in os.environ.items() if k != "ENV_FILE"}
    env["PYTHONPATH"] = str(Path(gn.__file__).resolve().parent)
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    return done.stdout.split()


@pytest.mark.parametrize(
    ("dotenv", "expected"),
    [
        (
            "SLACK_EXCERPT_CHARS=0\nFEED_EXTRA_PAGES=1\nHTTP_RETRIES=0\nUSER_AGENT=ua-from-env\n",
            ["0", "1", "0", "ua-from-env"],
        ),
        ("USER_AGENT=\n", ["120", "3", "3", "Mozilla/5.0"]),  # 빈 User-Agent는 방화벽이 막습니다.
    ],
)
def test_env_file_applies_to_settings_read_at_import(tmp_path, dotenv, expected):
    pytest.importorskip("dotenv")
    (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    assert _import_time_values(tmp_path) == expected
