"""오래가는 피드 장애를 Slack에 한 번 알리고, 복구되면 한 번 알리는 기능 테스트."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from helpers import FakeParsed, make_config, read_state

import gsai_notifier as gn

MAIN = "https://site.x/feed/"
BOARD = "https://site.x/category/b/feed/"
OLD = {"id": "old", "link": "https://site.x/old", "title": "옛 글"}
NEW = {"id": "new", "link": "https://site.x/new", "title": "새 글"}


class Bot:
    """시각과 피드 상태를 바꿔 가며 여러 번 실행하는 도우미."""

    def __init__(self, tmp_path, monkeypatch):
        self.state_file = tmp_path / "state.json"
        self.cfg = make_config(self.state_file, feed_urls=[MAIN, BOARD], dry_run=False)
        self.broken: dict[str, Exception] = {}
        self.entries = [OLD]
        self.sent: list[dict] = []
        self.slack_down = False
        self.now = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
        bot = self

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return bot.now.astimezone(tz)

        def fetch(url, *, verify_ssl):
            if url in bot.broken:
                raise bot.broken[url]
            return FakeParsed(bot.entries, title="전체" if url == MAIN else "장학/국제")

        def slack(webhook_url, payload, *, dry_run):
            if bot.slack_down:
                raise RuntimeError("Slack HTTP 500")
            bot.sent.append(payload)

        monkeypatch.setattr(gn, "datetime", Clock)
        monkeypatch.setattr(gn, "fetch_feed", fetch)
        monkeypatch.setattr(gn, "send_to_slack", slack)

    def run(self, hours: float = 0) -> int:
        self.now += timedelta(hours=hours)
        return gn.run_once(self.cfg)

    @property
    def notices(self) -> list[str]:
        return [p["text"] for p in self.sent if "attachments" not in p]


@pytest.fixture
def bot(tmp_path, monkeypatch):
    b = Bot(tmp_path, monkeypatch)
    assert b.run() == 0
    assert b.notices == []
    return b


def _waf() -> Exception:
    return RuntimeError("방화벽(WAF)에 차단되었습니다.")


def _http_404() -> Exception:
    e = RuntimeError("404 Client Error")
    e.response = type("R", (), {"status_code": 404})()  # type: ignore[attr-defined]
    return e


def test_short_outage_is_silent_and_leaves_no_record(bot):
    bot.broken = {BOARD: _waf()}
    assert bot.run(2) == 2
    assert bot.run(11) == 2
    bot.broken = {}
    assert bot.run(2) == 0
    assert bot.notices == []
    assert "feed_failures" not in read_state(bot.state_file)


def test_success_in_between_restarts_the_clock(bot):
    for broken in ({BOARD: _waf()}, {}, {BOARD: _waf()}):
        bot.broken = broken
        bot.run(8)
    assert bot.notices == []


def test_long_outage_is_reported_once_then_recovery_once(bot, monkeypatch):
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_RUN_ID", "7")
    bot.broken = {MAIN: _waf(), BOARD: _waf()}
    for _ in range(10):
        assert bot.run(6) == 2
    assert len(bot.notices) == 1
    text = bot.notices[0]
    assert "• 모든 게시판 — 학교 방화벽 차단, 12/23 15:00부터" in text
    assert text.count("•") == 1  # 같은 줄을 피드 수만큼 되풀이하지 않습니다.
    assert "홈페이지에서 확인" in text
    assert "https://github.com/o/r/actions/runs/7" in text

    bot.broken = {}
    for _ in range(3):
        assert bot.run(6) == 0
    assert len(bot.notices) == 2
    assert "다시 정상적으로 읽고 있습니다 — 모든 게시판" in bot.notices[1]
    assert "feed_failures" not in read_state(bot.state_file)


def test_different_causes_are_listed_per_board(bot):
    bot.broken = {MAIN: _waf(), BOARD: _http_404()}
    bot.run()
    bot.run(13)
    assert "• 전체 — 학교 방화벽 차단" in bot.notices[0]
    assert "• 장학/국제 — 주소 없음(404)" in bot.notices[0]
    bot.broken = {BOARD: _http_404()}
    bot.run(1)
    assert bot.notices[1].endswith("— 전체")


def test_dead_board_with_healthy_main_feed_says_posts_still_arrive(bot):
    bot.broken = {BOARD: _http_404()}
    bot.run()
    bot.entries = [NEW, OLD]
    assert bot.run(13) == 2
    assert len(bot.notices) == 1
    assert "장학/국제 — 주소 없음(404)" in bot.notices[0]
    assert "새 글은 전체 피드로 계속" in bot.notices[0]
    # 정상 피드의 새 글은 같은 실행에서 그대로 나갑니다.
    assert sum("새 글" in str(p.get("attachments")) and "attachments" in p for p in bot.sent) == 1


def test_state_does_not_change_while_outage_continues(bot):
    bot.broken = {BOARD: _waf()}
    bot.run()
    first = bot.state_file.read_bytes()
    bot.run(5)
    assert bot.state_file.read_bytes() == first
    bot.run(8)
    alerted = bot.state_file.read_bytes()
    assert alerted != first
    bot.run(50)
    assert bot.state_file.read_bytes() == alerted


def test_healthy_runs_do_not_rewrite_state_for_titles(bot):
    """기존 state.json에 게시판 이름이 없어도 그것만으로 커밋을 만들지 않습니다."""
    state = read_state(bot.state_file)
    del state["feed_titles"]
    gn.save_state(bot.state_file, state)
    before = bot.state_file.read_bytes()
    bot.run(2)
    assert bot.state_file.read_bytes() == before


def test_failed_notices_are_retried_and_do_not_change_exit_code(bot):
    bot.broken = {BOARD: _waf()}
    bot.run()
    bot.slack_down = True
    assert bot.run(13) == 2
    assert bot.notices == []
    bot.slack_down = False
    bot.run(1)
    assert len(bot.notices) == 1

    bot.broken = {}
    bot.slack_down = True
    assert bot.run(1) == 0
    bot.slack_down = False
    assert bot.run(1) == 0
    assert len(bot.notices) == 2


def test_slack_failure_is_not_a_feed_outage(bot):
    bot.entries = [NEW, OLD]
    bot.slack_down = True
    assert bot.run(1) == 3
    assert "feed_failures" not in read_state(bot.state_file)


@pytest.mark.parametrize("bad", ["x", {BOARD: "x"}, {BOARD: {"since": 3, "alerted": True}}])
def test_malformed_or_stale_records_are_tolerated(bot, bad):
    state = read_state(bot.state_file)
    state["feed_failures"] = bad
    gn.save_state(bot.state_file, state)
    bot.broken = {BOARD: _waf()}
    assert bot.run(1) == 2
    assert bot.notices == []
    record = read_state(bot.state_file)["feed_failures"]
    assert record == {BOARD: {"since": bot.now.isoformat(), "alerted": False}}


def test_record_of_removed_feed_is_dropped(bot):
    state = read_state(bot.state_file)
    state["feed_failures"] = {"https://gone/": {"since": bot.now.isoformat(), "alerted": True}}
    gn.save_state(bot.state_file, state)
    assert bot.run(1) == 0
    assert bot.notices == []
    assert "feed_failures" not in read_state(bot.state_file)


def test_bug_in_outage_report_does_not_break_the_run(bot, monkeypatch):
    def boom(*_a):
        raise ValueError("bug")

    monkeypatch.setattr(gn, "_report_outages", boom)
    bot.entries = [NEW, OLD]
    assert bot.run(1) == 0
    assert gn._entry_already_sent(NEW, set(), read_state(bot.state_file)["sent_articles"])


def test_dry_run_prints_notice(bot, capsys):
    bot.broken = {BOARD: ConnectionError("x")}
    bot.run()
    before = bot.state_file.read_bytes()
    bot.cfg = make_config(bot.state_file, feed_urls=[MAIN, BOARD], dry_run=True)
    bot.run(13)
    assert bot.state_file.read_bytes() == before
    assert "사이트 장애 또는 연결 실패" in capsys.readouterr().out
    assert bot.sent == []
