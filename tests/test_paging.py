"""피드 이전 페이지 읽기 테스트.

WordPress 피드는 최신 10개만 보여 줍니다. 실행 간격(GitHub 예약은 9~26시간)에 한 피드에
10개 넘게 올라오면 기준 글과 그 사이 글들이 첫 페이지 밖으로 밀려나, 첫 페이지만 보면
밀려난 글을 영영 놓칩니다. 이 사이트는 ?paged=2, 3 으로 이전 글 10개씩을 줍니다.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

import gsai_notifier as gn

FEED = "https://gsai.snu.ac.kr/feed/"
T0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)


def _post(n: int) -> dict:
    """글 번호 n: 번호가 클수록 최신(1시간 간격)."""
    t = T0 + timedelta(hours=n)
    return {
        "id": f"g{n}",
        "link": f"https://gsai.snu.ac.kr/{n}/",
        "title": f"글 {n}",
        "published_parsed": t.timetuple()[:6],
    }


class _Parsed:
    def __init__(self, entries):
        self.feed = {"title": "협동과정 인공지능 전공", "link": "https://gsai.snu.ac.kr/"}
        self.entries = entries


def _site(newest: int, oldest: int = 1, per_page: int = 10) -> dict:
    """글 newest..oldest 를 최신순으로 페이지(10개씩)에 나눠 담은 가짜 사이트."""
    posts = [_post(n) for n in range(newest, oldest - 1, -1)]
    pages = {}
    for i in range(0, len(posts), per_page):
        page = i // per_page + 1
        url = FEED if page == 1 else gn._paged_url(FEED, page)
        pages[url] = _Parsed(posts[i : i + per_page])
    return pages


@pytest.fixture
def harness(tmp_path, monkeypatch):
    requested: list[str] = []
    sent: list[str] = []
    site: dict = {}

    def fake_fetch(url, *, verify_ssl):
        requested.append(url)
        if url not in site:
            raise RuntimeError(f"피드에 항목이 없습니다: {url}")
        if isinstance(site[url], Exception):
            raise site[url]
        return site[url]

    def fake_slack(webhook_url, payload, *, dry_run):
        for b in payload["attachments"][0]["blocks"]:
            if b["type"] == "section":
                sent.append(b["text"]["text"].split("*")[1])

    monkeypatch.setattr(gn, "fetch_feed", fake_fetch)
    monkeypatch.setattr(gn, "send_to_slack", fake_slack)
    monkeypatch.setattr(gn, "send_to_notion", lambda **k: None)
    state_file = tmp_path / "state.json"

    def run(bookmark: int | None, *, last_published: int | None = None, max_items=10) -> int:
        record: dict = {}
        if bookmark is not None:
            record["last_id"] = f"https://gsai.snu.ac.kr/{bookmark}/"
        if last_published is not None:
            record["last_published"] = (T0 + timedelta(hours=last_published)).isoformat()
        state_file.write_text(json.dumps({"version": 1, "feeds": {FEED: record}}), encoding="utf-8")
        cfg = gn.Config(
            slack_webhook_url="x",
            feed_urls=[FEED],
            state_file=state_file,
            initial_notify_count=0,
            max_items_per_message=max_items,
            on_state_miss="skip",
            verify_ssl=True,
            dry_run=True,
            notion_token=None,
            notion_page_id=None,
        )
        return gn.run_once(cfg)

    def state() -> dict:
        return json.loads(state_file.read_text(encoding="utf-8"))["feeds"][FEED]

    return site, requested, sent, run, state


def test_paged_url_adds_or_replaces_paged():
    assert gn._paged_url(FEED, 2) == "https://gsai.snu.ac.kr/feed/?paged=2"
    assert gn._paged_url(FEED + "?paged=5", 3) == "https://gsai.snu.ac.kr/feed/?paged=3"
    assert gn._paged_url(FEED + "?cat=1", 2) == "https://gsai.snu.ac.kr/feed/?cat=1&paged=2"


def test_normal_run_reads_only_first_page(harness):
    site, requested, sent, run, _state = harness
    site.update(_site(newest=30))
    assert run(bookmark=28, last_published=28) == 0
    assert requested == [FEED]  # 평소에는 피드당 요청 1번
    assert sent == ["글 29", "글 30"]


def test_overflow_reads_older_page_and_sends_everything(harness):
    """기준 글(15)이 2페이지로 밀려남: 16~30 15건을 빠짐없이 보냅니다(이전 코드는 0건)."""
    site, requested, sent, run, state = harness
    site.update(_site(newest=30))
    assert run(bookmark=15, last_published=15) == 0
    assert requested == [FEED, gn._paged_url(FEED, 2)]
    assert sent == [f"글 {n}" for n in range(16, 31)]
    assert state()["last_id"] == "https://gsai.snu.ac.kr/30/"


def test_overflow_without_last_published_still_pages(harness):
    site, requested, sent, run, _state = harness
    site.update(_site(newest=30))
    assert run(bookmark=12) == 0
    assert sent == [f"글 {n}" for n in range(13, 31)]


def test_reads_up_to_three_extra_pages(harness):
    site, requested, sent, run, _state = harness
    site.update(_site(newest=45))
    assert run(bookmark=8, last_published=8) == 0
    assert len(requested) == 4  # 1페이지 + 최대 3페이지
    assert sent[0] == "글 9" and sent[-1] == "글 45" and len(sent) == 37


def test_deleted_bookmark_does_not_page_when_first_page_is_already_older(harness):
    """기준 글이 삭제됐을 뿐이면(첫 페이지가 이미 기준 시각보다 오래됨) 추가 요청이 없습니다."""
    site, requested, sent, run, _state = harness
    site.update(_site(newest=30))
    # 기준 글 25는 피드에 없다고 가정(삭제) — 사이트에서 빼 줍니다.
    for parsed in site.values():
        parsed.entries = [e for e in parsed.entries if e["id"] != "g25"]
    assert run(bookmark=25, last_published=25) == 0
    assert requested == [FEED]
    assert sent == [f"글 {n}" for n in range(26, 31)]  # 발행 시각 복구


def test_older_page_failure_falls_back_gracefully(harness, caplog):
    site, requested, sent, run, _state = harness
    pages = _site(newest=30)
    site[FEED] = pages[FEED]
    site[gn._paged_url(FEED, 2)] = ConnectionError("connection reset")  # 진짜 장애
    with caplog.at_level("WARNING", logger="gsai_notifier"):
        assert run(bookmark=15, last_published=15) == 0
    assert "이전 페이지 2를 가져오지 못했습니다" in caplog.text
    # 기준 글을 못 찾았지만 발행 시각으로 첫 페이지의 새 글은 보냅니다.
    assert sent == [f"글 {n}" for n in range(21, 31)]


def test_extra_pages_reported_in_summary(harness, monkeypatch, tmp_path):
    site, _requested, _sent, run, _state = harness
    site.update(_site(newest=30))
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert run(bookmark=15, last_published=15) == 0
    assert "이전 페이지를 1번 더 읽음" in summary.read_text(encoding="utf-8")


def test_extra_pages_can_be_disabled(harness, monkeypatch):
    site, requested, _sent, run, _state = harness
    site.update(_site(newest=30))
    monkeypatch.setattr(gn, "_FEED_EXTRA_PAGES", 0)
    assert run(bookmark=15, last_published=15) == 0
    assert requested == [FEED]


def test_end_of_feed_404_is_not_a_warning(harness, caplog):
    """마지막 페이지 다음(404)은 정상 종료라 경고를 남기지 않습니다."""

    class _Resp:
        status_code = 404

    class _HTTPError(Exception):
        response = _Resp()

    site, _requested, sent, run, _state = harness
    pages = _site(newest=15)  # 1~2페이지만 있음
    site.update(pages)
    site[gn._paged_url(FEED, 3)] = _HTTPError("404 Not Found")
    with caplog.at_level("INFO", logger="gsai_notifier"):
        assert run(bookmark=999) == 0  # 어디에도 없는 기준 글(예전 상태)
    assert "이전 페이지 3가 없어 여기까지 읽었습니다" in caplog.text
    assert "가져오지 못했습니다" not in caplog.text


def test_state_miss_send_mode_sends_only_first_page(harness, monkeypatch, tmp_path):
    """ON_STATE_MISS=send여도 기준 글을 못 찾은 것만으로 이전 페이지 글까지 쏟아내지 않습니다."""
    import json as _json

    site, _requested, sent, _run, _state = harness
    site.update(_site(newest=45))
    state_file = tmp_path / "s2.json"
    state_file.write_text(
        _json.dumps({"version": 1, "feeds": {FEED: {"last_id": "https://gsai.snu.ac.kr/999/"}}}),
        encoding="utf-8",
    )
    cfg = gn.Config(
        slack_webhook_url="x",
        feed_urls=[FEED],
        state_file=state_file,
        initial_notify_count=0,
        max_items_per_message=50,
        on_state_miss="send",
        verify_ssl=True,
        dry_run=True,
        notion_token=None,
        notion_page_id=None,
    )
    assert gn.run_once(cfg) == 0
    assert len(sent) == 10  # 이전 코드는 40건
