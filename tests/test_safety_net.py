"""일부러 버그를 심어 보고, 다른 테스트가 잡지 못한 지점을 막는 테스트."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from helpers import FakeParsed, install_feeds, make_config, read_state

import gsai_notifier as gn


def _entry(uid: str) -> dict:
    return {"id": uid, "link": f"https://x/{uid}", "title": f"글 {uid}"}


def test_state_is_on_disk_before_the_next_feed_is_fetched(tmp_path, monkeypatch):
    """강제 종료되면 finally도 돌지 않으므로 피드마다 저장해야 합니다."""
    state_file = tmp_path / "state.json"
    old = {"last_id": "old", "updated_at": "x"}
    state_file.write_text(
        json.dumps({"version": 1, "feeds": {"https://feed.a/": old, "https://feed.b/": old}}),
        encoding="utf-8",
    )
    cfg = make_config(state_file, feed_urls=["https://feed.a/", "https://feed.b/"])
    on_disk: dict = {}

    def fake_fetch(url, *, verify_ssl):
        if url == "https://feed.b/":
            on_disk.update(read_state(state_file))
        return FakeParsed([_entry("new1"), _entry("old")])

    monkeypatch.setattr(gn, "fetch_feed", fake_fetch)
    monkeypatch.setattr(gn, "send_to_slack", lambda w, p, **_kw: None)
    assert gn.run_once(cfg) == 0
    assert on_disk["feeds"]["https://feed.a/"]["last_id"] == "new1"
    assert "new1" in on_disk["sent_articles"]


def test_first_run_test_item_is_not_sent_twice_across_feeds(tmp_path, monkeypatch):
    """전체 피드와 게시판 피드에 함께 있는 글의 시험 전송은 한 번뿐입니다."""
    state_file = tmp_path / "state.json"
    cfg = make_config(
        state_file, feed_urls=["https://feed.a/", "https://feed.b/"], initial_notify_count=1
    )
    shared = FakeParsed([_entry("n1"), _entry("n0")])
    install_feeds(monkeypatch, {"https://feed.a/": shared, "https://feed.b/": shared})
    sent: list[dict] = []
    monkeypatch.setattr(gn, "send_to_slack", lambda w, p, **_kw: sent.append(p))
    assert gn.run_once(cfg) == 0
    assert len(sent) == 1


def test_persistent_429_is_not_a_rejection(monkeypatch):
    """요청 제한은 거부가 아니므로 단순 형식으로 바꾸지 않고 다음 실행에서 다시 보냅니다."""
    monkeypatch.setattr(gn, "_sleep", lambda _s: None)
    resp = SimpleNamespace(status_code=429, text="rate_limited", headers={})
    monkeypatch.setattr(gn, "requests", SimpleNamespace(post=lambda *a, **k: resp, exceptions=None))
    with pytest.raises(RuntimeError) as info:
        gn.send_to_slack("u", {"text": "x"}, dry_run=False, retries=1)
    assert not isinstance(info.value, gn.SlackRejectedError)


def test_undecodable_state_file_stops_the_run(tmp_path, monkeypatch):
    """읽을 수 없는 상태 파일을 첫 실행으로 보면 기준점과 이력이 모두 사라집니다."""
    state_file = tmp_path / "state.json"
    state_file.write_bytes(b'{"version": 1, "feeds": {}}\xff\xfe')
    install_feeds(monkeypatch, {"https://feed.a/": FakeParsed([_entry("new1")])})
    assert gn.run_once(make_config(state_file)) == 4
    assert state_file.read_bytes().endswith(b"\xff\xfe")


def test_multichunk_index_fallback_and_notion_are_per_chunk(tmp_path, monkeypatch):
    """번호·단순 형식 재전송·Notion은 모두 그 메시지의 글만 다룹니다."""
    cfg = make_config(
        tmp_path / "s.json",
        dry_run=False,
        max_items_per_message=1,
        notion_token="tok",
        notion_page_id="pid",
    )
    slack: list[dict] = []
    notion: list[list] = []

    def rejecting_slack(webhook_url, payload, **_kw):
        slack.append(payload)
        if "attachments" in payload:
            raise gn.SlackRejectedError("Slack HTTP 400: invalid_blocks")

    monkeypatch.setattr(gn, "send_to_slack", rejecting_slack)
    monkeypatch.setattr(gn, "send_to_notion", lambda **k: notion.append(list(k["items"])))
    gn._dispatch_items(
        cfg, "T", [_entry("a"), _entry("b")], feed_url="f", site_url="", summary=gn._RunSummary()
    )
    subtitles = [
        p["attachments"][0]["blocks"][1]["elements"][0]["text"] for p in slack if "attachments" in p
    ]
    assert [s[-5:] for s in subtitles] == ["(1/2)", "(2/2)"]
    plain = [p["text"] for p in slack if "attachments" not in p]
    assert len(plain) == 2 and "글 b" not in plain[0] and "글 a" not in plain[1]
    assert [[e["id"] for e in items] for items in notion] == [["a"], ["b"]]


def test_state_miss_send_skips_posts_already_in_history(tmp_path, monkeypatch):
    """ON_STATE_MISS=send여도 이미 보낸 글은 뺍니다."""
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "version": 1,
                "feeds": {"https://feed.a/": {"last_id": "gone", "updated_at": "x"}},
                "sent_articles": {"a1": gn._now_iso()},
            }
        ),
        encoding="utf-8",
    )
    cfg = make_config(state_file, on_state_miss="send")
    parsed = FakeParsed([_entry("a2"), _entry("a1")])
    install_feeds(
        monkeypatch,
        {
            "https://feed.a/": parsed,
            "https://feed.a/?paged=2": RuntimeError("피드에 항목이 없습니다"),
        },
    )
    sent: list[dict] = []
    monkeypatch.setattr(gn, "send_to_slack", lambda w, p, **_kw: sent.append(p))
    assert gn.run_once(cfg) == 0
    text = json.dumps(sent, ensure_ascii=False)
    assert "글 a2" in text and "글 a1" not in text


def test_failed_save_keeps_the_previous_state_file(tmp_path):
    """저장이 중간에 실패해도 이전 파일이 온전해야 합니다."""
    path = tmp_path / "state.json"
    gn.save_state(path, {"version": 1, "feeds": {"u": {"last_id": "y"}}})
    before = path.read_text(encoding="utf-8")
    with pytest.raises(TypeError):
        gn.save_state(path, {"version": 1, "feeds": {}, "bad": object()})
    assert path.read_text(encoding="utf-8") == before


def test_view_all_button_opens_the_site_not_the_feed():
    """버튼이 RSS XML이 아니라 게시판을 엽니다."""
    payload = gn.format_slack_payload(
        "T",
        [{"title": "a", "link": "https://x/1/"}],
        feed_url="https://x/category/b/feed/",
        site_url="https://x/category/b/",
        index=1,
        total=1,
    )
    actions = [b for b in payload["attachments"][0]["blocks"] if b["type"] == "actions"]
    assert actions[0]["elements"][0]["url"] == "https://x/category/b/"


def _fail_on_second_call(monkeypatch) -> None:
    calls: list[dict] = []

    def slack(webhook_url, payload, **_kw):
        calls.append(payload)
        if len(calls) == 2:
            raise RuntimeError("slack down")

    monkeypatch.setattr(gn, "send_to_slack", slack)


def test_first_run_partial_failure_records_the_delivered_chunk(tmp_path, monkeypatch):
    """첫 실행에서 뒤 메시지가 실패해도 보낸 글은 기록합니다."""
    state_file = tmp_path / "state.json"
    cfg = make_config(state_file, initial_notify_count=2, max_items_per_message=1)
    install_feeds(monkeypatch, {"https://feed.a/": FakeParsed([_entry("n2"), _entry("n1")])})
    _fail_on_second_call(monkeypatch)
    assert gn.run_once(cfg) == 3
    assert "n1" in read_state(state_file)["sent_articles"]


def test_state_miss_send_partial_failure_records_the_delivered_chunk(tmp_path, monkeypatch):
    """기준점 재설정 전송에서도 보낸 메시지만큼 기록합니다."""
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps({"version": 1, "feeds": {"https://feed.a/": {"last_id": "gone"}}}),
        encoding="utf-8",
    )
    cfg = make_config(state_file, on_state_miss="send", max_items_per_message=1)
    install_feeds(
        monkeypatch,
        {
            "https://feed.a/": FakeParsed([_entry("n2"), _entry("n1")]),
            "https://feed.a/?paged=2": RuntimeError("피드에 항목이 없습니다"),
        },
    )
    _fail_on_second_call(monkeypatch)
    assert gn.run_once(cfg) == 3
    assert "n1" in read_state(state_file)["sent_articles"]
