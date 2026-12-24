"""세미나 포스터 표시와, 이미지 때문에 글이 빠지거나 반복되지 않는지 검증합니다."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from helpers import FakeParsed, install_feeds, make_config

import gsai_notifier as gn

SITE = "https://gsai.snu.ac.kr"
# WordPress가 실제 피드의 모든 글 본문 끝에 붙이는 꼬리
FOOTER = (
    f'<p>The post <a href="{SITE}/2/">글 2</a> appeared first on <a href="{SITE}">GSAI</a>.</p>'
)
IMG = "/wp-content/uploads/editor/89/EDITOR_1.JPG"
FEED = "https://feed.a/"
OLD = {"id": "old", "link": f"{SITE}/1/", "title": "옛 글"}


def _post(
    num: int = 2, body: str = f'<p>세미나</p><img src="{IMG}">', board="세미나 게시판"
) -> dict:
    return {
        "id": f"g{num}",
        "link": f"{SITE}/{num}/",
        "title": f"글 {num}",
        "tags": [{"term": board}],
        "summary": "요약",
        "content": [{"value": body}],
    }


@pytest.mark.parametrize(
    ("body", "board", "expected"),
    [
        (f'<p>글</p><img alt="" src="{IMG}" />', "세미나 게시판", SITE + IMG),
        (f"<p>글</p><img src='{SITE}{IMG}'>", "세미나 게시판", SITE + IMG),
        (f'<img src="{IMG}">', "장학/국제", SITE + IMG),  # 본문에 글자가 없음
        (f'<p>글</p><img src="{IMG}">', "장학/국제", ""),
        (f'<p><img src="{IMG}"></p>{FOOTER}', "장학/국제", SITE + IMG),
        (f'<p>붙임 참고</p><img src="{IMG}">{FOOTER}', "장학/국제", ""),
        ("<p>글</p>", "세미나 게시판", ""),
        (f'<img src="https://evil.example{IMG}">', "세미나 게시판", ""),
        ('<img src="https://s.w.org/images/emoji/1.png">', "세미나 게시판", ""),
    ],
)
def test_entry_poster(body, board, expected):
    assert gn.entry_poster(_post(body=body, board=board)) == expected


def test_poster_uses_short_permalink_of_fresh_post():
    assert gn.entry_poster(_post() | {"link": f"{SITE}/?p=2"}) == SITE + IMG


def test_feed_with_escaped_quotes_keeps_image_and_identity(monkeypatch):
    pytest.importorskip("feedparser")
    xml = (
        '<?xml version="1.0"?><rss version="2.0" '
        'xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel><title>T</title><item>'
        f"<title>&quot;제목&quot;</title><link>{SITE}/2/</link><guid>g2</guid>"
        "<category>세미나 게시판</category><description>요약</description>"
        f'<content:encoded><![CDATA[<img alt="" src=\\"{IMG}\\" />]]></content:encoded>'
        "</item></channel></rss>"
    )
    resp = SimpleNamespace(status_code=200, content=xml.encode(), raise_for_status=lambda: None)
    monkeypatch.setattr(gn.requests, "get", lambda *a, **k: resp)
    entry = gn.fetch_feed("https://x/feed/", verify_ssl=True).entries[0]
    assert gn.entry_poster(entry) == SITE + IMG
    assert (gn.entry_uid(entry), entry["title"]) == (f"{SITE}/2/", '"제목"')


def _blocks(payload: dict) -> list[str]:
    if "attachments" not in payload:
        return ["fallback"]
    return [b["type"] for b in payload["attachments"][0]["blocks"]]


def test_one_poster_per_message_right_after_its_post():
    payload = gn.format_slack_payload(
        "T", [_post(2), _post(3)], feed_url=FEED, site_url="", index=1, total=1
    )
    types = _blocks(payload)
    assert types.count("image") == 1
    assert types[types.index("section") + 1] == "image"


@pytest.fixture
def slack(tmp_path, monkeypatch):
    """requests.post를 가로채, 이미지·일반·단순 메시지별 응답을 정합니다."""
    state_file = tmp_path / "state.json"
    gn.save_state(state_file, {"version": 1, "feeds": {FEED: {"last_id": OLD["link"]}}})
    entries = [_post(), OLD]
    install_feeds(monkeypatch, {FEED: FakeParsed(entries)})
    monkeypatch.setattr(gn, "_sleep", lambda _s: None)
    env = SimpleNamespace(posts=[], reply={}, entries=entries)

    def post(url, *, json, timeout):
        types = _blocks(json)
        kind = "image" if "image" in types else "fallback" if types == ["fallback"] else "plain"
        env.posts.append(kind)
        result = env.reply.get(kind, 200)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(status_code=result, text="", headers={})

    monkeypatch.setattr(gn.requests, "post", post)
    env.run = lambda: gn.run_once(make_config(state_file, dry_run=False))
    return env


def test_poster_message_is_sent_once(slack):
    assert slack.run() == 0
    assert slack.run() == 0
    assert slack.posts == ["image"]


@pytest.mark.parametrize("failure", [400, 429, 500, ConnectionError("timeout")])
def test_any_poster_failure_falls_back_to_one_plain_message(slack, failure):
    """응답이 늦어 실패로 보인 경우에도 재시도로 같은 글이 여러 번 올라가지 않습니다."""
    slack.reply = {"image": failure}
    assert slack.run() == 0
    assert slack.run() == 0
    assert slack.posts == ["image", "plain"]


def test_message_chunks_hold_one_poster_each():
    a, b = _post(2), _post(3)
    plain = _post(4, body="<p>글</p>")
    assert gn._message_chunks([plain, a, plain, b, plain], 10) == [[plain, a, plain], [b, plain]]
    assert [len(c) for c in gn._message_chunks([plain] * 5, 2)] == [2, 2, 1]
    assert gn._message_chunks([], 10) == []


def test_two_seminars_in_one_run_each_get_their_poster(slack):
    slack.entries.insert(0, _post(3))
    assert slack.run() == 0
    assert slack.run() == 0
    assert slack.posts == ["image", "image"]


def test_broken_image_url_does_not_block_the_post(slack):
    slack.entries[0] = _post(body=f'<p>글</p><img src="https://[x{IMG}">')
    assert slack.run() == 0
    assert slack.posts == ["plain"]


def test_rejected_without_poster_too_uses_minimal_message(slack):
    slack.reply = {"image": 400, "plain": 400}
    assert slack.run() == 0
    assert slack.posts == ["image", "plain", "fallback"]


def test_post_without_poster_is_sent_and_retried_as_before(slack):
    slack.entries[0] = _post(body="<p>글</p>")
    slack.reply = {"plain": 500}
    assert slack.run() == 3
    assert slack.posts == ["plain"] * (gn._HTTP_RETRIES + 1)


def test_dry_run_prints_poster_url(capsys):
    payload = gn.format_slack_payload("T", [_post()], feed_url=FEED, site_url="", index=1, total=1)
    gn.send_to_slack("", payload, dry_run=True)
    assert SITE + IMG in capsys.readouterr().out
