"""send_to_notion의 100블록 청킹 동작 테스트 (오프라인).

notion-client가 설치되어 있지 않아도 gn.Client를 fake로 monkeypatch하여
append 호출이 100블록 이하로 나뉘는지, 순서가 보존되는지 검증합니다.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

import gsai_notifier as gn

# 정규화를 통과하는 유효한 32자 hex 페이지 ID.
_PAGE_ID = "0123456789abcdef0123456789abcdef"


def _make_items(n: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        items.append({"title": f"글{i}", "link": f"http://x/{i}", "published": "2024-01-01"})
    return items


class _FakeChildren:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def append(self, *, block_id: str, children: list[dict[str, Any]]) -> None:
        assert block_id == _PAGE_ID
        self.calls.append(list(children))


class _FakeBlocks:
    def __init__(self) -> None:
        self.children = _FakeChildren()


class _FakeClient:
    last_instance: _FakeClient | None = None

    def __init__(self, *, auth: str) -> None:
        self.auth = auth
        self.blocks = _FakeBlocks()
        _FakeClient.last_instance = self


def _run_send(monkeypatch, n_items: int) -> _FakeClient:
    monkeypatch.setattr(gn, "Client", _FakeClient)
    items = _make_items(n_items)
    gn.send_to_notion(
        token="fake-token",
        page_id=_PAGE_ID,
        feed_title="테스트 피드",
        items=items,
        dry_run=False,
    )
    client = _FakeClient.last_instance
    assert client is not None
    return client


def test_small_case_single_append(monkeypatch):
    client = _run_send(monkeypatch, 1)
    calls = client.blocks.children.calls
    # n=1 -> 3 블록, 한 번의 append.
    assert len(calls) == 1
    assert len(calls[0]) == 3


def test_large_case_chunks_at_100(monkeypatch):
    n_items = 60  # 총 블록 = 2*60 + 1 = 121 (>100)
    client = _run_send(monkeypatch, n_items)
    calls = client.blocks.children.calls

    total_blocks = 2 * n_items + 1
    assert total_blocks > 100

    # 모든 append 호출은 100블록 이하.
    for chunk in calls:
        assert len(chunk) <= 100

    # append 호출 수 == ceil(total / 100).
    assert len(calls) == math.ceil(total_blocks / 100)

    # 전체 append된 블록을 이어붙이면 총 블록 수와 일치하고 순서가 보존된다.
    concatenated = [b for chunk in calls for b in chunk]
    assert len(concatenated) == total_blocks

    # 첫 블록은 heading_2, 두 번째는 divider여야 순서 보존이 확인된다.
    assert concatenated[0]["type"] == "heading_2"
    assert concatenated[1]["type"] == "divider"
    # callout과 divider가 번갈아 나오는 구조의 마지막 블록은 callout.
    assert concatenated[-1]["type"] == "callout"


def test_exactly_100_blocks_single_append(monkeypatch):
    # 총 블록 = 2n + 1 == 99 (n=49) 는 <=100 이므로 단일 append.
    client = _run_send(monkeypatch, 49)
    calls = client.blocks.children.calls
    assert len(calls) == 1
    assert len(calls[0]) == 99


def test_dict_entry_published_parsed_formats_date(monkeypatch):
    """평범한 dict 항목의 published_parsed 튜플로부터 날짜가 포맷팅되어 callout에 포함됨.

    send_to_notion이 attribute 접근이 아니라 .get() 기반으로 파싱하는지 확인합니다.
    """
    monkeypatch.setattr(gn, "Client", _FakeClient)

    # published_parsed 는 feedparser 의 time.struct_time 유사 9-튜플입니다.
    # 앞 6개(연,월,일,시,분,초)만 사용되며 UTC 로 해석됩니다.
    entry: dict[str, Any] = {
        "title": "테스트 글",
        "link": "http://x/1",
        "published": "Mon, 01 Jan 2024 12:34:56 +0000",
        "published_parsed": (2024, 1, 1, 12, 34, 56, 0, 1, 0),
    }
    gn.send_to_notion(
        token="fake-token",
        page_id=_PAGE_ID,
        feed_title="테스트 피드",
        items=[entry],
        dry_run=False,
    )
    client = _FakeClient.last_instance
    assert client is not None
    concatenated = [b for chunk in client.blocks.children.calls for b in chunk]

    callouts = [b for b in concatenated if b["type"] == "callout"]
    assert len(callouts) == 1
    texts = [rt["text"]["content"] for rt in callouts[0]["callout"]["rich_text"]]
    joined = "".join(texts)
    # 이 사이트의 pubDate는 한국 시각을 +0000으로 표시하므로 시각을 그대로 KST로 보여 줍니다.
    assert "2024-01-01 12:34 KST" in joined


def _callout_text(monkeypatch, entry) -> str:
    monkeypatch.setattr(gn, "Client", _FakeClient)
    gn.send_to_notion(
        token="fake-token", page_id=_PAGE_ID, feed_title="피드", items=[entry], dry_run=False
    )
    blocks = [b for chunk in _FakeClient.last_instance.blocks.children.calls for b in chunk]
    callout = [b for b in blocks if b["type"] == "callout"][0]
    return "".join(rt["text"]["content"] for rt in callout["callout"]["rich_text"])


def test_site_pubdate_is_shown_as_korean_wall_clock(monkeypatch):
    """gsai.snu.ac.kr의 pubDate(13:51 +0000)는 실제로 한국 시각 13:51입니다(9시간 더하면 안 됨)."""
    entry = {
        "title": "공지",
        "link": "http://x/2",
        "published": "Tue, 08 Dec 2026 13:51:00 +0000",
        "published_parsed": (2026, 12, 8, 13, 51, 0, 0, 1, 0),
    }
    text = _callout_text(monkeypatch, entry)
    assert "2026-12-08 13:51 KST" in text


def test_correct_utc_feed_is_converted_when_flag_off(monkeypatch):
    """FEED_PUBDATE_IS_KST=false(올바른 UTC 피드)면 KST로 변환하며 자정을 넘깁니다."""
    monkeypatch.setattr(gn, "_FEED_PUBDATE_IS_KST", False)
    entry = {
        "title": "새벽 공지",
        "link": "http://x/2",
        "published": "Tue, 01 Dec 2026 16:30:00 +0000",
        "published_parsed": (2026, 12, 1, 16, 30, 0, 0, 1, 0),
    }
    text = _callout_text(monkeypatch, entry)
    assert "2026-12-02 01:30 KST" in text


def test_callout_includes_board_and_excerpt_like_slack(monkeypatch):
    entry = {
        "title": "장학금 안내",
        "link": "http://x/3",
        "tags": [{"term": "분류되지 않음"}, {"term": "장학/국제"}],
        "summary": "<p>신청기한: 12/11 18시까지</p>",
    }
    text = _callout_text(monkeypatch, entry)
    assert "🏷️ 장학/국제" in text and "분류되지 않음" not in text
    assert "신청기한: 12/11 18시까지" in text


def test_invalid_page_id_is_rejected_before_any_api_call(monkeypatch):
    monkeypatch.setattr(gn, "Client", _FakeClient)
    _FakeClient.last_instance = None
    with pytest.raises(ValueError):
        gn.send_to_notion(token="t", page_id="not-a-page", feed_title="f", items=[], dry_run=False)
    assert _FakeClient.last_instance is None


def test_api_failure_raises_runtime_error_without_token(monkeypatch):
    class _Boom(_FakeClient):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)

            def fail(**_k):
                raise RuntimeError("API token is invalid.")

            self.blocks.children.append = fail

    monkeypatch.setattr(gn, "Client", _Boom)
    with pytest.raises(RuntimeError, match="Notion API 실패") as info:
        gn.send_to_notion(
            token="secret_tok_123",
            page_id=_PAGE_ID,
            feed_title="f",
            items=[{"title": "t"}],
            dry_run=False,
        )
    assert "secret_tok_123" not in str(info.value)


def test_callout_links_to_poster_or_image(monkeypatch):
    """세미나의 일시·장소는 포스터에만 있어, Notion 기록에서도 바로 열 수 있어야 합니다."""
    monkeypatch.setattr(gn, "Client", _FakeClient)
    img = '<img src="/wp-content/uploads/a.jpg">'

    def post(board: str, body: str) -> dict[str, Any]:
        link = "https://gsai.snu.ac.kr/2/"
        return {
            "title": "글",
            "link": link,
            "tags": [{"term": board}],
            "content": [{"value": body}],
        }

    items = [
        post("세미나 게시판", "글" + img),
        post("장학/국제", img),
        post("장학/국제", "글" + img),
    ]
    gn.send_to_notion(token="t", page_id=_PAGE_ID, feed_title="T", items=items, dry_run=False)
    assert _FakeClient.last_instance is not None
    blocks = _FakeClient.last_instance.blocks.children.calls[0]
    texts = [
        "".join(part["text"]["content"] for part in b["callout"]["rich_text"])
        for b in blocks
        if b["type"] == "callout"
    ]
    assert texts[0].endswith("원문 보기  ·  🖼️ 포스터(일시·장소)")
    assert texts[1].endswith("원문 보기  ·  🖼️ 본문 이미지")
    assert texts[2].endswith("원문 보기")
