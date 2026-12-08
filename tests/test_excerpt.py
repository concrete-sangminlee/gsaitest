"""Slack 메시지의 본문 요약(앞부분) 테스트.

세미나는 연사·주제, 공지는 신청 기한, 채용은 접수 기간처럼 판단에 필요한 정보가 제목이
아니라 본문 앞부분에 있습니다.
"""

from __future__ import annotations

import gsai_notifier as gn


def _section(entry) -> str:
    p = gn.format_slack_payload(
        "협동과정 인공지능 전공", [entry], feed_url="f", site_url="", index=1, total=1
    )
    return [b["text"]["text"] for b in p["attachments"][0]["blocks"] if b["type"] == "section"][0]


def test_excerpt_strips_html_entities_and_whitespace():
    e = {"summary": "<p>일 시&nbsp;: 2026년 10월 23일 &amp; <b>장 소</b>\n 303동</p>"}
    assert gn.entry_excerpt(e, 200) == "일 시 : 2026년 10월 23일 & 장 소 303동"


def test_excerpt_truncates_on_word_boundary_with_ellipsis():
    e = {"summary": "가나다 라마바 사아자 차카타 파하"}
    assert gn.entry_excerpt(e, 12) == "가나다 라마바 사아자…"
    assert gn.entry_excerpt(e, 9) == "가나다 라마바…"  # 단어 중간에서 자르지 않습니다.


def test_excerpt_drops_wordpress_more_marker():
    assert gn.entry_excerpt({"summary": "본문입니다 [&#8230;]"}, 100) == "본문입니다"
    assert gn.entry_excerpt({"summary": "본문입니다 […]"}, 100) == "본문입니다"


def test_excerpt_empty_or_disabled():
    assert gn.entry_excerpt({}, 100) == ""
    assert gn.entry_excerpt({"summary": None}, 100) == ""
    assert gn.entry_excerpt({"summary": "내용"}, 0) == ""


def test_excerpt_falls_back_to_description():
    assert gn.entry_excerpt({"description": "설명"}, 100) == "설명"


def test_section_includes_escaped_excerpt_line():
    e = {
        "title": "세미나",
        "link": "https://x/1/",
        "summary": "<p>연사: A &amp; B &lt;초청&gt; (~12/10)</p>",
    }
    assert _section(e) == "> *세미나*\n> 연사: A &amp; B &lt;초청&gt; (～12/10)"


def test_section_without_summary_has_no_excerpt_line():
    assert _section({"title": "공지", "link": "https://x/1/"}) == "> *공지*"


def test_excerpt_can_be_disabled(monkeypatch):
    monkeypatch.setattr(gn, "_SLACK_EXCERPT_CHARS", 0)
    assert _section({"title": "공지", "summary": "본문"}) == "> *공지*"


def test_ten_long_items_stay_within_slack_section_limit():
    long = "가" * 5000
    e = {"title": "제목" * 50, "link": "https://x/1/", "summary": long}
    assert len(_section(e)) < 3000  # Slack section text 최대 3000자
