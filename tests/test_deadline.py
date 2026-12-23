"""본문에서 신청·접수 기한을 찾아 보여 주는 기능 테스트(문장은 실제 공지에서 가져옴)."""

from __future__ import annotations

import pytest

import gsai_notifier as gn


def _post(body: str, summary: str = "다음과 같이 안내합니다.") -> dict:
    return {
        "id": "a",
        "link": "https://gsai.snu.ac.kr/1/",
        "title": "제목",
        "summary": summary,
        "content": [{"type": "text/html", "value": body}],
    }


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("<p>▶ 제출기한:&nbsp;2026.12.21(월)</p>", "제출기한: 2026.12.21(월)"),
        (
            "지원서 접수기간 : 2026. 11. 16.(월) ~ 11. 27.(금)",
            "접수기간: 2026. 11. 16.(월) ~ 11. 27.(금)",
        ),
        (
            "접수기간: 2026. 8. 18.(화) 10:00 ~ 9. 2.(수) 23:59",
            "접수기간: 2026. 8. 18.(화) 10:00 ~ 9. 2.(수) 23:59",
        ),
        ("제출기한 및 방법: 2026. 10. 1.(목)까지 메일", "제출기한: 2026. 10. 1.(목)"),
        ("신청기한: ~ 2026. 11. 15.(일) 자정", "신청기한: ~ 2026. 11. 15.(일) 자정"),
        ("신청기한: 1차: 2026. 8. 14.(금) 2차: 9. 4.(금)", "신청기한: 1차: 2026. 8. 14.(금)"),
        ("모집기한: 2026년 10월 30일까지", "모집기한: 2026년 10월 30일"),
        # 지급 기간(지원기간)은 건너뛰고 진짜 기한을 찾습니다.
        (
            "지원기간: 2027. 3. 1. ~ 2028. 2. 28. 신청기한: 2026. 12. 1.(화)",
            "신청기한: 2026. 12. 1.(화)",
        ),
    ],
)
def test_finds_labelled_deadline(body, expected):
    assert gn.entry_deadline(_post(body)) == expected


@pytest.mark.parametrize(
    "body",
    [
        "세미나를 진행합니다.",
        "일시: 2026. 12. 29.(화) 10:00",
        # 끝나는 날을 해석하지 못하면 시작일을 마감처럼 보여 주지 않습니다.
        "신청기간: 2026. 10. 1.(목) ~ 15.(목)",
        "접수기간: 2026. 3. 16.(월)부터 6. 5.(금)까지",
        "신청기간: 2026. 12. 1.(화) ~ 별도 공지",
        "신청기한: 2026. 10. 1.(목) ~ 15.(목)",
        "신청기한: 2026. 10. 1.(목)부터 상시",
    ],
)
def test_uncertain_or_absent_deadline_is_not_shown(body):
    assert gn.entry_deadline(_post(body)) == ""


def test_body_missing_or_malformed():
    assert gn.entry_deadline({"title": "t"}) == ""
    assert gn.entry_deadline({"content": [None, {"value": None}], "summary": 3}) == ""
    assert gn.entry_deadline({"summary": "신청기한: 2026. 12. 1."}) == "신청기한: 2026. 12. 1."


def _section(entry: dict) -> str:
    payload = gn.format_slack_payload(
        "T", [entry], feed_url="https://x/feed/", site_url="", index=1, total=1
    )
    return next(
        b["text"]["text"] for b in payload["attachments"][0]["blocks"] if b["type"] == "section"
    )


def test_slack_shows_deadline_line_with_safe_tilde():
    text = _section(_post("접수기간: 2026. 11. 16.(월) ~ 11. 27.(금)"))
    assert "\n> ⏰ 접수기간: 2026. 11. 16.(월) ～ 11. 27.(금)\n> 다음과" in text
    assert "~" not in text


def test_slack_does_not_repeat_deadline_already_in_excerpt():
    body = "신청기한: 2026. 12. 11.(금) 18시까지"
    assert "⏰" not in _section(_post(body, summary=body))


def test_notion_has_deadline_line(monkeypatch):
    calls: list[list] = []

    class FakeClient:
        def __init__(self, **_kw):
            self.blocks = self
            self.children = self

        def append(self, *, block_id, children):
            calls.append(children)

    monkeypatch.setattr(gn, "Client", FakeClient)
    gn.send_to_notion(
        token="t",
        page_id="0123456789abcdef0123456789abcdef",
        feed_title="T",
        items=[_post("제출기한: 2026.12.21(월)")],
        dry_run=False,
    )
    assert "⏰ 제출기한: 2026.12.21(월)" in str(calls)
