"""여러 테스트가 함께 쓰는 가짜 피드·설정·상태 파일 도우미."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import gsai_notifier as gn


class FakeParsed:
    """feedparser.parse 결과를 흉내내는 가벼운 객체(.feed는 dict, .entries는 글 목록)."""

    def __init__(self, entries, *, title="테스트 피드", link="https://example.com"):
        self.feed = {"title": title, "link": link}
        self.entries = entries


def make_config(state_file: Path, **overrides) -> gn.Config:
    """테스트용 Config. 실제 네트워크는 conftest의 _no_real_io가 막습니다."""
    params: dict[str, Any] = {
        "slack_webhook_url": "https://hooks.slack.com/x",
        "feed_urls": ["https://feed.a/"],
        "state_file": state_file,
        "initial_notify_count": 0,
        "max_items_per_message": 10,
        "on_state_miss": "skip",
        "verify_ssl": True,
        "dry_run": False,
        "notion_token": None,
        "notion_page_id": None,
    }
    return gn.Config(**(params | overrides))


def install_feeds(monkeypatch, mapping: dict) -> None:
    """fetch_feed가 URL별로 정해 둔 결과를 돌려주게 합니다(예외 객체면 발생시킴)."""

    def fake_fetch(url, *, verify_ssl):
        if url not in mapping:
            if "paged=" in url:  # WordPress는 없는 페이지에 404를 줍니다.
                raise RuntimeError(f"피드에 항목이 없습니다: {url}")
            pytest.fail(f"테스트가 준비하지 않은 주소를 요청했습니다: {url}")
        result = mapping[url]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(gn, "fetch_feed", fake_fetch)


def read_state(state_file: Path) -> dict:
    return json.loads(state_file.read_text(encoding="utf-8"))
