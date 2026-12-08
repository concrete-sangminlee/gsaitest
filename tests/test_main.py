"""진입점(main)과 DRY_RUN 출력 테스트."""

from __future__ import annotations

import gsai_notifier as gn


def test_main_config_error_returns_1_and_is_visible(monkeypatch, tmp_path, capsys):
    """시크릿 누락 같은 설정 오류는 종료 코드 1, 그리고 실행 페이지에 오류·요약으로 보입니다."""
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(gn, "load_dotenv", None)
    for name in ("SLACK_WEBHOOK_URL", "DRY_RUN", "QUIET_HOURS"):
        monkeypatch.delenv(name, raising=False)

    assert gn.main() == 1
    out = capsys.readouterr()
    assert "::error::설정 오류: SLACK_WEBHOOK_URL이 필요합니다" in out.out
    assert "[config error]" in out.err
    assert "❌ 설정 오류" in summary.read_text(encoding="utf-8")


def test_main_runs_once_with_loaded_config(monkeypatch):
    monkeypatch.setattr(gn, "load_dotenv", None)
    monkeypatch.setenv("DRY_RUN", "true")
    seen = []
    monkeypatch.setattr(gn, "run_once", lambda cfg: seen.append(cfg) or 7)
    assert gn.main() == 7
    assert seen and seen[0].dry_run is True


def test_dry_run_prints_readable_text_without_slack_escapes(capsys):
    payload = gn.format_slack_payload(
        "장학/국제 Archives - 협동과정 인공지능 전공",
        [{"title": "A & B <공지>", "link": "https://x/1/", "summary": "기한 &amp; 장소"}],
        feed_url="f",
        site_url="https://x/",
        index=1,
        total=1,
    )
    gn.send_to_slack("unused", payload, dry_run=True)
    out = capsys.readouterr().out
    assert "📢 장학/국제 새 글" in out
    assert "A & B <공지>" in out and "&amp;" not in out
    assert "[ 확인하기 ]" not in out  # 버튼은 섹션 accessory라 출력하지 않음
    assert "[ 📋 전체 글 보기 ]" in out
