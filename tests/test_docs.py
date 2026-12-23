"""문서가 코드와 어긋나지 않도록 검사합니다.

코드가 읽는 설정 변수가 env.example과 README.md에 모두 적혀 있어야 사용자가 존재를 알 수 있습니다.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 실행 환경(GitHub Actions)이 넣어 주는 값이라 사용자가 설정하지 않습니다.
_RUNTIME_ONLY = {
    "GITHUB_ACTIONS",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_SERVER_URL",
    "GITHUB_REPOSITORY",
    "GITHUB_RUN_ID",
}


def _env_vars_read_by_code() -> set[str]:
    src = (ROOT / "gsai_notifier.py").read_text(encoding="utf-8")
    names = set(re.findall(r'os\.(?:getenv|environ\.get)\(\s*"([A-Z][A-Z0-9_]*)"', src))
    names |= set(re.findall(r'os\.environ\[\s*"([A-Z][A-Z0-9_]*)"\s*\]', src))
    return names - _RUNTIME_ONLY


def test_scan_finds_known_variables():
    """정규식이 고장 나 빈 집합을 돌려주면 아래 검사가 무의미해지므로 확인합니다."""
    names = _env_vars_read_by_code()
    assert {"SLACK_WEBHOOK_URL", "FEED_URLS", "USER_AGENT", "FEED_EXTRA_PAGES"} <= names


def test_every_env_var_is_in_env_example():
    text = (ROOT / "env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]*)=", text, re.MULTILINE))
    missing = _env_vars_read_by_code() - documented
    assert not missing, f"env.example에 없는 설정 변수: {sorted(missing)}"


def test_every_env_var_is_in_readme():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = {n for n in _env_vars_read_by_code() if f"`{n}`" not in text}
    assert not missing, f"README.md에 없는 설정 변수: {sorted(missing)}"


def test_readme_links_existing_changelog():
    assert "(CHANGELOG.md)" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert (ROOT / "CHANGELOG.md").exists()
