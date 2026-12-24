"""Pytest configuration for the gsai_notifier test suite.

목표: 이 저장소를 어떤 위치에서 pytest로 실행하더라도 `import gsai_notifier`가
성공하도록 보장합니다. feedparser/requests/dotenv/notion_client가
없어도 모듈을 import할 수 있으므로, 아래 stub 주입은 방어적 fallback으로만 둡니다.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

# gsai_notifier는 import할 때 설정을 읽습니다. 개발자의 실제 .env나 셸 변수가 테스트에 섞이지 않게
# import 전에 없는 파일을 가리키고, 관련 변수를 지웁니다.
os.environ["ENV_FILE"] = str(Path(__file__).resolve().parent / "no-such.env")
for _name in (
    "HTTP_RETRIES",
    "HTTP_BACKOFF",
    "HTTP_BACKOFF_MAX",
    "SLACK_EXCERPT_CHARS",
    "FEED_EXTRA_PAGES",
    "FEED_PUBDATE_IS_KST",
    "USER_AGENT",
    "QUIET_HOURS",
):
    os.environ.pop(_name, None)

# 저장소 루트를 sys.path에 올려 `import gsai_notifier`가 해석되도록 합니다.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _install_stub_modules() -> None:
    """third-party 런타임 의존성의 최소 stub을 sys.modules에 주입합니다.

    순수 로직 테스트는 IO 함수를 호출하지 않으므로 import만 만족시키면 됩니다.
    """
    if "feedparser" not in sys.modules:
        feedparser = types.ModuleType("feedparser")
        feedparser.FeedParserDict = dict  # type: ignore[attr-defined]

        def _parse(*_args, **_kwargs):  # pragma: no cover - placeholder
            raise RuntimeError("feedparser stub: parse는 테스트에서 호출되지 않습니다.")

        feedparser.parse = _parse  # type: ignore[attr-defined]
        sys.modules["feedparser"] = feedparser

    if "requests" not in sys.modules:
        requests = types.ModuleType("requests")

        def _get(*_args, **_kwargs):  # pragma: no cover - placeholder
            raise RuntimeError("requests stub: get은 테스트에서 호출되지 않습니다.")

        def _post(*_args, **_kwargs):  # pragma: no cover - placeholder
            raise RuntimeError("requests stub: post는 테스트에서 호출되지 않습니다.")

        requests.get = _get  # type: ignore[attr-defined]
        requests.post = _post  # type: ignore[attr-defined]
        sys.modules["requests"] = requests

    if "dotenv" not in sys.modules:
        dotenv = types.ModuleType("dotenv")

        def _load_dotenv(*_args, **_kwargs):  # pragma: no cover - placeholder
            return False

        dotenv.load_dotenv = _load_dotenv  # type: ignore[attr-defined]
        sys.modules["dotenv"] = dotenv

    if "notion_client" not in sys.modules:
        notion_client = types.ModuleType("notion_client")

        class _Client:  # pragma: no cover - placeholder
            def __init__(self, *_args, **_kwargs):
                raise RuntimeError("notion_client stub: 테스트에서 호출되지 않습니다.")

        notion_client.Client = _Client  # type: ignore[attr-defined]
        sys.modules["notion_client"] = notion_client


try:  # 직접 import가 가능하면 그대로 사용합니다.
    import gsai_notifier  # noqa: F401
except ImportError:  # pragma: no cover - 방어적 fallback
    _install_stub_modules()
    import gsai_notifier  # noqa: F401


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_from_github_actions(monkeypatch):
    """CI(GitHub Actions)에서 테스트가 실제 실행 요약/표시를 건드리지 않게 합니다.

    run_once는 GITHUB_STEP_SUMMARY에 결과표를 쓰고 GITHUB_ACTIONS=true면 ::error:: 표시를
    출력합니다. 이 변수들이 필요한 테스트는 직접 설정합니다.
    """
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.fixture(autouse=True)
def _no_real_io(monkeypatch, tmp_path):
    """코드가 망가져도 테스트가 실제 네트워크나 저장소 파일을 건드리지 못하게 합니다."""

    def blocked(*_args, **_kwargs):
        raise AssertionError("테스트가 실제 네트워크를 쓰려 했습니다")

    monkeypatch.setattr(gsai_notifier.requests, "get", blocked)
    monkeypatch.setattr(gsai_notifier.requests, "post", blocked)
    monkeypatch.setattr(gsai_notifier, "Client", blocked)
    monkeypatch.chdir(tmp_path)
