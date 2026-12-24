"""gsai_notify.yml의 안전장치가 빠지지 않도록 텍스트 기반으로 검사합니다.

워크플로우는 이 저장소에서 실행해 볼 수 없으므로, 중복/누락을 막는 설정이
실수로 지워지면 바로 테스트가 실패하도록 합니다. (PyYAML은 dev 의존성에 없어
텍스트로 검사합니다.)
"""

from __future__ import annotations

import re
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "gsai_notify.yml"


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _step_block(name: str) -> str:
    lines = _text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == f"- name: {name}")
    indent = len(lines[start]) - len(lines[start].lstrip())
    block = [lines[start]]
    for ln in lines[start + 1 :]:
        if ln.strip() and len(ln) - len(ln.lstrip()) <= indent:
            break
        block.append(ln)
    return "\n".join(block)


def test_commit_step_runs_even_if_notifier_failed():
    """알림 단계가 실패해도 커밋해야 그 실행에서 보낸 글이 다시 가지 않습니다."""
    block = _step_block("Commit state.json (if changed)")
    m = re.search(r"^\s+if:\s*(.+)$", block, re.MULTILINE)
    assert m, "commit 단계에 if: 조건이 없습니다"
    # "always() && success()"처럼 조건이 덧붙으면 실패한 실행에서 커밋이 빠집니다.
    assert re.fullmatch(r"(\$\{\{\s*)?always\(\)(\s*\}\})?", m.group(1).strip())


def test_commit_step_detects_untracked_state_file():
    block = _step_block("Commit state.json (if changed)")
    assert "git add state.json" in block
    assert "git diff --cached --quiet -- state.json" in block
    assert block.index("git add state.json") < block.index("git diff --cached")


def test_push_is_retried_with_rebase():
    block = _step_block("Commit state.json (if changed)")
    assert "git push origin HEAD:main" in block
    assert "git pull --rebase -X theirs origin main" in block


def test_runs_are_serialized():
    text = _text()
    assert re.search(r"^concurrency:\s*$", text, re.MULTILINE)
    assert re.search(r"^\s+cancel-in-progress:\s*false\s*$", text, re.MULTILINE)


def test_checkout_reads_latest_main():
    """대기하던 실행이나 Re-run이 오래된 state.json으로 돌지 않도록 합니다."""
    block = _step_block("Checkout")
    assert re.search(r"^\s+ref:\s*main\s*$", block, re.MULTILINE)


def test_job_has_timeout():
    assert re.search(r"^\s+timeout-minutes:\s*\d+\s*$", _text(), re.MULTILINE)


def _env_expr(name: str) -> str:
    m = re.search(rf"^\s+{name}:\s*(.+)$", _text(), re.MULTILINE)
    assert m, f"{name}가 워크플로우에 없습니다"
    return m.group(1)


def test_quiet_hours_are_opt_in_and_never_apply_to_manual_runs():
    """조용한 시간은 기본으로 꺼져 있고(저장소 변수로만 켬), 수동 실행에는 적용하지 않습니다.

    예약 실행이 하루 2~3회뿐이라 하드코딩된 조용한 시간이 지연을 두 배로 늘렸습니다.
    """
    expr = _env_expr("QUIET_HOURS")
    assert "vars.QUIET_HOURS" in expr
    assert not re.search(r"'\d+-\d+'", expr), "조용한 시간을 하드코딩하지 않습니다"
    assert "github.event_name == 'schedule'" in expr
    assert "github.event.inputs.trigger == 'external'" in expr


def test_external_trigger_input_exists():
    """외부 스케줄러가 workflow_dispatch(trigger=external)로 정시 실행을 걸 수 있어야 합니다."""
    text = _text()
    assert re.search(r"^\s+trigger:\s*$", text, re.MULTILINE)
    assert re.search(r"options:\s*\[manual, external\]", text)
    assert re.search(r"default:\s*manual", text)


def test_external_runs_do_not_send_test_items():
    """처음 보는 피드에 최신 글을 시험 전송하는 것은 사람이 누른 수동 실행뿐입니다."""
    expr = _env_expr("INITIAL_NOTIFY_COUNT")
    assert "github.event_name == 'workflow_dispatch'" in expr
    assert "github.event.inputs.trigger != 'external'" in expr


def test_schedule_is_many_separate_daily_entries():
    """하루 한 번짜리 예약 여러 줄이 하루 전체에 고르게 있어야 합니다.

    한 줄짜리 반복 예약("23 * * * *")은 하루 2.5번만 돌았고,
    따로 적은 예약은 늦더라도 하나도 빠지지 않았습니다(2026-09~12 실측).
    """
    crons = re.findall(r'^\s+- cron:\s*"([^"]+)"', _text(), re.MULTILINE)
    assert len(crons) >= 8
    hours = []
    for cron in crons:
        m = re.fullmatch(r"(\d+) (\d+) \* \* \*", cron)
        assert m, f"하루 한 번짜리 예약이 아닙니다: {cron}"
        assert m.group(1) != "0", f"정각은 붐빕니다: {cron}"
        hours.append(int(m.group(2)))
    assert len(set(hours)) == len(hours)
    hours.sort()
    gaps = [(b - a) % 24 for a, b in zip(hours, hours[1:] + hours[:1], strict=True)]
    assert max(gaps) <= 3


def test_no_unpinned_third_party_actions():
    """제3자 액션은 커밋 SHA로 고정해야 합니다(GitHub 공식 actions/* 는 태그 허용).

    태그는 액션 작성자가 언제든 옮길 수 있어, 탈취되면 이 저장소의 쓰기 권한과
    SLACK_WEBHOOK_URL 같은 비밀값이 위험해집니다. 실제로 쓰던 제3자 keepalive 액션은
    GitHub에 의해 저장소가 차단되어 9월부터 매번 실패하고 있었습니다.
    """
    workflows = WORKFLOW.parent
    offenders = []
    for path in sorted(workflows.glob("*.y*ml")):
        for ref in re.findall(
            r"^\s*-?\s*uses:\s*([^\s#]+)", path.read_text(encoding="utf-8"), re.M
        ):
            name, _, version = ref.partition("@")
            if name.startswith("actions/") or name.startswith("./"):
                continue
            if not re.fullmatch(r"[0-9a-f]{40}", version):
                offenders.append(f"{path.name}: {ref}")
    assert offenders == []


def test_requirements_pin_every_installed_package():
    """requirements.txt는 간접 의존성까지 전부 `==`로 고정합니다.

    적지 않은 패키지는 실행할 때마다 최신 버전이 설치됩니다. 2026-12에는 3주 동안 네 번
    (idna, urllib3, feedparser-sgmllib) 바뀌어, CI를 거치지 않은 버전이 webhook·토큰·push
    권한을 가진 운영 실행에 들어왔습니다. 이 테스트가 실패하면 메시지에 나온 패키지를
    `이름==버전` 한 줄로 requirements.txt에 추가하세요(버전은 `pip freeze`로 확인).
    """
    from importlib import metadata

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    path = WORKFLOW.parent.parent.parent / "requirements.txt"
    lines = [ln.split("#")[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    reqs = [Requirement(ln) for ln in lines if ln]
    loose = [str(r) for r in reqs if [s.operator for s in r.specifier] != ["=="]]
    assert not loose, f"버전을 ==로 고정하지 않은 줄: {loose}"

    pinned = {canonicalize_name(r.name) for r in reqs}
    todo = [canonicalize_name(r.name) for r in reqs if r.marker is None or r.marker.evaluate()]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            requires = metadata.requires(name) or []
        except metadata.PackageNotFoundError:  # 설치하지 않은 환경에서는 확인할 수 없습니다.
            continue
        for raw in requires:
            dep = Requirement(raw)
            if dep.marker is None or dep.marker.evaluate({"extra": ""}):
                todo.append(canonicalize_name(dep.name))
    missing = sorted(seen - pinned)
    assert not missing, f"requirements.txt에 고정되지 않은 간접 의존성: {missing}"


def test_install_step_does_not_upgrade_tools_on_the_fly():
    """운영 실행이 커밋 없이 다른 버전을 받아 오지 않도록 설치 단계에 --upgrade를 두지 않습니다."""
    block = _step_block("Install dependencies")
    assert "pip install -r requirements.txt" in block
    assert "--upgrade" not in block


def test_notifier_writes_the_file_the_commit_step_commits():
    """다른 파일에 쓰면 기준점이 저장되지 않아, 실행은 모두 초록인데 알림이 영영 오지 않습니다."""
    assert _env_expr("STATE_FILE").strip().strip("\"'") == "state.json"
    assert "git add state.json" in _text()


def test_concurrency_group_is_one_fixed_name():
    """실행마다 이름이 다르면 겹친 실행이 같은 글을 두 번 보냅니다."""
    m = re.search(r"^concurrency:\s*\n\s+group:\s*(\S+)\s*$", _text(), re.MULTILINE)
    assert m and "${{" not in m.group(1)


def test_workflow_may_push_state():
    assert re.search(r"^permissions:\s*\n\s+contents:\s*write\s*$", _text(), re.MULTILINE)


def test_env_expressions_resolve_to_the_documented_values():
    assert _env_expr("INITIAL_NOTIFY_COUNT").strip().endswith("&& '1' || '0' }}")
    assert _env_expr("QUIET_HOURS").strip().endswith("&& vars.QUIET_HOURS || '' }}")
    assert _env_expr("ON_STATE_MISS").strip().strip("\"'") == "skip"
