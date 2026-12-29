# GSAI 새 글 Slack 알림 봇

[![CI](https://github.com/concrete-sangminlee/gsaitest/actions/workflows/ci.yml/badge.svg)](https://github.com/concrete-sangminlee/gsaitest/actions/workflows/ci.yml)
[![GSAI Notifier](https://github.com/concrete-sangminlee/gsaitest/actions/workflows/gsai_notify.yml/badge.svg)](https://github.com/concrete-sangminlee/gsaitest/actions/workflows/gsai_notify.yml)

서울대 GSAI(`gsai.snu.ac.kr`)의 게시판 7곳과 전체 피드를 살펴 **새 글이 올라오면 Slack 채널로 알려 주는 봇**입니다.
WordPress RSS 피드를 주기적으로 읽고, 이미 보낸 글은 `state.json`에 기록해 **한 번만** 보냅니다.
Notion 페이지에도 함께 남길 수 있습니다(선택). GitHub Actions에서 서버 없이 돌아갑니다.

> **알림은 얼마나 빨리 오나요?** GitHub의 예약 실행으로 약 2시간마다 확인합니다(실측 평균 2.0시간, 최대
> 3.8시간). GitHub이 시각을 보장하지는 않으므로 더 빨리 받으려면
> [외부 스케줄러로 정시 실행](#외부-스케줄러로-정시-실행-선택-약-5분)을 설정하세요(약 5분, 무료).

**목차** — [Slack 메시지](#slack-메시지) · [시작하기](#시작하기) · [동작 방식](#동작-방식) ·
[운영](#운영) · [설정 변수](#설정-변수) · [개발](#개발) · [문제 해결](#문제-해결) · [변경 이력](CHANGELOG.md)

## Slack 메시지

```text
📢 2027학년도 1학기 대학원생 교내장학금 신청 안내        ← 맨 위 한 줄 = 푸시 알림 문구(첫 글 제목)
┃ 📢 협동과정 인공지능 전공 새 글                        ← 글을 보낸 피드(보통 전체 피드라서 사이트 이름)
┃ 🔔 1건의 새로운 글
┃ > *2027학년도 1학기 대학원생 교내장학금 신청 안내*  [확인하기]
┃ > 🏷️ 장학/국제  ·  📅 2026. 11. 20                    ← 글의 게시판(WordPress 카테고리)
┃ > ⏰ 신청기간: 2026. 11. 23.(월) ～ 2026. 12. 11.(금) 18:00 ← 본문에서 찾은 신청·접수 기한
┃ > (기존에 교내장학금 장학생으로 선정되었을 때 보전해…   ← 본문 앞부분(인사말을 뺀 120자)
┃ [📋 전체 글 보기]
┃ 🏫 GSAI Notice Bot ｜ 2026. 11. 20  17:05 KST           ← 보낸 시각
```

- 같은 글이 전체 피드와 게시판 피드에 함께 올라와도 한 번만 보내며, 보통 전체 피드에서 먼저
  보내집니다. 그래서 글마다 🏷️로 게시판을 표시합니다.
- 세미나의 연사·주제, 공지의 신청 기한처럼 판단에 필요한 정보는 제목이 아니라 본문에 있어,
  본문 앞부분을 한 줄 붙입니다(`SLACK_EXCERPT_CHARS`, 기본 120자, 0이면 끔). 제목을
  되풀이하는 첫 문장("…을 아래와 같이 안내하오니 … 바랍니다.")은 건너뛰고 그다음부터 보여 줍니다.
  날짜가 든 문장과 세미나 글은 그대로 둡니다.
- 신청·접수·제출 기한은 본문 뒤쪽에 있는 경우가 많아 본문 전체에서 찾아 ⏰로 보여 줍니다. 앞부분에
  이미 보이거나, 끝나는 날이 확실하지 않거나, 기한이 연장·변경되었거나 더 이른 기한이 함께 적힌
  글이면 표시하지 않습니다. 기한이 여러 개면 첫 번째만 나오므로 신청 전에는 원문을 확인하세요.
- 세미나는 일시·장소가 포스터에만 있는 경우가 많아, 세미나 게시판 글과 본문이 이미지뿐인 글에는 첫
  이미지를 함께 보여 줍니다. 메시지당 1장이라, 이미지가 붙는 글이 여럿이면 메시지를 나눠 보냅니다.
  Slack이 이미지를 받지 못하면 이미지 없이 보냅니다. Notion에는 이미지 링크를 남깁니다.
- 제목의 `&`, `<`, `>`는 Slack 규칙대로 이스케이프합니다(`<!channel>` 같은 문자열이 전체 알림이
  되지 않도록). 굵게 표시 안의 `~`, `*`는 서식이 깨지지 않도록 `～`, `＊`로 바꿉니다.
- Slack이 메시지를 거부하면(4xx) 서식 없는 단순 메시지로 한 번 더 보냅니다.

## 시작하기

### 1. Slack Incoming Webhook 만들기

1. Slack 앱에서 **Incoming Webhooks**를 켭니다.
2. 알림을 받을 채널을 골라 **Webhook URL**을 만듭니다.
3. URL을 복사해 둡니다. 비밀값이므로 저장소·로그·채팅에 붙여 넣지 마세요.

### 2. GitHub Actions에 등록

1. 저장소 **Settings → Secrets and variables → Actions → Secrets**에 `SLACK_WEBHOOK_URL`을 추가합니다.
   Notion에도 남기려면 `NOTION_TOKEN`, `NOTION_PAGE_ID`도 추가합니다(선택).
2. Actions 탭 왼쪽 목록에서 **GSAI RSS → Slack Notify**를 고른 뒤 **Run workflow**로 한 번 실행합니다.
   - 저장소를 복사해 새로 설치했다면 **먼저 `state.json`을 지워 커밋하고 바로 실행**하세요. 수동 실행은
     기준점이 없는 게시판마다 최신 글 1건(최대 8건)을 시험 삼아 보내므로, Slack에 메시지가 오면 설정이
     끝난 것입니다. (예약 실행이 먼저 돌면 기준점만 저장되어 시험 전송이 없습니다.)
   - `state.json`을 그대로 두면 새 글이 있을 때만 보냅니다. 새 글이 없으면 실행은 초록이고 요약에
     `➖ 새 글 없음`만 나오며, Slack에는 아무것도 보내지 않으므로 Webhook이 맞는지는 확인되지 않습니다.
     이미 운영 중인 저장소의 `state.json`은 지우지 마세요(지난 글이 채널에 다시 올라갑니다).
3. 이후에는 약 2시간마다 예약 실행이 돕니다. 더 빨리 받으려면 아래 외부 스케줄러를 설정하세요.

### 외부 스케줄러로 정시 실행 (선택, 약 5분)

GitHub의 예약 실행(`schedule`)은 시각이 보장되지 않습니다. 이 저장소에서 실측한 결과:

| 예약 방식 | 실제 실행 |
|---|---|
| 하루 3회 고정 시각 (11월 초) | 평균 7~9시간 늦게, 하루 3회 — 19:13 예약분이 새벽 1~7시에 실행 |
| 매시간 한 줄 (11/26~12/02) | 5~19시간 간격, 하루 약 2.7회 |
| 매시간 한 줄 (12/02~12/08) | 6~26시간 간격, 평균 10.7시간 |
| 매시간 한 줄 (12/08~12/16) | 11~21시간 간격, 평균 15.4시간 |
| 매시간 한 줄 (12/16~12/22) | 3~11.5시간 간격, 평균 5.8시간 |
| **하루 한 번짜리 12줄 (12/23~12/29, 지금 방식)** | **0.7~3.8시간 간격, 평균 2.0시간, 하루 10~12회(74회 모두 성공)** |

매시간 한 줄로 예약하면 오히려 덜 돌았습니다(밀리는 동안의 회차가 건너뛰어지는 것으로 보입니다). 하루 한 번짜리 예약을
여러 줄로 나눠 적으면 늦더라도 거의 빠지지 않습니다. 그래서 **12개를 2시간 간격으로** 나눠 둡니다.

`workflow_dispatch`로 건 실행은 밀리지 않고 바로 시작합니다. 그래서 `schedule`은 안전망으로 두고,
외부 스케줄러가 실행을 걸게 합니다.

1. **GitHub 토큰 만들기** — GitHub → Settings → Developer settings → Personal access tokens →
   **Fine-grained tokens** → Generate new token
   - Repository access: **Only select repositories** → 이 저장소만
   - Permissions → Repository permissions → **Actions: Read and write** (이것만)
   - 만료일을 정하고(최대 1년), 만료 전에 새로 만들어 2번의 값을 바꿔 주세요.
2. **[cron-job.org](https://cron-job.org)** (무료) 등에서 작업 만들기
   - URL: `https://api.github.com/repos/<소유자>/<저장소>/actions/workflows/gsai_notify.yml/dispatches`
   - Method: **POST**, 실행 간격: **30분** 권장(대학 서버에 부담을 주지 않는 선)
   - Headers:
     - `Authorization: Bearer <1번 토큰>`
     - `Accept: application/vnd.github+json`
     - `X-GitHub-Api-Version: 2022-11-28`
   - Body: `{"ref":"main","inputs":{"trigger":"external"}}`
   - 성공하면 GitHub이 **204**를 돌려주고, Actions 탭에 실행이 바로 생깁니다.

`trigger: external` 실행은 예약 실행과 똑같이 동작합니다(처음 보는 게시판에 시험 전송 안 함).
실행이 잦아져도 커밋은 늘지 않고(바뀐 것이 없으면 `state.json`을 쓰지 않음), 겹쳐 불려도
`concurrency`로 한 번에 하나씩만 돕니다.

### 직접 실행 (로컬·서버)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env            # SLACK_WEBHOOK_URL 등 값 채우기

DRY_RUN=true INITIAL_NOTIFY_COUNT=2 python gsai_notifier.py   # 최신 글 2건을 콘솔에만 출력(기록 안 남김)
INITIAL_NOTIFY_COUNT=1 python gsai_notifier.py                # 첫 실행: 최신 글 1건을 Slack으로 시험 전송
python gsai_notifier.py                                       # 이후: 새 글만 전송
```

서버의 cron으로 돌린다면 30분 간격이면 충분합니다. 더 자주 부르면 대학 서버에 부담이 되고
방화벽(WAF)이 봇으로 보고 막을 수 있습니다.

```cron
*/30 * * * * cd /path/to/repo && .venv/bin/python gsai_notifier.py >> cron.log 2>&1
```

## 동작 방식

```text
 예약(하루 12회) / 외부 스케줄러 / 수동
               │
               ▼
 ┌──────────────────────────┐  (1) 피드 8개 조회          ┌────────────────┐
 │ gsai_notifier.py         │ ──────────────────────────► │ gsai.snu.ac.kr │
 │ (GitHub Actions)         │                             └────────────────┘
 │                          │  (2) state.json과 비교해 새 글만 골라
 │                          │  (3) 전송 ───────────────► Slack (+ Notion, 선택)
 └────────────┬─────────────┘
              │ (4) 보낸 글을 기록하고, 바뀐 경우에만 state.json 커밋
              ▼
        state.json (저장소)
```

### 중복·누락을 막는 장치

| 장치 | 역할 | 보관 |
|---|---|---|
| `last_id` | 피드별 "마지막으로 본 글". 이 글 이후만 새 글로 봅니다 | 영구 |
| 이전 페이지 읽기 | 기준 글이 최신 10개 밖으로 밀려나면 `?paged=2`부터 최대 3페이지 더 읽습니다. 평소에는 추가 요청이 없습니다 | - |
| `last_published` | 그 시점 피드의 최신 발행 시각. 기준 글이 삭제되어도 발행 시각으로 새 글을 복구합니다 | 영구 |
| `sent_articles` | 보낸 글을 기록해 피드 간·실행 간 중복 전송을 막습니다 | 400일 |

- **글 식별**: 글은 **글 번호 주소**(`https://gsai.snu.ac.kr/18486/`)로 구별합니다. 이 사이트의 RSS
  `guid`는 제목을 앞 30자에서 자른 주소라, 앞부분이 같은 두 글이 같은 값을 가져 새 글이 누락될 수
  있기 때문입니다. 글 번호 주소가 없는 피드에서는 `guid`를 쓰고, 예전 `guid` 형식의 기준점도 알아봅니다.
  막 올라온 글은 한동안 `/?p=18674`로 나오다가 `/18674/`로 바뀌므로, 두 주소를 같은 글로 봅니다.
- **방화벽**: 학교 방화벽은 봇 형식 User-Agent에 HTTP 200으로 차단 페이지를 돌려줍니다. 그래서 브라우저
  형식 User-Agent를 쓰고, 글이 0개인 응답이 차단 페이지면 실패로 처리합니다(조용히 넘어가지 않음).
- **발행 시각 보정**: 이 사이트의 RSS 발행 시각(`pubDate`)은 한국 시각을 UTC(`+0000`)로 잘못 표시합니다
  (글 페이지의 `article:modified_time`과 대조해 13개 글 모두 정확히 9시간 차이, 2026-12 확인). 그래서
  Slack·Notion에 보여 줄 때는 그대로 한국 시각으로 씁니다(`FEED_PUBDATE_IS_KST=true`). 모든 글이 같은
  만큼 밀려 있어 글끼리 비교하는 로직은 영향이 없습니다. 사이트가 고치면 `false`로 끄세요.

### 실패했을 때

- **부분 실패**(피드 하나 장애, Slack 일부 전송 실패): 보낸 글은 메시지 단위로 즉시 기록되고
  `state.json`은 피드마다 저장되며, 커밋 단계는 알림 단계가 실패해도 실행됩니다. 다음 실행은 남은
  글만 보냅니다. 실행은 빨간색으로 남아 장애가 보입니다.
- **오래가는 장애**: 게시판을 12시간 넘게 계속 읽지 못하면 Slack에 한 번 알리고(어느 게시판, 원인,
  언제부터), 다시 읽히면 한 번 알립니다. 단, Webhook URL이 무효가 되었거나 예약 실행이 꺼졌거나
  `state.json`이 손상된 경우는 Slack으로 알릴 수 없어 Actions 탭에서만 보입니다.
- **실행 겹침·재실행**: `concurrency`로 한 번에 하나만 돌고, 항상 최신 `main`을 체크아웃하며,
  push가 밀리면 rebase 후 재시도합니다.
- **Slack 429**: `Retry-After`만큼(최대 30초) 기다렸다 재시도합니다. 그 밖의 일시적 오류(연결·타임아웃·5xx)는
  지수 백오프로 재시도합니다.
- **`state.json` 손상**(충돌 표식, 잘못된 JSON 등): 아무것도 보내지 않고 파일도 건드리지 않은 채
  종료 코드 4로 멈춥니다. git 기록에서 이전 버전을 복구하세요. 파일이 없을 때만 첫 실행으로 봅니다.
- **상태 파일을 쓸 수 없을 때**(서버의 권한·디스크 문제): 보낸 기록을 남길 수 없으면 같은 글을 계속
  다시 보내게 되므로, 아무것도 보내지 않고 종료 코드 4로 멈춥니다.
- 로그에는 Slack webhook URL이나 Notion 토큰·페이지 ID가 일부라도 남지 않습니다.

## 운영

### 실행 결과 보기

Actions 탭에서 실행을 열면 **요약(Summary)** 에 게시판별 결과표(✅ N건 전송 / ➖ 새 글 없음 /
❌ 원인)와 보낸 글 목록이 나옵니다. 피드 가져오기·Slack 전송 실패는 실행 페이지 상단에 **오류**로,
Notion 전송 실패는 **경고**로 표시됩니다(Notion은 부가 기능이라 실패해도 실행이 초록으로 끝나므로
경고를 확인하세요).

종료 코드: `0` 정상, `1` 설정 오류, `2` 피드 가져오기 실패, `3` Slack 전송 실패, `4` `state.json` 손상.

### 조용한 시간 (선택)

기본으로 꺼져 있습니다. 예약 실행이 하루 2~3회뿐일 때 밤 실행을 건너뛰면 지연이 두 배가 되었고
(실측: 22:38 게시 글이 8시간 → 16.5시간 뒤 도착), Slack은 채널의 일반 메시지에 기본적으로 푸시
알림을 보내지 않으며 각자 방해금지 시간을 설정할 수 있기 때문입니다.
켜려면 **Settings → Secrets and variables → Actions → Variables**에 `QUIET_HOURS=22-8`처럼 추가하세요
(KST, 끝 시각 미포함). 예약·외부 스케줄러 실행에만 적용되고, 수동 실행은 시간과 무관하게 보냅니다.

### 60일 무활동 시 예약 비활성화

GitHub은 public 저장소에 60일간 활동이 없으면 예약 실행을 끕니다. 이 봇은 새 글을 보낼 때마다
`state.json`을 커밋하므로(평소 주 2~3회) 보통 해당되지 않습니다. 꺼지면 Actions 탭에서 다시 켜면
됩니다. 외부 스케줄러로 부르는 실행은 이 제한과 무관합니다.

## 설정 변수

GitHub Actions에서는 워크플로우가 필요한 값을 정해 두었으므로 Secrets만 넣으면 됩니다.
전체 설명은 [`env.example`](env.example)에 있습니다. 표의 다른 값을 바꾸려면
`.github/workflows/gsai_notify.yml`의 `Run notifier` 단계 `env:`에 `SLACK_EXCERPT_CHARS: "80"`처럼 한 줄을
추가해 커밋하세요(저장소 Variables로 바꿀 수 있는 값은 `QUIET_HOURS`뿐입니다).

| 변수 | 설명 | 기본값 |
|---|---|---|
| `SLACK_WEBHOOK_URL` | Slack Incoming Webhook URL (비밀값, `DRY_RUN`이면 생략 가능) | - |
| `NOTION_TOKEN`, `NOTION_PAGE_ID` | Notion 페이지에도 남길 때 (비밀값, 선택) | - |
| `FEED_URLS` | 감시할 피드 URL (쉼표 구분) | 전체 피드 |
| `STATE_FILE` | 상태 파일 경로 | `.state/state.json` |
| `INITIAL_NOTIFY_COUNT` | 처음 보는 피드에서 최신 N개 전송 (0이면 기준점만 저장) | `0` |
| `MAX_ITEMS_PER_MESSAGE` | Slack 메시지 1개당 최대 글 수 (넘으면 나눠 보냄) | `10` |
| `ON_STATE_MISS` | 기준 글을 못 찾고 발행 시각으로도 복구할 수 없을 때 (`skip`/`send`) | `skip` |
| `QUIET_HOURS` | 보내지 않을 시간대, KST (예: `22-8`) | 꺼짐 |
| `SLACK_EXCERPT_CHARS` | 본문 앞부분 길이 (0이면 끔) | `120` |
| `FEED_PUBDATE_IS_KST` | 피드 발행 시각이 한국 시각을 `+0000`으로 표시하는지 | `true` |
| `FEED_EXTRA_PAGES` | 기준 글이 밀려났을 때 더 읽을 이전 페이지 수 (0이면 끔) | `3` |
| `USER_AGENT` | 피드 요청 User-Agent (봇 형식은 학교 방화벽이 막음) | 브라우저 형식 |
| `HTTP_RETRIES`, `HTTP_BACKOFF`, `HTTP_BACKOFF_MAX` | 일시적 오류 재시도 횟수·대기(초) | `3`, `0.5`, `30` |
| `VERIFY_SSL` | SSL 인증서 검증 | `true` |
| `DRY_RUN` | Slack·Notion 대신 콘솔 출력 (상태 파일도 바꾸지 않음) | `false` |
| `LOG_LEVEL` | 로그 수준 | `INFO` |
| `ENV_FILE` | 읽을 `.env` 파일 경로 | `.env` |

## 개발

```bash
pip install -r requirements.txt -r requirements-dev.txt

ruff check . && ruff format --check .   # 린트·포맷
mypy gsai_notifier.py                   # 타입 체크
pytest --cov=gsai_notifier --cov-branch --cov-report=term-missing --cov-fail-under=95
```

- 테스트는 **네트워크 없이** 돕니다. 피드 조회와 Slack·Notion 전송을 가짜로 바꿔 끼우고, 실제 실행
  흐름(중복 방지, 부분 실패, state 저장, 실행 요약)과 워크플로우 설정의 안전장치까지 검증합니다.
- CI(`.github/workflows/ci.yml`)는 Python 3.10·3.11에서 위 검사를 모두 돌리며, branch 커버리지
  95% 미만이면 실패합니다. 제3자 액션은 커밋 SHA로 고정해야 하고(테스트가 검사), 코드가 읽는
  설정 변수는 모두 `env.example`과 이 README에 적혀 있어야 합니다(테스트가 검사). 의존성은 간접
  의존성까지 버전을 고정해, CI를 거치지 않은 버전이 운영에 들어오지 않게 합니다.
   Dependabot이 매월 묶어서 올립니다.

| 파일 | 내용 |
|---|---|
| `gsai_notifier.py` | 봇 전체 (피드 조회, 새 글 판정, Slack·Notion 전송, 실행 요약) |
| `state.json` | 피드별 기준점과 보낸 글 기록, 게시판 이름(`feed_titles`), 지금 읽지 못하는 게시판(`feed_failures`, 장애 중에만) (워크플로우가 커밋) |
| `.github/workflows/gsai_notify.yml` | 알림 실행 (예약·외부·수동) |
| `.github/workflows/ci.yml` | 린트·타입·테스트 |
| `env.example` | 설정 변수 설명 |
| `tests/` | 오프라인 테스트 |

## 문제 해결

먼저 Actions 탭에서 최근 실행의 요약과 오류 표시를 확인하세요.

| 증상 | 원인과 조치 |
|---|---|
| 알림이 몇 시간씩 늦음 | 평소 2시간 안팎, 길면 4시간쯤 걸립니다. 그보다 길면 GitHub 예약 실행이 밀린 것입니다. 더 빨리 받으려면 [외부 스케줄러](#외부-스케줄러로-정시-실행-선택-약-5분)를 설정하세요 |
| 실행이 빨간색, 설정 오류 | `SLACK_WEBHOOK_URL` Secret이 비어 있거나 `QUIET_HOURS` 값이 잘못됨(`22-8`처럼 0~23시 두 개). 오류 표시에 나온 항목을 고치세요 |
| 실행이 빨간색, Slack 전송 실패 | 채널·앱이 삭제되어 Webhook URL이 무효(`no_service` 등). Secret을 새 URL로 바꾸고 수동 실행하면 보내지 못한 글이 전송됩니다 |
| Slack에 "게시판을 읽지 못하고 있습니다" | 학교 방화벽 차단, 사이트 장애, 게시판 주소 변경 중 하나이며 메시지에 원인이 나옵니다. 주소 없음(404)이 계속되면 워크플로우의 `FEED_URLS`를 새 주소로 바꾸세요 |
| 실행이 빨간색, 피드 가져오기 실패 | 학교 방화벽 차단이나 사이트 장애. 오류 표시에 원인이 나옵니다. 다음 실행에서 밀린 글까지 보냅니다 |
| 실행은 초록인데 Notion에만 안 남음 | Notion 토큰 만료·권한 문제. 실행 페이지의 경고를 확인하세요 |
| 첫 실행에서 아무것도 안 옴 | 정상입니다. 예약 실행은 처음 보는 게시판의 기준점만 저장합니다. 수동 실행의 시험 전송(1건)도 `state.json`에 기준점이 없는 게시판에만 합니다 |
| 종료 코드 4 | `state.json` 손상(git 기록에서 이전 버전을 복구) 또는 상태 파일을 쓸 수 없음(서버의 폴더 권한·디스크 확인) |
| 오래 쉰 뒤 일부 글이 빠짐 | 이전 페이지를 최대 3페이지 더 읽어 피드당 최대 40개까지 보냅니다. 그보다 많이 쌓이면 가장 오래된 글은 놓칠 수 있습니다(`FEED_EXTRA_PAGES`) |
