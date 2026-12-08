# GSAI 새 글 Slack 알림 봇 (RSS 기반)

## 목표

이 프로젝트는 `gsai.snu.ac.kr`에 **새 글이 올라오면 Slack 채널로 자동 알림**을 보내는 봇입니다.  
WordPress 사이트가 제공하는 **RSS 피드**를 주기적으로 확인하고, “마지막으로 본 글”을 **상태 파일**에 저장해 **중복 없이** 새 글만 전송합니다.

> **⚠️ 알림이 몇 시간씩 늦게 온다면** — GitHub Actions의 예약 실행은 보장되지 않아, 이 저장소에서는
> 평균 약 11시간(최대 26시간) 간격으로만 돕니다(12월 실측). 제때 받으려면
> [외부 스케줄러로 정시 실행](#외부-스케줄러로-정시-실행-권장-약-5분)을 설정하세요(약 5분, 무료).

## 동작 방식(아키텍처)

아래처럼 단순한 “폴링(polling)” 구조입니다.

```text
┌──────────────┐     (1) RSS 조회      ┌──────────────┐
│ Scheduler    │ ────────────────────► │ gsai.snu.ac.kr│
│ (cron/GHA)   │                      │ /feed/        │
└──────┬───────┘                      └──────┬───────┘
       │ (2) 파싱/비교                       │
       │     last_id 기준                    │
       ▼                                     │
┌──────────────┐     (3) 새 글만 전송  ┌──────▼───────┐
│ state.json   │ ◄───────────────────► │ Slack 채널    │
│ (책갈피)     │     (4) last_id 갱신  │ (Webhook)     │
└──────────────┘                      └──────────────┘
```

## Slack 메시지 모양

```text
📢 2027학년도 1학기 대학원생 교내장학금 신청 안내        ← 맨 위 한 줄 = 푸시 알림 문구(첫 글 제목)
┃ 📢 장학/국제 새 글                                     ← 게시판 이름("Archives - …" 꼬리 제거)
┃ 🔔 1건의 새로운 글
┃ > *2027학년도 1학기 대학원생 교내장학금 신청 안내*  [확인하기]
┃ > 🏷️ 장학/국제  ·  📅 2026. 11. 21                    ← 글의 게시판(WordPress 카테고리)
┃ > 신청기한: 2026. 12. 11.(금) 18시까지 신청방법: …      ← 본문 앞부분(120자)
┃ [📋 전체 글 보기]
```

- 같은 글이 전체 피드와 게시판 피드에 함께 올라와도 한 번만 보내며, 보통 전체 피드에서 먼저
  보내집니다. 그래서 글마다 🏷️로 게시판을 표시합니다.
- 본문 앞부분을 한 줄 붙입니다. 세미나는 연사·주제, 공지는 신청 기한, 채용은 접수 기간처럼 판단에
  필요한 정보가 제목이 아니라 본문에 있기 때문입니다(`SLACK_EXCERPT_CHARS`, 기본 120자, 0이면 끔).
- 제목의 `&`, `<`, `>`는 Slack 규칙대로 이스케이프합니다(`<!channel>` 같은 문자열이 전체 알림이
  되지 않도록). 굵게 표시 안의 `~`, `*`는 서식이 깨지지 않도록 `～`, `＊`로 바꿉니다.

## 준비물

- Python **3.10+** (권장: 3.11)
- Slack 워크스페이스 권한(앱/웹훅 생성 가능)

## 1) Slack Incoming Webhook 만들기

목표는 “Slack 채널에 HTTP POST로 메시지를 보낼 수 있는 URL”을 얻는 것입니다.

1. Slack에서 **Incoming Webhooks**를 활성화합니다.
2. 알림을 받을 채널을 선택해 **Webhook URL**을 생성합니다.
3. 생성된 URL을 복사해 둡니다. (Webhook URL은 시크릿이므로 레포/로그/채팅에 붙여 넣지 마세요.)

> 대안(코드 없이): 워크스페이스에 따라 Slack의 RSS 앱을 바로 쓸 수도 있습니다.  
> 다만 필터링/상태 관리/포맷 커스터마이징이 필요하면 이 프로젝트 방식이 더 유연합니다.

## 2) 로컬에서 실행하기(가장 쉬움)

### 2-1. 설치

```bash
cd <저장소 폴더>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2-2. 환경변수 설정

이 레포에는 예시 파일로 `env.example`가 있습니다.  
로컬에서는 아래 중 하나를 선택하세요.

- **옵션 A(권장)**: `.env` 파일을 직접 만들고 `env.example` 내용을 복사해 값만 채우기
- **옵션 B**: 쉘에서 `export`로 환경변수 설정

최소로 필요한 값:

- `SLACK_WEBHOOK_URL`
- `FEED_URLS` (기본값이 이미 `https://gsai.snu.ac.kr/feed/`)

### 2-3. 테스트(DRY_RUN)

Slack으로 보내기 전에, 콘솔 출력으로 먼저 확인할 수 있습니다.

```bash
DRY_RUN=true INITIAL_NOTIFY_COUNT=2 python gsai_notifier.py
```

### 2-4. 실전 실행

```bash
python gsai_notifier.py
```

## 3) 서버에서 주기 실행(cron)

30분마다 한 번 정도면 충분합니다. 더 자주 부르면 대학 서버에 부담이 되고, 방화벽(WAF)이
봇으로 보고 막을 수 있습니다.

예시(30분마다):

```bash
crontab -e
```

```cron
*/30 * * * * cd /path/to/repo && /path/to/repo/.venv/bin/python gsai_notifier.py >> /path/to/repo/cron.log 2>&1
```

## 4) GitHub Actions로 주기 실행(선택)

장점:
- 서버 없이도 돌아감

주의(중요):
- `state.json`이 **실제로 바뀔 때만** 커밋이 생깁니다. 새 글이 없으면 상태를
  건드리지 않으므로 커밋도 쌓이지 않습니다.

### 실행 시각 — GitHub 예약만으로는 제때 오지 않습니다

GitHub Actions의 예약 실행(`schedule`)은 **보장되지 않습니다.** 이 저장소에서 실측한 결과:

| 예약 방식 | 실제 실행 |
|---|---|
| 하루 3회 고정 시각 (11월 초) | 평균 7~9시간 늦게, 하루 3회 — 19:13 예약분이 새벽 1~7시에 실행 |
| 매시간 (11/26~12/02) | 5~19시간 간격, 하루 약 2.7회 — 더 자주 예약해도 늘지 않음 |
| 매시간 (12/02~12/08) | 6~26시간 간격, 평균 10.7시간 |

그래서 워크플로우의 `schedule`은 **안전망**으로 두고, 제때 받으려면 아래처럼 외부 스케줄러가
실행을 걸게 하는 것을 권장합니다. (`workflow_dispatch`로 건 실행은 밀리지 않고 바로 시작합니다.)

#### 외부 스케줄러로 정시 실행 (권장, 약 5분)

1. **GitHub 토큰 만들기** — GitHub → Settings → Developer settings → Personal access tokens →
   **Fine-grained tokens** → Generate new token
   - Repository access: **Only select repositories** → 이 저장소만
   - Permissions → Repository permissions → **Actions: Read and write** (이것만)
   - 만료일을 정하고(최대 1년), 만료 전에 새로 만들어 아래 2번의 값을 바꿔 주세요.
2. **[cron-job.org](https://cron-job.org)** (무료) 등에서 작업 만들기
   - URL: `https://api.github.com/repos/<소유자>/<저장소>/actions/workflows/gsai_notify.yml/dispatches`
   - Method: **POST**, 실행 간격: **30분** 권장(대학 서버에 부담을 주지 않는 선)
   - Headers:
     - `Authorization: Bearer <1번 토큰>`
     - `Accept: application/vnd.github+json`
     - `X-GitHub-Api-Version: 2022-11-28`
   - Body: `{"ref":"main","inputs":{"trigger":"external"}}`
   - 성공하면 GitHub이 **204**를 돌려주고, Actions 탭에 실행이 바로 생깁니다.

`trigger: external` 실행은 예약 실행과 똑같이 동작합니다(처음 보는 피드에 시험 전송 안 함).
실행이 잦아져도 커밋은 늘지 않습니다 — 바뀐 것이 없으면 state.json을 쓰지 않습니다.
겹쳐서 불려도 `concurrency`로 한 번에 하나씩만 돕니다.

#### 60일 무활동 시 예약 비활성화

GitHub은 public 저장소에 60일간 활동이 없으면 예약 실행을 끕니다. 이 봇은 새 글을 보낼 때마다
state.json을 커밋하므로(평소 주 2~3회) 보통 해당되지 않습니다. 혹시 꺼지면 Actions 탭에서
워크플로우를 다시 켜면 됩니다. 외부 스케줄러로 부르는 실행은 이 제한과 무관합니다.
(예전에 쓰던 제3자 keepalive 액션은 GitHub이 저장소를 차단해 9월부터 매번 실패했고, 삭제했습니다.)

#### 조용한 시간 (선택)

기본으로 꺼져 있습니다. 예약 실행이 하루 2~3회뿐일 때 밤 실행을 건너뛰면 지연이 두 배가
되었고(실측: 22:38 게시 글이 8시간 → 16.5시간 뒤 도착), Slack은 채널의 일반 메시지에 기본적으로
푸시 알림을 보내지 않으며 각자 방해금지 시간을 설정할 수 있기 때문입니다.
켜려면 저장소 **Settings → Secrets and variables → Actions → Variables**에 `QUIET_HOURS=22-8`처럼
추가하세요(KST, 끝 시각 미포함). 예약·외부 스케줄러 실행에만 적용되고, 수동 실행은 시간과 무관하게 보냅니다.

### 중복/누락을 막는 방식

| 장치 | 역할 | 보관 |
|---|---|---|
| `last_id` | 피드별 "마지막으로 본 글". 이 글 이후만 새 글로 봅니다 | 영구 |
| (이전 페이지) | 기준 글이 최신 10개 밖으로 밀려나면 `?paged=2`부터 최대 3페이지 더 읽습니다. 평소에는 추가 요청이 없습니다 | - |
| `last_published` | 그 시점 피드의 최신 발행 시각. 기준 글이 삭제되거나 피드 표시 개수를 넘겨 밀려나도 발행 시각으로 새 글을 복구합니다 | 영구 |
| `sent_articles` | 보낸 글의 uid와 link를 함께 기록해 피드 간/실행 간 중복 전송을 막습니다 | 30일 |

같은 글이 여러 피드(전체 피드 + 카테고리 피드)에 동시에 올라오는 구조이고,
글은 **글 번호 주소**(`https://gsai.snu.ac.kr/18486/`)로 구별합니다. 이 사이트의 RSS `guid`는
제목을 앞 30자에서 자른 주소라 앞부분이 같은 두 글이 같은 값을 가질 수 있고, 그러면 새 글이
'이미 보낸 글'로 판정되어 누락됩니다. 글 번호 주소가 없는 피드에서는 `guid`를 씁니다.
예전에 `guid`로 저장된 기준점도 알아보므로, 기존 `state.json`은 다음 실행에서 자동으로 바뀝니다.

### 발행 시각 보정

이 사이트의 RSS 발행 시각(`pubDate`)은 한국 시각을 UTC(`+0000`)로 잘못 표시합니다. 글 페이지의
`article:modified_time`(올바른 UTC)과 대조하면, 수정하지 않은 글 13개 모두 발행 시각이 정확히
9시간 늦었습니다(2026-12 확인). 그대로 UTC로 믿고 KST로 바꾸면 9시간이 두 번 더해져 오후 3시 이후
글이 다음 날 날짜로 표시됩니다. 그래서 Slack·Notion에 보여 줄 때는 발행 시각을 그대로 한국 시각으로
씁니다(`FEED_PUBDATE_IS_KST=true`). 모든 글이 같은 만큼 밀려 있어 글끼리 비교하는 로직(복구,
이전 페이지 읽기)은 영향이 없습니다. 사이트가 시간대 설정을 고치면 `false`로 끄세요.

### 실패했을 때의 동작

- **부분 실패**(피드 하나 장애, Slack 일부 전송 실패): 이미 보낸 글은 청크 단위로 즉시
  이력에 남고, `state.json`은 피드마다 저장되며, 커밋 단계는 알림 단계가 실패해도 실행됩니다.
  다음 실행은 남은 글만 보냅니다. 실행 결과는 빨간색으로 남아 장애가 보입니다.
- **실행 겹침/재실행**: 워크플로우는 `concurrency`로 한 번에 하나만 돌고, 항상 최신
  `main`을 체크아웃하며, push가 밀리면 rebase 후 재시도합니다.
- **Slack 429**: `Retry-After`만큼(최대 30초) 기다렸다 재시도합니다.
- **`state.json` 손상**(충돌 표식, 잘못된 JSON 등): 아무것도 보내지 않고 파일도 건드리지 않은 채
  종료 코드 4로 멈춥니다. git 기록에서 이전 버전을 복구하세요. 파일이 아예 없을 때만 첫 실행으로 봅니다.
- 로그에는 Slack webhook URL이나 Notion 토큰이 일부라도 남지 않습니다.

### 실행 결과 보기

Actions 탭에서 실행을 열면 **요약(Summary)** 에 게시판별 결과표(✅ N건 전송 / ➖ 새 글 없음 /
❌ 원인)와 보낸 글 목록이 나옵니다. 피드 가져오기·Slack 전송 실패는 실행 페이지 상단에 **오류**로,
Notion 전송 실패는 **경고**로 표시됩니다(Notion은 부가 기능이라 실패해도 실행은 초록으로 끝나므로
경고를 확인하세요).

종료 코드: `0` 정상, `1` 설정 오류, `2` 피드 가져오기 실패, `3` Slack 전송 실패, `4` state.json 손상.

설정 방법:

1. GitHub 레포의 **Settings → Secrets and variables → Actions → Secrets**에
   `SLACK_WEBHOOK_URL`을 추가합니다. Notion에도 남기려면 `NOTION_TOKEN`, `NOTION_PAGE_ID`도 추가합니다(선택).
2. `.github/workflows/gsai_notify.yml`을 사용합니다. 제때 받으려면 위의 "외부 스케줄러로 정시 실행"을 설정하세요.

## 설정 변수(요약)

자세한 설명과 기본값은 `env.example`에 있습니다.

- `SLACK_WEBHOOK_URL`: Slack Incoming Webhook URL(비밀값)
- `NOTION_TOKEN`, `NOTION_PAGE_ID`: Notion 페이지에도 남길 때(선택, 비밀값)
- `FEED_URLS`: 감시할 피드 URL들(쉼표 구분)
- `STATE_FILE`: 상태 파일 경로
- `INITIAL_NOTIFY_COUNT`: 첫 실행에서 최신 N개를 보내고 싶을 때
- `MAX_ITEMS_PER_MESSAGE`: Slack 메시지 1개당 최대 항목 수(많으면 여러 메시지로 분할)
- `ON_STATE_MISS`: 기준 글을 못 찾고 발행 시각으로도 복구할 수 없을 때 동작(`skip` 권장)
- `QUIET_HOURS`: 보내지 않을 시간대(KST, 예: `22-8`, 기본 꺼짐)
- `USER_AGENT`: 피드 요청의 User-Agent(기본은 브라우저 형식 — 봇 형식은 학교 방화벽이 막음)
- `HTTP_RETRIES`, `HTTP_BACKOFF`, `HTTP_BACKOFF_MAX`: 일시적 오류 재시도 횟수·대기
- `SLACK_EXCERPT_CHARS`: Slack 메시지·Notion에 붙일 본문 앞부분 길이(기본 120, 0이면 끔)
- `FEED_PUBDATE_IS_KST`: 피드 발행 시각이 한국 시각을 `+0000`으로 잘못 표시하는지(기본 true — 이 사이트가 그렇습니다, 아래 참고)
- `FEED_EXTRA_PAGES`: 기준 글이 최신 10개 밖으로 밀려났을 때 더 읽을 이전 페이지 수(기본 3, 0이면 끔)
- `VERIFY_SSL`: SSL 검증(기본 true)
- `DRY_RUN`: true면 Slack 전송 대신 콘솔 출력
- `LOG_LEVEL`: 로그 수준(기본 INFO)

## 개발/테스트(로컬)

코드에 기여하거나 로직을 수정할 때는 개발용 도구를 설치해 린트/타입 체크/테스트를 돌려 보세요.

### 개발용 의존성 설치

런타임 의존성과 별도로, 개발 도구는 `requirements-dev.txt`에 정리되어 있습니다.

```bash
pip install -r requirements-dev.txt
```

### 린트 / 포매팅(ruff)

```bash
# 린트 검사
ruff check .

# 코드 포매팅
ruff format .
```

### 타입 체크(mypy)

```bash
mypy gsai_notifier.py
```

### 단위 테스트(pytest)

```bash
pytest -q
# CI와 같은 기준(branch 커버리지 95% 이상)
pytest --cov=gsai_notifier --cov-branch --cov-report=term-missing --cov-fail-under=95
```

테스트는 **네트워크 접속 없이** 오프라인으로 동작합니다. 피드 조회와 Slack/Notion 전송을 가짜로
바꿔 끼우고 실제 실행 흐름(중복 방지, 부분 실패, state 저장, 실행 요약 등)과 워크플로우 설정의
안전장치까지 검증하므로, 실제 피드 조회나 전송 없이도 안전하게 실행할 수 있습니다.

## 자주 겪는 함정(“왜 알림이 안 오지?”)

먼저 Actions 탭에서 최근 실행의 요약과 오류 표시를 확인하세요.

- **실행 자체가 드묾**: GitHub Actions 예약은 몇 시간씩 밀리고 하루 2~3회만 돌기도 합니다.
  "외부 스케줄러로 정시 실행"을 설정하세요.
- **Slack 전송 실패(빨간 실행)**: Webhook URL이 비었거나, 채널/앱이 삭제되어 무효가 됨(`no_service` 등).
- **피드 가져오기 실패(빨간 실행)**: 학교 방화벽(WAF) 차단, 사이트 장애. 오류 표시에 원인이 나옵니다.
- **Notion에만 안 남음(초록 실행 + 경고)**: Notion 토큰 만료/권한 문제.
- **첫 실행**: 기본적으로 알림을 보내지 않고 기준점만 저장합니다(`INITIAL_NOTIFY_COUNT=0`).
- **오래 쉰 뒤**: 피드는 최신 10개만 보여 주지만, 기준 글이 그 밖으로 밀려나면 이전 페이지(`?paged=2`…)를
  최대 3페이지 더 읽어 밀려난 글까지 보냅니다(피드당 최대 40개). 그보다 더 쌓이면 가장 오래된 글은 놓칠 수 있습니다.


