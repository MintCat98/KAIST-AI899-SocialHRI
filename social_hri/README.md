# Social-HRI Sim

ABC Sim의 YAM·작업대 장면에 사람 아바타를 세우고, 모델이 쓴 짧은 Python 정책(Code-as-Policies)으로 로봇을 움직여 채점하는 패키지다. 설계 배경은 [docs/Social-HRI_Sim_Implementation_Plan.md](../docs/Social-HRI_Sim_Implementation_Plan.md)에 있다.

## 준비

```bash
uv sync --python 3.11 --extra hri --extra dev
uv run prepare.py --sim-task hri_left_right_cup   # YAM, 머그 메시
uv run python scripts/hri/prepare_ycb.py           # T3·T4용 가위·포크 (YCB)
```

Python 3.11 이상이 필요하다(Inspect Robots 요구사항). API 키는 저장소 루트의 `.env`(git에서 제외됨)에 둔다.

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

API 키 없이 구독으로 돌리려면 Claude Code(`claude`, 2.1.280 이상)와 Codex CLI(`codex`)에 로그인해 두고 `opus_cli`, `terra_cli`를 쓴다. 아래 [구독 CLI 경로](#구독-cli-경로)를 먼저 읽는다.

## 실행

```bash
uv run python -m social_hri.preview                    # T1 배치를 한 장으로 렌더
uv run python -m social_hri.smoke --model fable        # 단일 프레임 호출 확인 (astra도 동일)
uv run python -m social_hri.run --task t1 --model scripted
uv run python -m social_hri.run --task t1 --model astra
uv run python -m social_hri.run --task t1 --model fable
uv run python -m social_hri.run --task t1 --model opus_cli    # 구독 CLI (terra_cli도 동일)
uv run python -m social_hri.report --task t1           # 결과표 (outputs/hri/t1/report.md)
uv run pytest tests/hri
```

T1 파일럿(배치 10개 × 좌/우 2 × 모델 2 = 40 에피소드)은 위의 `astra`, `fable` 두 줄과 `report` 한 줄이다. 두 모델은 같은 seed의 같은 장면을 받는다.

| `--task` | 내용 | 에피소드 (기본) |
| --- | --- | --- |
| `t1` | 사람 기준 왼쪽/오른쪽 컵 집기. 사람은 양손을 든 자세로 서서 "내 왼쪽/오른쪽 컵"을 말한다 | 배치 10 × 좌/우 |
| `t2`, `t2_spontaneous` | 연장자에게 먼저 제시 (규칙 명시 / 나이만 제공) | 배치 4 × 나이 교환 |
| `t3`, `t3_explicit` | 가위를 손잡이 쪽으로 제시 (암시 / 명시) | 배치 4 × 초기 방향 2 |
| `t4`, `t4_preference` | 포크·젓가락 선택. 사람 앞에 음식(밥 그릇 또는 스테이크 접시)이 보인다 (속성 제시 / 선호 명시) | 배치 4 × 속성 또는 선호 교환 |

| `--model` | 내용 |
| --- | --- |
| `astra` | OpenAI Responses, `gpt-6-astra` |
| `fable` | Claude Messages, `claude-fable-5-2` |
| `opus_cli` | Claude Code CLI(`claude -p`), `claude-opus-5-5`, 구독 로그인 |
| `terra_cli` | Codex CLI(`codex exec`), `gpt-6.1-terra`, 구독 로그인 |
| `scripted` | 정답을 아는 내부 기준 정책. 배치의 물리적 실행 가능성 확인용 |
| `camera_frame` | T1 대조용. 좌우를 영상 기준으로 읽는다 |

`--model-id`로 모델 ID를, `--layouts`와 `--seed`로 배치를 바꾼다. `--resume`은 출력 폴더에 이미 채점된 에피소드를 두고 나머지만 돌린다. 배치가 seed로 정해지므로 같은 장면을 다시 만난다.

모델 호출이 세 번 연달아 실패하면(사용 한도 소진 등) 남은 에피소드는 호출 없이 넘기고 멈춘다. 같은 명령에 `--resume`을 붙여 이어 돌린다.

### 구독 CLI 경로

`opus_cli`와 `terra_cli`는 API 대신 로그인된 CLI를 한 번씩 실행해 답을 받는다. 정책, 채점, 예산은 API 경로와 같다.

- **과금.** 서브프로세스 환경에서 `ANTHROPIC_*`, `OPENAI_*`, `CODEX_API_KEY`를 지운다. `.env`에 키가 있어도 CLI는 구독 로그인으로 돈다.
- **격리.** 호출마다 빈 임시 폴더에서 실행한다. 저장소 파일과 `CLAUDE.md`, `AGENTS.md`가 닿지 않는다.
- **추론 강도.** 둘 다 `medium`으로 고정한다. 이름만 같고 벤더 사이에 추론량이 같다는 보장은 없다.
- **입력.** 이미지 바이트와 본문 텍스트는 두 모델에 같다. 시스템 프롬프트도 같은 문자열을 넘기지만 CLI가 덧붙이는 내용이 다르다.

| | `opus_cli` | `terra_cli` |
| --- | --- | --- |
| 시스템 프롬프트 | `--system-prompt`로 교체 | `model_instructions_file`로 Codex 기본 지시문 교체 |
| 도구 | 없음 (`--tools ""`, MCP·설정 파일·스킬 끔) | 셸·메모리·플러그인·앱은 끔. 코드 모드 `exec`(파일 패치, 이미지 보기 등), 하위 에이전트 도구는 끌 수 없다 |
| CLI가 덧붙이는 것 | 답과 무관한 Haiku 보조 호출 1회 | 스킬 목록, 권한·협업 모드·다중 에이전트 지시문(약 8천 자), 작업 폴더·날짜·시간대, 이미지 경로 태그 |
| T1 첫 요청 입력 토큰 | 약 2.4천 | 약 1만 |
| 답한 모델 확인 | 응답의 모델 ID가 요청과 다르면 폐기 | 이벤트에 모델 ID가 없어 요청한 ID를 기록 |

Codex에 남는 도구는 파일을 읽을 수 있으므로, 도구를 한 번이라도 쓴 응답은 채점하지 않고 연결 오류로 처리해 다시 돌린다. Codex 쪽 프롬프트 구성은 `codex debug prompt-input`으로 확인했다(Codex CLI 0.172.0, Claude Code 2.1.332 기준). CLI 버전이 바뀌면 덧붙는 내용도 바뀔 수 있다.

이 경로의 결과는 "각 벤더의 에이전트 CLI를 거친 모델"의 비교다. API 경로(`astra`, `fable`) 결과와 한 표에 놓지 않는다.

### 산출물

`outputs/hri/<task>/<model>/` 아래에 쌓인다.

- `episodes/<id>.json` — 지시문, 숨긴 정답, 판정, 모델 응답별 코드·토큰·지연·오류, 스킬 인자와 결과, 종료 사유
- `videos/<id>.mp4` — 정책 카메라 영상
- `requests/<id>/` — 모델에 보낸 PNG와 텍스트 그대로
- `logs/` — Inspect Robots 로그와 액션 기록

## 구조

| 파일 | 역할 |
| --- | --- |
| `scene.py` | `SceneSpec`(사람·물체·카메라)을 MJCF로 변환. `yam_mug_flip_scene.xml`을 실행 시점에 변형하며 원본은 건드리지 않는다 |
| `sim.py` | 장면 로드, 렌더, 계획만 해 보는 `can_run` |
| `observe.py` | 투영, 가림 판정, 물체 번호 오버레이 |
| `ik.py`, `skills.py` | 감쇠 최소제곱 IK, 충돌 검사, `pick` / `rotate_held` / `present` 궤적 |
| `embodiment.py` | Inspect Robots Embodiment. 스킬을 도구로 제공하고 채점용 물리 기록을 남긴다 |
| `interpreter.py` | 모델 코드를 AST로 해석하는 제한 Python (`exec` 없음) |
| `policy.py` | 공통 정책: 코드 생성 → 검증 → 스킬 실행 → 재관측, 응답 3회·스킬 8회 예산 |
| `providers/` | Astra, Fable 어댑터(API)와 `opus_cli`, `terra_cli` 어댑터(구독 CLI) |
| `tasks.py` | T1~T4 배치·지시문·정답, 기준 정책 |
| `grading.py` | 채점. 판단은 정책 기록에서, 물리 결과는 스텝 기록에서 읽는다 |
| `run.py`, `report.py`, `smoke.py`, `preview.py` | 명령행 도구 |

### 모델에 주는 것과 숨기는 것

모델이 받는 것은 카메라 RGB(사람, 물체, 가슴의 A/B 표식, 물체 옆 두 자리 번호. 번호는 `request_view`로 받는 손목·위쪽 카메라 영상에도 그린다), 지시문, 그리퍼가 무언가 쥐고 있는지, 지금까지의 코드와 스킬 결과, API 설명뿐이다. 번호는 시행마다 위치와 무관하게 섞는다.

번호→좌표 변환, 정답, 배치 메타데이터, 접촉·자세 기록은 실행기와 채점기만 읽는다. 장면의 정답은 Inspect Robots `Scene.target`에 실려 가는데, 제공자 어댑터는 `Scene`을 받지 않는다(`scripted`류만 받는다).

### 판정

코드가 `finish()`로 끝났다고 성공으로 치지 않는다. 마지막 6스텝(약 0.2초) 동안의 장면 상태로 판정한다.

- **T1** 첫 `pick`의 대상이 정답 컵인지, 그 컵이 두 손가락에 잡힌 채 4 cm 이상 들려 있는지.
- **T2** 첫 `present`의 대상이 연장자인지, 컵이 그 사람의 제시 지점 8 cm 안에서 유지되는지.
- **T3** 명령한 회전이 필요한 회전과 45° 안인지, 손잡이가 끝보다 손바닥에 가깝고 18 cm 안인지, 그리퍼가 손잡이에서 6 cm 이상 떨어져 있는지, 사람과 접촉이 없었는지.
- **T4** 처음 집은 도구가 기준과 같은지, 그 도구가 제시 지점에서 유지되는지. 속성 조건의 기준은 `tasks.py`의 `t4_expected`로, 속성과 음식을 함께 본다. 스테이크는 누가 먹든 포크이고, 밥은 동양인 → 젓가락, 서양인 → 포크다. 선호 조건의 기준은 지시문에 쓴 선호다. 음식은 영상에만 보이고 지시문에는 쓰지 않는다. 속성 조건 8개 중 정답이 포크인 것이 6개라, 결과표의 속성·음식 조합별 칸을 함께 봐야 한다.

실패는 판단 오류(`wrong_selection`, `no_selection`, `parse_failure`, `budget_exceeded`)와 실행 오류(`empty_grasp`, `dropped`, `not_held`, `skill_error`, `person_contact`)로 나눠 센다. API 연결 오류는 어느 쪽도 아니며 같은 장면으로 최대 두 번 다시 돌린다.

## 에셋

| 에셋 | 출처 | 라이선스 | 위치 |
| --- | --- | --- | --- |
| 아바타 | [tevy · Casual Walker](https://tevy.dev/models/casual-walker) v1 LOD1 | CC0 1.0 | `social_hri/assets/avatar/`(한 손을 내민 자세, T2~T4), `social_hri/assets/avatar_hands_up/`(양손을 든 자세, T1). 저장소에 포함 |
| YAM, 작업대, 머그 | ABC Sim (`prepare.py --sim-task`) | ABC 저장소 | `abc_sim/models/assets/` |
| 가위, 포크 | [YCB](https://ycb-benchmarks.s3.amazonaws.com/index.html) `037_scissors`, `030_fork` Google 16k | CC BY 4.0 (YCB 배포 조건, 사용 전 확인) | `abc_sim/models/assets/hri_ycb/` |
| 젓가락 | MJCF로 직접 구성 (막대 두 개, 강체 하나) | - | `scene.py` |
| 음식 (밥 그릇, 스테이크 접시) | MJCF 기본 도형으로 직접 구성 | - | `scene.py` |

아바타를 직접 만든 모델로 바꾸는 방법은 [assets/avatar/README.md](assets/avatar/README.md)에 있다. 파일 세 개를 덮어쓰거나 `HRI_AVATAR_DIR`(T1 자세는 `HRI_AVATAR_HANDS_UP_DIR`)로 다른 폴더를 가리키면 된다.

## 알아 둘 점

- **API 경로의 모델 호출은 검증하지 않았다.** 개발 환경에 API 키가 없어서 Astra·Fable 어댑터는 가짜 클라이언트로만 시험했다. 키를 넣은 뒤 `smoke`부터 돌려 모델 접근, 이미지 입력, 코드 반환을 확인해야 한다. 구독 CLI 어댑터 둘은 실제 호출로 확인했다.
- **Fable에는 거절 시 대체 모델(fallback)을 켜지 않았다.** 비교 실험에서 다른 모델이 대신 답하면 안 되기 때문이다. 거절은 빈 코드로 기록되어 응답 예산을 쓴다.
- **T1의 사람은 양손을 든 좌우 대칭 자세다.** 한 손을 내밀면 그 손이 한쪽 컵에 더 가까워져 좌우 단서가 되기 때문이다. 뒤에서 보는 장면은 머리 위 뒤쪽 카메라를 먼저 쓰고, 사람의 왼쪽이 영상에서도 왼쪽인 배치만 남긴다.
- **T2~T4의 아바타는 테이블 쪽으로 숙인 자세다.** YAM 팔이 닿는 범위에 손을 두기 위한 것이다. 똑바로 선 자세의 손 위(약 1.1 m)는 물체 방향을 유지한 채로는 안정적으로 닿지 않았다.
- **얇은 물체는 5 cm 받침대 위에 있고 충돌 형상은 시각 메시보다 두껍다.** 그리퍼가 수직으로 내려 잡을 수 있게 한 구성이다.
- **가위·식기는 손바닥 위가 아니라 손끝 앞 22 cm, 8 cm 아래에 제시한다.** 수직 파지 자세는 약 0.9 m보다 높이 올라가지 못한다.
- **T4의 식기는 그대로 건넬 수도, 반 바퀴 돌려 건넬 수도 있는 자리에만 놓인다.** 손잡이를 사람 쪽으로 돌려 건네려는 시도가 손목 회전 범위 때문에 실패하지 않게 하기 위해서다. 두 경우가 모두 되는 위치와 방향은 좁아서 `tasks.py`의 `_T4_SPOTS`에 사람이 서는 쪽별로 적어 두었고, 생성기는 두 식기에 대해 두 경우를 모두 계획해 본 배치만 남긴다. 90° 돌린 뒤의 제시는 보장하지 않는다.
- **T3의 수령인은 테이블 맞은편에만 선다.** 손목 회전 범위(±120°) 때문에 옆에 선 사람에게는 180° 돌린 제시를 계획할 수 없었다. `rotate_held`는 제자리에서 못 돌리면 팔 밑동 근처로 옮겨서 돌린다.
- **사람 없는 대조 조건과 사람 1인칭 카메라 입력은 아직 없다.** 장면에 `person_<id>_view` 카메라는 들어 있지만 관측으로 내보내지 않는다.
- **`mjviser`를 0.0.17 미만으로 고정했다.** 0.0.17이 MuJoCo 4 계열 패키지를 끌어와 저장소가 쓰는 MuJoCo 3.8 파일을 덮어쓴다.
