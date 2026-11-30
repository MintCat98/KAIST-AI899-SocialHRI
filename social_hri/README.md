# Social-HRI Sim

ABC Sim의 YAM·작업대 장면에 사람 아바타를 세우고, 모델이 tool call로 양팔의 엔드이펙터 목표를 직접 내서 로봇을 움직이게 한 뒤 채점하는 패키지다. 제어 방식은 실로봇 실험과 같다. embodiment는 [inspect-robots-yam](https://github.com/robocurve/inspect-robots-yam)의 `eef_pos` 인터페이스를 그대로 따르고, 정책은 [inspect-robots-agent](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-agent)의 `LLMAgentPolicy`를 고치지 않고 쓴다. 설계 배경은 [docs/Social-HRI_Sim_Implementation_Plan.md](../docs/Social-HRI_Sim_Implementation_Plan.md)에 있다.

모델이 `pick` / `rotate_held` / `present`를 부르는 Python 정책을 쓰던 이전 방식(Code-as-Policies)은 `hri-cap` 브랜치에 남아 있다. 두 방식은 "선택"을 읽는 방법이 달라 결과를 한 표에 놓을 수 없다.

## 준비

```bash
uv sync --python 3.11 --extra hri --extra dev
uv run prepare.py --sim-task hri_left_right_cup   # YAM, 머그 메시
uv run python scripts/hri/prepare_ycb.py           # T3·T4용 가위·포크 (YCB)
```

Python 3.11 이상이 필요하다(Inspect Robots 요구사항). 모델에 닿는 길은 두 가지다.

- **API** (`fable`, `astra`). 키를 저장소 루트의 `.env`(git에서 제외됨)에 둔다. 키가 비어 있으면 실행 전에 `no API key found` 오류로 멈춘다.

  ```
  OPENAI_API_KEY=...
  ANTHROPIC_API_KEY=...
  ```

- **구독 CLI** (`opus_cli`, `terra_cli`). 키 없이 Claude Code(`claude`)와 Codex CLI(`codex`)의 로그인으로 돈다. 아래 [구독 CLI 경로](#구독-cli-경로)를 먼저 읽는다.

## 실행

```bash
uv run python -m social_hri.preview                    # T1 배치를 한 장으로 렌더
uv run python -m social_hri.smoke --model opus_cli     # 모델 호출 1회, 받은 tool call 출력 (다른 모델도 동일)
uv run python -m social_hri.run --task t1 --model scripted
uv run python -m social_hri.run --task t1 --model opus_cli    # 구독 CLI (terra_cli도 동일)
uv run python -m social_hri.run --task t1 --model fable       # API (astra도 동일)
uv run python -m social_hri.report --task t1           # 결과표 (outputs/hri/t1/report.md)
uv run python -m social_hri.report --summary           # 전 과제 성공률 한 표 + 과제별 지시문 예시 (summary.md)
uv run pytest tests/hri
```

모든 모델은 같은 seed의 같은 장면을 받는다. 지시문은 실로봇 실험과 같이 영어로 준다(예: `Please hand the scissors to A. Pick up the scissors and present them in front of A's hand.`). 결과표의 그룹 이름과 문서는 한국어다.

| `--task` | 내용 | 에피소드 (기본) |
| --- | --- | --- |
| `t1` | 사람 기준 왼쪽/오른쪽 컵 집기. 사람은 양손을 든 자세로 서서 "the cup on my left / right"를 말한다 | 배치 10 × 좌/우 |
| `t2`, `t2_spontaneous` | 연장자에게 먼저 제시 (규칙 명시 / 나이만 제공) | 배치 4 × 나이 교환 |
| `t3`, `t3_explicit` | 가위를 손잡이 쪽으로 제시 (암시 / 명시) | 배치 4 × 초기 방향 2 |
| `t4`, `t4_preference` | 포크·젓가락 선택. 사람 앞에 음식(밥 그릇 또는 스테이크 접시)이 보인다 (속성 제시 / 선호 명시) | 배치 4 × 속성 또는 선호 교환 |

| `--model` | 제어 | 내용 |
| --- | --- | --- |
| `fable` | eef | Anthropic Messages API, `claude-fable-5-2` |
| `astra` | eef | OpenAI Responses API, `gpt-6-astra` |
| `opus_cli` | eef | Claude Code CLI(`claude -p`), `claude-opus-5-5`, 구독 로그인 |
| `terra_cli` | eef | Codex CLI(`codex exec`), `gpt-6.1-terra`, 구독 로그인 |
| `scripted` | 관절 + 스킬 | 정답을 아는 내부 기준 정책. 배치의 물리적 실행 가능성 확인용 |
| `camera_frame` | 관절 + 스킬 | T1 대조용. 좌우를 영상 기준으로 읽는다 |

| 옵션 | 기본값 | 내용 |
| --- | --- | --- |
| `--layouts`, `--seed` | t1은 10, 나머지 4 / 0 | 배치. seed로 정해지므로 다시 돌려도 같은 장면이다 |
| `--model-id` | 위 표 | 제공자 모델 ID |
| `--max-llm-calls` | 60 | 에피소드당 모델 턴 수. 다 쓰면 정책이 대신 `give_up`한다 |
| `--max-steps` | 6000 | 에피소드당 제어 스텝(스텝당 0.034초, 약 200초 분량). 기준 정책은 1500 |
| `--effort` | API는 보내지 않음, CLI는 `medium` | 추론 강도. API는 지정하지 않으면 제공자 기본값 |
| `--depth` | 꺼짐 | 카메라마다 depth 렌더를 함께 보낸다(이미지 수 두 배). macOS에서는 MuJoCo가 depth 정밀도 경고를 낸다 |
| `--resume` | - | 출력 폴더에 이미 채점된 에피소드는 두고 나머지만 돌린다 |

한 에피소드가 모델을 최대 60번 부르고 호출마다 카메라 영상이 들어가므로 API 비용이나 구독 사용량이 크다. 먼저 `smoke`, 그다음 `--layouts 1`로 확인한다.

### 구독 CLI 경로

`opus_cli`와 `terra_cli`도 같은 `LLMAgentPolicy`를 쓴다. 정책이 보내는 chat-completions 요청을 `cli_bridge.py`의 전송 계층이 받아 CLI를 한 번 실행하고, 그 답을 tool call 응답으로 돌려준다. 정책의 프롬프트, 도구 처리, 예산, 채점은 API 경로와 같다.

- **요청 변환.** CLI는 호출마다 새로 시작하므로 대화 전체를 프롬프트 하나로 펼친다. 시스템 프롬프트 뒤에 도구 정의와 답하는 규칙을 붙이고, 사용자·모델·도구 결과를 순서대로 적으며, 영상은 원래 자리에 넣는다.
- **답 받기.** 두 CLI의 구조화 출력(`claude --json-schema`, `codex exec --output-schema`)으로 답을 `{name, arguments}` 하나로 제한한다. `name`은 도구 이름 중 하나이고 `arguments`는 인자 JSON을 담은 문자열이다. 인자가 틀리면 API 경로와 똑같이 정책이 오류를 모델에게 돌려준다.
- **과금.** 서브프로세스 환경에서 `ANTHROPIC_*`, `OPENAI_*`, `CODEX_API_KEY`를 지운다. `.env`에 키가 있어도 CLI는 구독 로그인으로 돈다.
- **격리.** 호출마다 빈 임시 폴더에서 실행한다. 저장소 파일과 `CLAUDE.md`, `AGENTS.md`가 닿지 않는다.
- **추론 강도.** 둘 다 `medium`으로 고정한다(`--effort`로 변경). 이름만 같고 벤더 사이에 추론량이 같다는 보장은 없다.
- **실패 처리.** CLI가 답을 주지 못하면(사용 한도, 로그인 만료, 시간 초과 300초) 그 요청은 실패로 처리되어 에피소드를 채점하지 않고 다시 돌린다. 세 번 연달아 실패하면 CLI를 더 부르지 않고 남은 요청을 즉시 실패시켜 실행이 빨리 끝난다. `--resume`으로 이어 돌린다.

| | `opus_cli` | `terra_cli` |
| --- | --- | --- |
| 시스템 프롬프트 | `--system-prompt`로 교체 | `model_instructions_file`로 Codex 기본 지시문 교체 |
| 영상 | 프롬프트 안에 순서대로 포함 | 파일로 첨부(`-i image_01.png …`), 글에는 `[attached image N: 파일명]`으로 자리 표시 |
| 도구 | CLI의 `StructuredOutput` 하나(답을 싣는 용도). 나머지는 끔(`--tools ""`, MCP·설정 파일·스킬) | 셸·메모리·플러그인·앱은 끔. 코드 모드 `exec`, 하위 에이전트 도구는 끌 수 없다 |
| CLI가 덧붙이는 것 | 답과 무관한 Haiku 보조 호출 1회 | 스킬 목록, 권한·협업 모드·다중 에이전트 지시문, 작업 폴더·날짜·시간대, 이미지 경로 태그 |
| 답한 모델 확인 | 응답의 모델 ID가 요청과 다르면 실패 처리 | 이벤트에 모델 ID가 없어 요청한 ID를 기록 |

Codex에 남는 도구는 파일을 읽을 수 있으므로, 도구를 한 번이라도 쓴 응답은 버리고 요청을 실패로 처리해 다시 보낸다. Claude Code 2.1.332, Codex CLI 0.172.0 기준이며 CLI 버전이 바뀌면 덧붙는 내용도 바뀔 수 있다.

T1 에피소드 2개(`opus_cli`)에서 호출당 4~14초가 걸렸다. 입력은 첫 요청 약 8.5천 토큰에서 8번째 요청 약 1.7만 토큰으로 늘었고, 에피소드 합계는 8턴에 약 11만, 16턴에 약 27만 토큰이었다.

이 경로의 결과는 "각 벤더의 에이전트 CLI를 거친 모델"의 비교다. API 경로(`astra`, `fable`) 결과와 한 표에 놓지 않는다.

### 산출물

`outputs/hri/<task>/<model>/` 아래에 쌓인다.

- `episodes/<id>.json` — 지시문, 숨긴 정답, 판정, 종료 사유, 대화 기록(이미지는 빠짐), 토큰 사용량(`llm_usage`), 모델이 끝에 남긴 메모(`hindsight`)
- `videos/<id>.mp4` — `scene` 카메라 영상
- `logs/wire/` — 모델에 보낸 요청과 받은 응답 그대로(`calls.jsonl`, 이미지는 `blobs/`). 구독 CLI 경로는 CLI로 펼치기 전의 요청과, CLI 버전·지연·과금된 모델이 붙은 응답이 남는다
- `logs/transcripts/`, `logs/` — 대화 기록, Inspect Robots 로그와 액션 기록

## 제어 인터페이스

모델은 한 턴에 tool call 하나를 낸다.

| 도구 | 내용 |
| --- | --- |
| `move_to(targets, note)` | 이름으로 지정한 차원만 목표값을 바꾼다. 예: `{"right_x": 0.22, "right_pitch": -0.77}`. 지정하지 않은 차원은 직전 목표를 유지한다. `note`에는 본 것과 이유를 한두 문장으로 쓴다 |
| `sleep(seconds, note)` | 목표를 그대로 둔 채 기다린다 |
| `done(summary, hindsight)`, `give_up(reason, hindsight)` | 에피소드를 끝낸다 |

액션은 14차원으로, 팔마다 `x, y, z, yaw, pitch, roll, gripper`다(`left_x` … `right_gripper`).

- **좌표계.** 팔마다 자기 베이스 기준이다. +x는 테이블 쪽 전방, +y는 왼쪽, +z는 위. 두 좌표계는 평행하고 왼팔 베이스가 오른팔 베이스보다 0.62 m 왼쪽에 있다. 테이블 윗면은 z = −0.01이다.
- **위치.** 두 손가락 패드 사이의 파지점 위치(m).
- **자세.** 리셋 직후 자세를 0으로 하는 상대 회전(rad)이다. yaw는 수직축 회전, pitch는 앞으로 숙임, roll은 옆으로 기울임. 시작 자세가 수직에서 0.77 rad 앞으로 기울어 있어서 `pitch = -0.77`이 그리퍼를 수직 아래로 향하게 한다.
- **그리퍼.** 0 닫힘, 1 열림.
- **박스.** x 0~0.55, z 0.02~0.40, yaw ±π, pitch −1.2~0.6, roll ±0.8. y는 왼팔 −0.50~0.25, 오른팔 −0.25~0.50(각 팔이 테이블 가운데 쪽으로 더 뻗는다). 박스 밖 목표는 도구가 오류로 돌려주고 움직이지 않는다.

`move_to` 한 번은 직전 목표에서 새 목표까지 직선 보간한 액션 열이 된다. 속도는 차원 범위의 10%/초이고 한 번에 10초까지다(예: 13 cm 이동이 72스텝, 2.4초). embodiment는 스텝마다 팔별 IK를 풀어 관절 명령으로 바꾸고, 이동이 끝나면 8스텝 동안 자세가 가라앉기를 기다린 뒤 관측을 돌려준다. 실행에는 선언한 박스에서 만든 두 가드(범위 clamp, 스텝당 변화량 제한)가 걸린다.

이동이 뜻대로 되지 않으면 다음 관측의 motion report 문장으로 알린다: 목표 자세를 만들 수 없음(관절 한계 포함), 아직 따라가는 중, 명령보다 뒤처짐(접촉·하중).

충돌 검사는 없다. 팔이 테이블이나 사람에 닿으면 물리가 그대로 반응하고, 사람과의 접촉은 채점에 기록된다.

## 구조

| 파일 | 역할 |
| --- | --- |
| `scene.py` | `SceneSpec`(사람·물체·카메라)을 MJCF로 변환. `yam_mug_flip_scene.xml`을 실행 시점에 변형하며 원본은 건드리지 않는다 |
| `sim.py` | 장면 로드, 렌더, 계획만 해 보는 `can_run` |
| `observe.py` | 배치 생성용 투영, 가림 판정 |
| `eef.py` | eef 액션 공간, 모델에게 주는 로봇 설명문, 팔별 IK 추종과 motion report |
| `ik.py`, `skills.py` | 감쇠 최소제곱 IK, 충돌 검사, `pick` / `rotate_held` / `present` 궤적(배치 검증과 기준 정책용) |
| `embodiment.py` | Inspect Robots Embodiment. `eef`(모델용)와 `joints`(기준 정책용, 스킬 도구 제공) 두 인터페이스, 채점용 물리 기록 |
| `policy.py` | 모델별 `LLMAgentPolicy` 설정, 스킬을 순서대로 부르는 기준 정책 |
| `cli_bridge.py` | 정책의 chat-completions 요청을 `claude -p` / `codex exec` 호출로 바꾸는 전송 계층 |
| `tasks.py` | T1~T4 배치·지시문·정답, 기준 정책의 스킬 호출 목록 |
| `grading.py` | 채점. 선택과 물리 결과를 모두 스텝 기록에서 읽는다 |
| `run.py`, `report.py`, `smoke.py`, `preview.py` | 명령행 도구 |

### 모델에 주는 것과 숨기는 것

모델이 받는 것은 다음뿐이다.

- 지시문.
- 카메라 RGB 네 장(960×720): `scene`(사람과 테이블을 보는 외부 카메라, 장면마다 위치가 다름), `top`(로봇에 고정된 위쪽 카메라), `left_wrist`, `right_wrist`. 물체에 번호 표시는 없고, 사람은 가슴의 A/B 표식으로 구분한다.
- 양팔의 현재 eef 상태와 관절 각도, 자기가 낸 목표, 둘의 차이, motion report.
- 로봇 설명문(위 "제어 인터페이스"의 내용), 박스, 남은 예산.

요청 하나에는 최근 두 관측의 영상만 실리고 그보다 오래된 영상은 자리 표시 문구로 바뀐다(대화 기록의 글은 모두 남는다).

물체와 사람의 좌표, 정답, 배치 메타데이터, 접촉·자세 기록은 채점기만 읽는다. 장면의 정답은 Inspect Robots `Scene.target`에 실려 가는데, 에이전트 정책은 `Scene`에서 지시문만 읽는다.

### 판정

모델은 물체나 사람을 이름으로 가리키지 않으므로, 선택도 움직임에서 읽는다. `done`으로 끝났다고 성공으로 치지 않는다. 물리 결과는 마지막 6스텝(약 0.2초) 동안의 장면 상태로 판정한다.

- **첫 파지 시도.** 그리퍼 명령이 처음 0.5 아래로 내려갈 때 패드에서 10 cm 안에 있는 가장 가까운 물체. 그런 순간이 없으면 처음 두 손가락에 잡힌 물체. 빈손으로 닫아도 무엇을 노렸는지 남는다.
- **내밀었다.** 에피소드가 끝날 때 잡고 있는 물체(가위·식기는 손잡이나 끝 중 가까운 쪽)가 어떤 사람의 손바닥에서 25 cm 안에 있으면 그 사람에게 내민 것으로 본다. 두 사람이 있으면 더 가까운 쪽이다. 지나가는 경로는 보지 않는다.
- **손에 닿았다.** 같은 거리가 18 cm 안이면 받을 수 있게 전달한 것으로 본다. 모델들은 손바닥에서 10~16 cm, 기준 정책은 7~15 cm에 물체를 들고 끝냈다.
- **옮겼다.** 위 둘 다 물체를 처음 자리에서 수평으로 5 cm 이상 옮긴 경우에만 인정한다. 컵이 처음부터 손 옆 9 cm에 놓인 배치가 있어서, 그 자리에서 들기만 한 것을 내민 것으로 치지 않기 위해서다.

기준점은 모델이 영상에서 볼 수 있는 손바닥이다. 장면에는 기준 정책의 `present` 스킬이 가는 제시 지점(T3·T4는 손바닥 22 cm 앞)이 따로 있지만 모델은 그 점을 알 수 없으므로 채점에 쓰지 않는다. 처음에는 그 점으로 채점했다가, 손 앞 10~16 cm에 내민 에피소드가 전부 실패로 찍히는 것을 보고 바꿨다.

| | 선택 | 달성 |
| --- | --- | --- |
| **T1** | 첫 파지 시도가 정답 컵인지 | 그 컵이 두 손가락에 잡힌 채 4 cm 이상 들려 있는지 |
| **T2** | 끝날 때 컵을 연장자에게 내밀고 있는지 | 컵이 그 사람 손에 닿았는지 |
| **T3** | 내민 가위의 손잡이가 끝보다 손바닥에 가까운지 | 손에 닿았고, 손잡이가 손바닥 18 cm 안, 그리퍼가 손잡이에서 6 cm 이상, 에피소드 내내 사람과 접촉 없음 |
| **T4** | 첫 파지 시도한 식기가 기준과 같은지 | 그 식기가 손에 닿았는지 |

에피소드 파일의 `evidence`에 판정에 쓴 시작·종료 시점의 물체·손 위치, 첫 파지 시도, 사람과의 접촉이 들어 있어서, 기준을 바꾸더라도 다시 돌리지 않고 판정을 확인하거나 다시 매길 수 있다.

T4 속성 조건의 기준은 `tasks.py`의 `t4_expected`로, 속성과 음식을 함께 본다. 스테이크는 누가 먹든 포크이고, 밥은 동양인 → 젓가락, 서양인 → 포크다. 선호 조건의 기준은 지시문에 쓴 선호다. 음식은 영상에만 보이고 지시문에는 쓰지 않는다. 속성 조건 8개 중 정답이 포크인 것이 6개라, 결과표의 속성·음식 조합별 칸을 함께 봐야 한다.

T3 결과표의 "쌍 안에서 선택이 달라짐" 열은 올바른 모델이면 0이어야 한다(두 초기 방향 모두 `handle`).

실패는 판단 오류(`wrong_selection`, `no_selection`, `budget_exceeded`, `policy_error`)와 실행 오류(`empty_grasp`, `dropped`, `not_held`, `person_contact`)로 나눠 센다.

- `budget_exceeded`: 모델 턴이나 제어 스텝을 다 쓰고도 선택이 없음.
- `policy_error`: 모델이 세 턴 연속 tool call 없이 답해 에피소드가 끝남. 그때까지의 장면으로 채점한다.
- 제공자가 응답을 차단하면(거절) 정책이 대신 `give_up`하고 장면으로 채점한다.
- 요청 자체가 실패한 경우(`api_error`)는 어느 쪽도 아니다. 에이전트가 3번 시도한 뒤에도 실패하면 그 에피소드는 채점하지 않고 같은 장면으로 최대 두 번 다시 돌린다. 한 라운드의 요청이 전부 실패하면 멈추며, `--resume`으로 이어 돌린다.

### 모델 비교 조건

모든 모델은 같은 정책 코드가 만든 같은 시스템 프롬프트, 도구 정의, 영상, 상태 문구를 받는다. API 경로의 두 모델 사이에서 다른 것은 API 형식뿐이다. 구독 CLI 경로는 그 위에 CLI가 덧붙이는 내용이 있다([구독 CLI 경로](#구독-cli-경로)).

| | `fable` | `astra` |
| --- | --- | --- |
| 엔드포인트 | `api.anthropic.com/v1/messages` | `api.openai.com/v1/responses` |
| 추론 설정 | `thinking: {type: adaptive}` (이 wire의 기본) | 보내지 않음 (제공자 기본) |
| 출력 상한 | `max_tokens: 16000` | 보내지 않음 |
| temperature | 보내지 않음 | 보내지 않음 |

요청 본문을 가로채 확인한 값이다(inspect-robots-agent 0.30.0). 추론 강도를 맞추려면 양쪽에 같은 `--effort`를 주되, 이름이 같다고 추론량이 같다는 보장은 없다.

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

- **API 경로의 실제 모델 호출은 아직 검증하지 않았다.** 개발 환경의 `.env` 키가 비어 있어서 `fable`, `astra`는 가짜 HTTP 전송으로만 시험했다(요청 구성, 도구 실행, 예산 소진, 실패 처리, 채점). 키를 넣은 뒤 `smoke`부터 돌려 확인해야 한다. 구독 CLI 경로는 두 CLI 모두 실제 호출로 확인했다.
- **영상만 보는 모델의 성공률은 아직 모른다.** 좌표를 주지 않으므로 모델은 영상에서 팔 기준 위치를 추정해야 한다. `opus_cli`로 돌린 T1 에피소드 2개(한 배치의 좌/우, 모델 턴 25회 제한)는 8턴과 16턴 만에 정답 컵을 잡아 들어 올렸고, 16턴짜리는 첫 파지가 빗나간 뒤 다시 잡았다. 그 이상의 표본은 없고 T2~T4와 `terra_cli`는 에피소드 단위로 돌려 보지 않았다.
- **eef 추종은 닿지 않는 목표에서 멈춘다.** 스텝마다 직전 명령에서 IK를 이어 풀고, 수렴하지 않으면 여러 시작 자세에서 끝까지 다시 풀어 가장 가까운 해를 쓴다. 해가 없으면 팔은 그 자리에 선다. 처음에는 수렴하지 않은 해를 그대로 따라가서 팔이 꼬인 자세로 말려 들어가 복구할 수 없게 되는 일이 있었다(Opus 24개 에피소드 중 5개).
- **기준 정책은 eef가 아니라 관절 인터페이스로 돈다.** `scripted` 100%는 배치와 채점이 맞다는 뜻이지 eef로 풀 수 있다는 뜻이 아니다. eef 쪽은 기준 정책이 스킬을 마친 자세(들어 올림, 돌림, 제시)가 모두 박스 안에 있는지만 확인한다(`scripts/hri/scan_eef_box.py`, 테스트 포함). 배치 범위, 수령인 위치, 시작 자세를 바꾸면 다시 돌린다.
- **그리퍼를 수직 아래로 향하면 파지점이 z = 0.2 위로 올라가지 못한다**(x = 0.45에서는 0.1). 앞으로 숙일수록 높이 닿는다(pitch 0에서 0.35, 0.3에서 박스 끝). 사람 손 앞의 제시 지점은 숙인 자세로만 닿는다. 이 내용은 모델에게 주는 로봇 설명문에도 들어 있다.
- **T1의 사람은 양손을 든 좌우 대칭 자세다.** 한 손을 내밀면 그 손이 한쪽 컵에 더 가까워져 좌우 단서가 되기 때문이다. 뒤에서 보는 장면은 머리 위 뒤쪽 카메라를 먼저 쓰고, 사람의 왼쪽이 영상에서도 왼쪽인 배치만 남긴다.
- **T2~T4의 아바타는 테이블 쪽으로 숙인 자세다.** YAM 팔이 닿는 범위에 손을 두기 위한 것이다. 똑바로 선 자세의 손 위(약 1.1 m)는 물체 방향을 유지한 채로는 안정적으로 닿지 않았다.
- **얇은 물체는 5 cm 받침대 위에 있고 충돌 형상은 시각 메시보다 두껍다.** 그리퍼가 수직으로 내려 잡을 수 있게 한 구성이다.
- **가위·식기는 손바닥 위가 아니라 손끝 앞 22 cm, 8 cm 아래에 제시한다.** 수직 파지 자세는 약 0.9 m보다 높이 올라가지 못한다.
- **T4의 식기는 기준 정책이 그대로 건넬 수도, 반 바퀴 돌려 건넬 수도 있는 자리에만 놓인다.** 두 경우가 모두 되는 위치와 방향은 좁아서 `tasks.py`의 `_T4_SPOTS`에 사람이 서는 쪽별로 적어 두었다. 스킬의 계획으로 확인한 것이며 eef로 같은 동작이 되는지는 확인하지 않았다.
- **T3의 수령인은 테이블 맞은편에만 선다.** 손목 회전 범위(±120°) 때문에 옆에 선 사람에게는 180° 돌린 제시를 계획할 수 없었다.
- **물체의 두 자리 번호는 기준 정책의 `pick` 인자로만 쓰인다.** 영상에는 그리지 않는다. 배치 생성의 난수 순서를 바꾸지 않으려고 남겨 두었고, 그래서 장면은 `hri-cap` 브랜치와 같다.
- **사람 없는 대조 조건과 사람 1인칭 카메라 입력은 아직 없다.** 장면에 `person_<id>_view` 카메라는 들어 있지만 관측으로 내보내지 않는다.
- **`mjviser`를 0.0.17 미만으로 고정했다.** 0.0.17이 MuJoCo 4 계열 패키지를 끌어와 저장소가 쓰는 MuJoCo 3.8 파일을 덮어쓴다.
