# 아바타 에셋

| 항목 | 값 |
| --- | --- |
| 원본 | [tevy · Casual Walker](https://tevy.dev/models/casual-walker) v1 LOD1 (`https://tevy.dev/models/casual-walker/v1/lod1.glb`) |
| 라이선스 | CC0 1.0 (제작자 표기) |
| 변환 | `scripts/hri/build_avatar.py` — meshopt·KTX2 해제, 받기 자세를 정점에 적용, 축을 x=정면·y=왼쪽·z=위로 변환 |

이 폴더는 한 손을 내민 받기 자세이고 T2~T4가 쓴다. T1은 같은 모델에 양손을 든 자세를 적용한 `../avatar_hands_up/`을 쓴다. 두 폴더의 파일 구성은 같다.

파일은 세 개다.

- `avatar.obj` — 삼각형 메시. 단위 m, 원점은 두 발 사이 바닥, **x=정면, y=왼쪽, z=위**.
- `avatar.png` — `avatar.obj`의 UV에 맞는 base color 텍스처.
- `avatar.json` — 장면 생성기와 채점기가 읽는 값. 모두 위 좌표계 기준이다.

## 직접 만든 모델로 교체하기

1. Blender에서 포즈를 메시에 적용하고 삼각화한 OBJ를 내보낸다. Forward `X`, Up `Z`, 스케일 m. 원점은 두 발 사이 바닥에 둔다.
2. `avatar.obj`, `avatar.png`를 같은 이름으로 덮어쓴다. 다른 이름을 쓰려면 `avatar.json`의 `mesh`, `texture`를 바꾼다. 텍스처가 없으면 `texture`를 `null`로 두고 `rgba`를 넣는다.
3. `avatar.json`에서 자세에 따라 달라지는 값을 고친다.
   - `palm_center`, `palm_normal`: 받는 손바닥 중심과 법선. 제시 위치와 T3 판정에 쓴다.
   - `chest_label`: A/B 표식을 붙일 가슴 앞면 위치.
   - `head`: 머리 관절 위치(사람 1인칭 카메라용).
   - `collision`: 몸통·팔·손의 단순 충돌 형상(`capsule`의 `fromto`, `sphere`의 `pos`).
   - `source`: 출처·버전·라이선스·변환 내용.
4. `uv run python -m social_hri.preview`로 렌더를 확인한다.

저장소 밖의 폴더를 쓰려면 환경변수 `HRI_AVATAR_DIR`에 위 세 파일이 든 경로를 지정한다. 양손을 든 자세는 `HRI_AVATAR_HANDS_UP_DIR`이다.

## 기본 아바타 다시 만들기

```bash
(cd scripts/hri && npm install)
uv run python scripts/hri/build_avatar.py            # 받기 자세
uv run python scripts/hri/build_avatar.py --pose hands_up  # 양손을 든 자세 (../avatar_hands_up/)
uv run python scripts/hri/build_avatar.py --pose rest  # 원본 A자 자세
```
