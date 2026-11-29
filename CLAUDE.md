# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A fork of `amazon-far/abc` (remote `upstream`). The upstream packages are `abc_minimal/` (ABC-DiT / ABC-VLA training and inference), `abc_sim/` (MuJoCo simulator and task catalogue) and `deploy/` (real-robot stack). Each has its own README with the full reference; read the relevant one before changing that package.

This fork adds `social_hri/`: Social-HRI tasks in which a language model writes a short Python policy (Code-as-Policies) that drives the simulated bimanual YAM arm next to a human avatar. Design background is in `docs/Social-HRI_Sim_Implementation_Plan.md`, usage and limits in `social_hri/README.md`. Active work happens here, on the `hri` branch.

Keep edits to the upstream packages minimal so the fork stays mergeable. So far `social_hri` needed only registry entries (`abc_sim/task_registry.py`, `abc_sim/task_specs.py`, `prepare.py`) and `pyproject.toml`.

## Commands

```bash
# Environment. Pin the interpreter: social_hri needs Python >= 3.11 (Inspect Robots).
uv sync --python 3.11 --extra hri --extra dev

# Assets (not in git; they land in abc_sim/models/assets/)
uv run prepare.py --sim-task hri_left_right_cup   # YAM arm and mug meshes
uv run python scripts/hri/prepare_ycb.py           # scissors and fork for T3/T4

# Tests (the only suite is tests/hri) and lint
uv run pytest tests/hri
uv run pytest tests/hri/test_pipeline.py::test_correct_pick_succeeds
uv run ruff check social_hri tests/hri scripts/hri

# Social-HRI runs: task is t1 | t2 | t2_spontaneous | t3 | t3_explicit | t4 | t4_preference
uv run python -m social_hri.run --task t1 --model scripted   # no API needed
uv run python -m social_hri.run --task t1 --model fable      # or astra; keys in .env
uv run python -m social_hri.run --task t1 --model opus_cli   # or terra_cli; subscription CLI login, no keys
uv run python -m social_hri.run --task t1 --model opus_cli --resume   # keep graded episodes, run the rest
uv run python -m social_hri.smoke --model fable              # one model call, no robot motion
uv run python -m social_hri.report --task t1                 # table from stored episodes
uv run python -m social_hri.preview                          # contact sheet of T1 policy images
```

- Tests that need meshes skip when the assets are missing, so a run with many skips means the two asset commands above were not run.
- `ruff check` is the lint gate for HRI code. Do not run `ruff format`: the repository is not formatted to it and long lines are normal. Lint findings inside `abc_sim/` predate this fork.
- Upstream training and policy evaluation (`train.py`, `eval_policy.py`, `viz_policy.py`) need Linux with an NVIDIA GPU: `torch` is only installed on Linux and batched eval uses MJWarp CUDA kernels. On macOS only single-environment MuJoCo (`abc_sim.make_env`) and everything in `social_hri` run. Commands are in the root README.
- `mjviser` is pinned below 0.0.17 in `pyproject.toml`. Newer releases pull `mujoco-core` 4.x into the same `mujoco/` directory as the pinned MuJoCo 3.8 and break `import mujoco`. Do not relax the pin without checking that.
- Rebuilding the default avatar needs Node: `cd scripts/hri && npm install`, then `uv run python scripts/hri/build_avatar.py` (`--pose hands_up` for the T1 avatar).

## abc_sim essentials

- `abc_sim.make_env(task=...)` builds `MuJoCoYAMEnv`. Actions are 14-D absolute joint targets, `[left joint1..6, left gripper, right joint1..6, right gripper]`, gripper 1 = open. One `step` is 17 physics substeps (about 30 Hz).
- `reset()` keeps the previous arm pose unless `forget_arm_state()` was called.
- Scene XML uses `meshdir="assets"` relative to `abc_sim/models/`; `reload_from_xml` handles the working directory. Compiling the XML yourself needs `cwd=abc_sim/models`.
- A new upstream-style task needs a scene XML plus entries in `task_registry.py`, `task_specs.py` and, for assets, `prepare.py` `SIM_TASK_PACKAGES`. The checklist is at the end of `abc_sim/README.md`.

## social_hri architecture

One episode flows through these pieces:

1. `tasks.py` builds `Episode`s: a `SceneSpec` (people, items, props, camera), the instruction, and the hidden answer. Layouts are a deterministic function of `(seed, layout index)` and come in pairs that differ in one variable (requested side, ages, start orientation, attribute).
2. `scene.py` turns a `SceneSpec` into MJCF by rewriting `abc_sim/models/yam_mug_flip_scene.xml` at run time. The original file is never edited.
3. `sim.py` (`HriSim`) loads it through the `hri` env task; `observe.py` draws the object ID tags on the policy image.
4. `embodiment.py` exposes the sim as an Inspect Robots `Embodiment`. Skills (`pick`, `rotate_held`, `present`) are contributed tools that return a whole joint trajectory as one `ActionChunk`; every step writes a physical trace to `StepResult.info`.
5. `policy.py` (`CodePolicy`) asks the model for code, validates and interprets it with `interpreter.py` (a generator that yields at each skill call), returns that skill's chunk, and resumes with the result built from the next observation. Budget: 3 replies, 8 skill calls.
6. `grading.py` scores from the record: the model's choice comes from the policy transcript, the physical outcome from the trace. `run.py` stores per-episode JSON, video and the exact request sent; `report.py` aggregates.

### Invariants to preserve

- **Information boundary.** The model receives only the policy image, the instruction, whether the gripper holds something, and the log of its own code and skill results. Answers travel in `Scene.target`; provider adapters in `providers/` never receive the scene (only stand-ins flagged `privileged` do). Anything that reaches the prompt or the scene's names must not encode the answer: item names are generic, props are named `prop_N`, ID labels are shuffled independently of position. `tests/hri` asserts parts of this; extend those checks when adding inputs.
- **No `exec`/`eval` of model code.** `interpreter.py` walks the AST of a whitelisted subset and rejects everything else before any skill runs.
- **Judgement and execution are graded separately.** `finish()` never counts as success. Keep new graders returning the common dict (`category`, `choice`, `choice_correct`, `achieved`, `success`, `detail`) so `report.py` works unchanged.
- **Layouts must be physically servable.** Generators keep a layout only if `HriSim.can_pick` / `can_run` can plan the full sequence, and the `scripted` baseline is expected to score 100% on every task. After touching `skills.py`, `ik.py`, scene geometry or a generator, rerun `--model scripted` for the affected tasks. Changing sampling changes every episode, so results from before and after are not comparable.
- **Model comparison stays clean.** Both providers get identical image bytes and text. The Fable adapter deliberately sets no refusal fallback (another model must not answer) and sends no sampling or thinking parameters. API failures raise `ModelConnectionError` and the episode is retried instead of being scored. The subscription CLI providers (`opus_cli`, `terra_cli`) keep the same rule with what the CLIs allow: API keys are stripped from the subprocess, each call runs in an empty folder, tools are off where possible, and a Codex reply that used a tool is discarded. Each CLI still adds context of its own, so their results are not comparable with the API providers; `social_hri/README.md` lists the differences.

### Robot facts that shaped the design

Learned by measurement; check them before designing a new motion or task.

- The fingers close along the grasp site's **y** axis, and the pads sit about 3.5 cm off the site (`PAD_CENTRE`). Skills aim the pad centre, not the site.
- The position servos are soft. Fast trajectories overshoot into objects, hence the low `JOINT_STEP` / `CARTESIAN_STEP`.
- A gripper pointing straight down cannot go above roughly 0.9 m; leaning grasps reach higher. This is why the avatar leans over the table and why thin objects sit on 5 cm holders and are offered in front of and below the fingertips.
- Wrist roll spans 240 degrees. `rotate_held` tries both directions and may first carry the object near the arm base to gain room. A 180-degree handover to a person at the side of the table could not be planned in any placement tried, so T3 recipients stand across the table.
- A held thin object can be presented both as picked and turned 180 degrees only in a narrow band of table positions and headings, and the band is not mirror-symmetric between the two arms. T4 samples from `_T4_SPOTS` in `tasks.py`, found by scanning `HriSim.can_run`; rescan before moving those spots or the recipient.
- Planners check collisions on a private `MjData`. Call `skills.sync(sim.data.qpos)` before planning (the embodiment does), and note that skills plan from the last commanded pose, not the measured one.

### Adding a Social-HRI task

Touch, in order: a generator and its branch in `scripted_answer` (`tasks.py`), a grader registered in `GRADERS` (`grading.py`), the task name in `TASKS` (`run.py`), column wording in `LABELS` (`report.py`), then tests. New graspable object kinds also need a builder in `scene.py` and a `Grasp` in `skills.py`.

### Avatar

`social_hri/assets/avatar/` holds `avatar.obj`, `avatar.png` and `avatar.json` in the frame x = forward, y = left, z = up, origin on the ground between the feet. Scene building and grading read palm position, collision shapes and label position from the JSON, so a replacement model must update it. `HRI_AVATAR_DIR` points at another folder. T1 uses a second pose of the same model, both hands raised symmetrically, from `social_hri/assets/avatar_hands_up/` (`HRI_AVATAR_HANDS_UP_DIR`); a scene picks its pose with `SceneSpec.pose`. Details are in the README beside the files.

## Conventions on this branch

- Commit in small logical units with messages like `feat(hri): ...`, `fix(deps): ...`, `docs(hri): ...`.
- Comments are minimal: only what the code cannot say, in English. `social_hri/README.md` and the avatar README are written in Korean.
- `.env` (API keys), `outputs/`, `cache/` and `abc_sim/models/assets/` are ignored and must stay out of commits.
