# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A fork of `amazon-far/abc` (remote `upstream`). The upstream packages are `abc_minimal/` (ABC-DiT / ABC-VLA training and inference), `abc_sim/` (MuJoCo simulator and task catalogue) and `deploy/` (real-robot stack). Each has its own README with the full reference; read the relevant one before changing that package.

This fork adds `social_hri/`: Social-HRI tasks in which a language model moves the simulated bimanual YAM arm next to a human avatar by emitting end-effector targets through tool calls, the same way the real-robot experiments are run. The policy is `LLMAgentPolicy` from `inspect-robots-agent`, used unchanged; the embodiment follows the `eef_pos` interface of `robocurve/inspect-robots-yam`. Usage and limits are in `social_hri/README.md`; `docs/Social-HRI_Sim_Implementation_Plan.md` is the original plan and still describes the earlier Code-as-Policies design, which lives on the `hri-cap` branch.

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
uv run python -m social_hri.smoke --model opus_cli           # one model call, no robot motion
uv run python -m social_hri.report --task t1                 # table from stored episodes
uv run python -m social_hri.preview                          # contact sheet of T1 scene images
uv run python scripts/hri/scan_eef_box.py                    # eef range of the scripted solutions
```

- Tests that need meshes skip when the assets are missing, so a run with many skips means the two asset commands above were not run.
- A model run costs real API money or subscription quota: up to 60 model turns per episode, each with camera images. Check with `smoke`, then `--layouts 1`, before a full task. Tests never call a model: `tests/hri/test_agent.py` runs the agent on a scripted `httpx.MockTransport`, `tests/hri/test_cli_bridge.py` replaces the CLI subprocess.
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
3. `sim.py` (`HriSim`) loads it through the `hri` env task and renders the cameras.
4. `embodiment.py` exposes the sim as an Inspect Robots `Embodiment` with two control interfaces on the same arms. `eef` (what a model drives) takes 14-D `eef_abs_pose` actions, `x, y, z, yaw, pitch, roll, gripper` per arm, and `eef.py` turns each into a joint command by per-step IK; a move that falls short is explained in `observation.extra["motion_report"]`. `joints` takes joint targets and contributes the skills (`pick`, `rotate_held`, `present`) as tools; only the scripted baseline uses it. Every step writes a physical trace to `StepResult.info` in both.
5. `policy.py` configures `LLMAgentPolicy` per provider (`make_agent_policy`). Each turn the model sees four camera images and the arms' state and answers with one tool call (`move_to`, `sleep`, `done`, `give_up`); the policy interpolates a `move_to` into an action chunk. Budget: 60 model turns, 6000 control steps. `ScriptedPolicy` runs the skill calls of `tasks.scripted_plan`. For `opus_cli` / `terra_cli` the same policy is given `cli_bridge.CliTransport` as its HTTP transport: each chat-completions request becomes one `claude -p` or `codex exec` call, with the conversation flattened into one prompt and the reply constrained by the CLI's structured output to a single `{name, arguments}` tool call.
6. `grading.py` scores from the trace alone, the choice as well as the physical outcome. `run.py` stores per-episode JSON and video (requests and conversations are kept by the agent under `logs/`); `report.py` aggregates.

### Invariants to preserve

- **Information boundary.** The model receives only the camera images, the instruction, the arms' own state and motion reports, and the rig description in `eef.DOCS`. It gets no object or person coordinates and the images carry no object IDs. Answers travel in `Scene.target`, which the agent policy never reads. Anything that reaches the prompt or the scene's names must not encode the answer: item names are generic and props are named `prop_N`. `tests/hri/test_agent.py` asserts this on the first request; extend it when adding inputs. In eef control the embodiment must contribute no tools, or the model would be offered the skills.
- **The eef interface mirrors the real rig.** Labels, frames, the start-relative orientation convention and the motion-report wording follow inspect-robots-yam, and the tool descriptions come from the framework, which states that rotations are relative to the trial's start orientation. Do not change these conventions on one side only. Statements in `eef.DOCS` are measured facts about the sim; re-measure before editing them (a test pins the straight-down pitch).
- **Judgement and execution are graded separately, both from motion.** A model names nothing, so its choice is the object a closing gripper was at and the person at whose palm the object is held at the end. `done` never counts as success. A handover is measured from the palm, which the model can see, never from the presentation point of the scripted `present` skill, which it cannot know: grading by that point scored every real handover as a failure. The radii in `grading.py` come from measured scene geometry and from where models and the baseline actually hold items (see the comments there); check them against new layouts before changing either. Each episode file keeps the `evidence` its verdict was read from. Keep graders returning the common dict (`category`, `choice`, `choice_correct`, `achieved`, `success`, `detail`) so `report.py` works unchanged.
- **Layouts must be physically servable.** Generators keep a layout only if `HriSim.can_pick` / `can_run` can plan the full sequence, and the `scripted` baseline is expected to score 100% on every task. That baseline runs on the joint interface, so it says nothing about eef control; for that, the eef action box must contain every pose the scripted solutions end a skill in (`scripts/hri/scan_eef_box.py`, also a test). After touching `skills.py`, `ik.py`, `eef.py`, scene geometry or a generator, rerun `--model scripted` for the affected tasks and the scan. Changing sampling changes every episode, so results from before and after are not comparable. Item labels are no longer shown but are still drawn from the generators' random streams, which keeps the scenes identical to those on `hri-cap`.
- **Model comparison stays clean.** Both providers get the same system prompt, tool definitions, images and state text from the same policy code. Only the wire differs: Anthropic Messages for `fable` (which requests adaptive thinking and a 16000-token cap) and OpenAI Responses for `astra`; neither sends a temperature or an effort unless `--effort` is given. A request that fails (`api_error`) is never scored and the episode is rerun; a model that stops calling tools, is blocked by the provider, or runs out of turns is scored from the scene. Runs apply the `clamp` and `delta-limit` guards, as the inspect-robots CLI does. The subscription CLI path keeps the same rule with what the CLIs allow: API keys are stripped from the subprocess, each call runs in an empty folder, tools are off where possible, a Claude reply from another model and a Codex reply that used a tool fail the request, and no fallback model is set. Each CLI still adds context of its own, so their results are not comparable with the API providers; `social_hri/README.md` lists the differences. Change the bridge only in ways that keep the policy's own text intact: it may add the tool list and the reply rule, nothing task-specific.

### Robot facts that shaped the design

Learned by measurement; check them before designing a new motion or task.

- The fingers close along the grasp site's **y** axis, and the pads sit about 3.5 cm off the site (`PAD_CENTRE`). Skills aim the pad centre, not the site.
- The position servos are soft. Fast trajectories overshoot into objects, hence the low `JOINT_STEP` / `CARTESIAN_STEP`.
- A gripper pointing straight down cannot go above roughly 0.9 m; leaning grasps reach higher. This is why the avatar leans over the table and why thin objects sit on 5 cm holders and are offered in front of and below the fingertips.
- Wrist roll spans 240 degrees. `rotate_held` tries both directions and may first carry the object near the arm base to gain room. A 180-degree handover to a person at the side of the table could not be planned in any placement tried, so T3 recipients stand across the table.
- A held thin object can be presented both as picked and turned 180 degrees only in a narrow band of table positions and headings, and the band is not mirror-symmetric between the two arms. T4 samples from `_T4_SPOTS` in `tasks.py`, found by scanning `HriSim.can_run`; rescan before moving those spots or the recipient.
- Planners check collisions on a private `MjData`. Call `skills.sync(sim.data.qpos)` before planning (the embodiment does), and note that skills plan from the last commanded pose, not the measured one.
- Eef control has no collision check: the arm meets the table, objects and the person through physics only, and person contact is recorded for grading.
- In each arm's base frame the table top is at z = -0.01 and the home pose leans the tool 0.77 rad forward of straight down. Pointing straight down, the pad centre reaches only about z = 0.2 (0.1 at x = 0.45); at pitch 0 it reaches 0.35.
- Two people's hands lie as little as 0.24 m apart, and a cup can start 0.09 m beside a hand. This is why grading reads who an object is offered to from the final pose only, takes the nearest palm, and asks that the object was carried at least 5 cm.
- Per-step IK must not follow an iterate that did not converge: it drifts a little each step and winds the arm into a pose no later target can be reached from. `ArmTracker.solve` re-solves from several start poses and holds still when there is no solution; `tests/hri/test_eef.py` pins the case that used to wind up.

### Adding a Social-HRI task

Touch, in order: a generator and its branch in `scripted_plan` (`tasks.py`), a grader registered in `GRADERS` (`grading.py`), the task name in `TASKS` (`run.py`) and `GENERATORS` (`scripts/hri/scan_eef_box.py`), column wording in `LABELS` (`report.py`), then tests. New graspable object kinds also need a builder in `scene.py` and a `Grasp` in `skills.py`.

### Avatar

`social_hri/assets/avatar/` holds `avatar.obj`, `avatar.png` and `avatar.json` in the frame x = forward, y = left, z = up, origin on the ground between the feet. Scene building and grading read palm position, collision shapes and label position from the JSON, so a replacement model must update it. `HRI_AVATAR_DIR` points at another folder. T1 uses a second pose of the same model, both hands raised symmetrically, from `social_hri/assets/avatar_hands_up/` (`HRI_AVATAR_HANDS_UP_DIR`); a scene picks its pose with `SceneSpec.pose`. Details are in the README beside the files.

## Conventions on this branch

- Commit in small logical units with messages like `feat(hri): ...`, `fix(deps): ...`, `docs(hri): ...`.
- Comments are minimal: only what the code cannot say, in English. `social_hri/README.md` and the avatar README are written in Korean.
- `.env` (API keys), `outputs/`, `cache/` and `abc_sim/models/assets/` are ignored and must stay out of commits.
