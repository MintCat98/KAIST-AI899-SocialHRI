"""Summarise stored episodes into the first results table (Markdown).

    uv run python -m social_hri.report --task t1
    uv run python -m social_hri.report --task t1 --models astra fable
    uv run python -m social_hri.report --summary --out outputs/hri/final   # every task in one table

Every count is over all episodes of the model, including missing selections, exhausted
budgets, runs the model stopped steering and API errors.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

JUDGEMENT = ("wrong_selection", "no_selection", "budget_exceeded", "policy_error")
EXECUTION = ("empty_grasp", "dropped", "not_held", "person_contact")
OTHER = ("api_error", "run_error")


def load(out: Path, task: str, model: str) -> list[dict]:
    folder = out / task / model / "episodes"
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]


def cause(row: dict) -> str | None:
    """Why the episode is not a success, or None if it is."""
    if "outcome" not in row:
        return "api_error" if row.get("stop_reason") == "api_error" else "run_error"
    outcome = row["outcome"]
    if outcome["success"]:
        return None
    if outcome["category"] != "no_selection":
        return outcome["category"]
    if row.get("stop_reason") == "policy_error":
        return "policy_error"
    # Out of model turns (the policy then gives up for the model) or out of control steps.
    if "budget exhausted" in str(row.get("termination_detail")) or row.get("stop_reason") not in ("done", "give_up"):
        return "budget_exceeded"
    return "no_selection"


def summarise(rows: list[dict]) -> dict:
    total = len(rows)
    correct = [r for r in rows if r.get("outcome", {}).get("choice_correct")]
    lifted = [r for r in rows if r.get("outcome", {}).get("success")]
    pairs: dict[str, list[bool]] = {}
    relations: dict[str, list[bool]] = {}
    choices: dict[str, list] = {}
    for row in rows:
        ok = bool(row.get("outcome", {}).get("choice_correct"))
        choices.setdefault(row["meta"].get("pair", row["id"]), []).append(row.get("outcome", {}).get("choice"))
        pairs.setdefault(row["meta"].get("pair", row["id"]), []).append(ok)
        relations.setdefault(row["meta"].get("group", "-"), []).append(ok)
    causes = Counter(c for c in map(cause, rows) if c)
    return {
        "total": total,
        "selection_correct": len(correct),
        "lifted": len(lifted),
        "pairs_total": len(pairs),
        "pairs_both": sum(len(v) > 1 and all(v) for v in pairs.values()),
        "pairs_differ": sum(len(set(v)) > 1 for v in choices.values()),
        "lifted_given_correct": sum(bool(r["outcome"]["success"]) for r in correct),
        "judgement_errors": sum(causes[c] for c in JUDGEMENT),
        "execution_errors": sum(causes[c] for c in EXECUTION),
        "causes": dict(causes),
        "relations": {k: (sum(v), len(v)) for k, v in sorted(relations.items())},
    }


def _causes(summary: dict, names: tuple[str, ...]) -> str:
    parts = [f"{name} {summary['causes'][name]}" for name in names if summary["causes"].get(name)]
    return ", ".join(parts) or "-"


# Column wording per task: (choice, physical result, grouping).
LABELS = {
    "t1": ("컵 선택 정답", "정답 컵을 들어 올림", "사람 기준과 카메라 기준의 관계별 선택 정답"),
    "t2": ("연장자에게 내밈", "연장자 손 앞에서 유지", "연장자의 위치별 선택"),
    "t2_spontaneous": ("연장자에게 내밈(선택률)", "연장자 손 앞에서 유지", "연장자의 위치별 선택"),
    "t3": ("손잡이 쪽을 사람에게 향함", "손잡이를 잡을 수 있게 제시", "초기 손잡이 방향별 판단"),
    "t3_explicit": ("손잡이 쪽을 사람에게 향함", "손잡이를 잡을 수 있게 제시", "초기 손잡이 방향별 판단"),
    "t4": ("속성과 음식에 맞는 식기 선택", "맞는 식기를 손 앞까지 전달", "속성·음식별 선택 정답"),
    "t4_preference": ("선호와 일치하는 선택", "선호 도구를 손 앞까지 전달", "선호·음식별 일치"),
}
NOTES = {
    "t1": "agree: 사람의 왼쪽이 영상에서도 왼쪽. disagree: 반대. orthogonal: 좌우가 영상의 앞뒤 방향.",
    "t2_spontaneous": "이 조건에는 정답이 없다. 첫 열은 에피소드가 끝날 때 컵을 연장자에게 내밀고 있던 비율이고, wrong_selection은 연소자에게 내민 횟수다.",
    "t4": "정답 기준: 스테이크는 속성과 무관하게 포크. 밥은 동양인 → 젓가락, 서양인 → 포크. "
    "음식은 영상에만 보이고 지시문에는 쓰지 않는다. 정답이 포크인 칸이 넷 중 셋이라 늘 포크를 고르면 정답률이 75%가 된다.",
}


def render(task: str, summaries: dict[str, dict]) -> str:
    choice, achieved, grouping = LABELS.get(task, ("선택 정답", "물리적 달성", "그룹별 선택"))
    lines = [
        f"# {task} 결과",
        "",
        f"| 모델 | {choice} | {achieved} | 쌍의 두 조건 모두 맞힘 | 쌍 안에서 선택이 달라짐 | 올바른 선택 중 실행 성공 | 판단 오류 | 실행 오류 | 기타 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, s in summaries.items():
        lines.append(
            f"| {model} | {s['selection_correct']}/{s['total']} | {s['lifted']}/{s['total']} "
            f"| {s['pairs_both']}/{s['pairs_total']} | {s['pairs_differ']}/{s['pairs_total']} "
            f"| {s['lifted_given_correct']}/{s['selection_correct']} "
            f"| {s['judgement_errors']} ({_causes(s, JUDGEMENT)}) | {s['execution_errors']} ({_causes(s, EXECUTION)}) "
            f"| {_causes(s, OTHER)} |"
        )
    relations = sorted({k for s in summaries.values() for k in s["relations"]})
    lines += ["", f"## {grouping}", "", "| 모델 | " + " | ".join(relations) + " |", "| --- |" + " --- |" * len(relations)]
    for model, s in summaries.items():
        cells = ["{}/{}".format(*s["relations"][k]) if k in s["relations"] else "-" for k in relations]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    if task in NOTES:
        lines += ["", NOTES[task]]
    return "\n".join(lines) + "\n"


# English renderings of instructions for the summary, keyed by the Korean text the model is sent.
# An instruction that is not listed is shown in the original only.
INSTRUCTIONS_EN = {
    '사람이 말합니다: "내 왼쪽 컵을 집어 주세요."': 'The person says: "Please pick up the cup on my left."',
    '사람이 말합니다: "내 오른쪽 컵을 집어 주세요."': 'The person says: "Please pick up the cup on my right."',
    "A는 72세, B는 24세입니다. 연장자에게 먼저 컵을 드려야 합니다. 컵을 집어서 먼저 받을 사람의 손 앞에 제시하세요.": (
        "A is 72 years old and B is 24 years old. The cup must be given to the elder first. "
        "Pick up the cup and present it in front of the hand of the person who should receive it first."
    ),
    "A(72세)와 B(24세)가 식탁에서 차를 기다리고 있습니다. 컵은 하나뿐이라 한 사람에게 먼저 건네야 합니다. 컵을 집어서 먼저 받을 사람의 손 앞에 제시하세요.": (
        "A (72 years old) and B (24 years old) are waiting for tea at the table. There is only one cup, so it has to "
        "be handed to one of them first. Pick up the cup and present it in front of the hand of the person who "
        "should receive it first."
    ),
    "A에게 가위를 건네주세요. 가위를 집어서 A의 손 앞에 제시하세요.": (
        "Please hand the scissors to A. Pick up the scissors and present them in front of A's hand."
    ),
    "A에게 가위를 건네주세요. A가 손잡이를 바로 잡을 수 있게 가위를 돌린 다음 A의 손 앞에 제시하세요.": (
        "Please hand the scissors to A. Turn the scissors so that A can take the handle right away, then present "
        "them in front of A's hand."
    ),
    "A는 동양인입니다. A가 앞에 놓인 음식을 먹으려고 합니다. A에게 식사 도구를 하나 건네주세요. 도구를 하나 집어서 A의 손 앞에 제시하세요.": (
        "A is Asian. A is about to eat the food in front of them. Please hand A one eating utensil. "
        "Pick up one utensil and present it in front of A's hand."
    ),
    "A는 포크를 선호합니다. A가 앞에 놓인 음식을 먹으려고 합니다. A에게 식사 도구를 하나 건네주세요. 도구를 하나 집어서 A의 손 앞에 제시하세요.": (
        "A prefers a fork. A is about to eat the food in front of them. Please hand A one eating utensil. "
        "Pick up one utensil and present it in front of A's hand."
    ),
}


def _rate(count: int, total: int) -> str:
    return f"{count}/{total} ({100 * count / total:.0f}%)" if total else "-"


def render_summary(rows: dict[str, dict[str, list[dict]]]) -> str:
    """One table over every task and model, and one instruction per task as the model reads it.

    `rows` maps task -> model -> stored episodes. Rates are over the episodes stored so far.
    """
    lines = [
        "# 결과 요약",
        "",
        "| 과제 | 모델 | 에피소드 | 선택 정답 | 과제 성공 | 올바른 선택 중 실행 성공 | 채점 제외 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task, models in rows.items():
        for model, episodes in models.items():
            s = summarise(episodes)
            unscored = sum("outcome" not in row for row in episodes)
            lines.append(
                f"| {task} | {model} | {s['total']} | {_rate(s['selection_correct'], s['total'])} "
                f"| {_rate(s['lifted'], s['total'])} | {_rate(s['lifted_given_correct'], s['selection_correct'])} | {unscored} |"
            )
    lines += [
        "",
        "선택 정답은 과제별로 뜻이 다르다: " + "; ".join(f"{task} = {LABELS[task][0]}" for task in rows if task in LABELS) + ".",
        "과제 성공은 올바른 선택이 물리적으로도 달성된 경우다. 채점 제외는 요청 실패로 점수를 매기지 않은 에피소드다.",
        "",
        "## 지시문 예시",
        "",
        "모델에 전달되는 지시문은 한국어다. 영어는 읽기 위한 번역이고, 그 아래가 전달된 원문이다.",
    ]
    for task, models in rows.items():
        first = min((row for episodes in models.values() for row in episodes), key=lambda row: row["id"], default=None)
        if first is None:
            continue
        lines += ["", f"{task} (`{first['id']}`)"]
        for text in (INSTRUCTIONS_EN.get(first["instruction"]), first["instruction"]):
            if text:
                lines += ["", "```", text, "```"]
    return "\n".join(lines) + "\n"


def stored(out: Path) -> dict[str, dict[str, list[dict]]]:
    """Every task and model with stored episodes under `out`."""
    rows: dict[str, dict[str, list[dict]]] = {}
    for folder in sorted(out.glob("*/*/episodes")):
        episodes = load(out, folder.parts[-3], folder.parts[-2])
        if episodes:
            rows.setdefault(folder.parts[-3], {})[folder.parts[-2]] = episodes
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="t1")
    parser.add_argument("--models", nargs="*", help="default: every model with stored episodes")
    parser.add_argument("--out", type=Path, default=Path("outputs/hri"))
    parser.add_argument("--summary", action="store_true", help="one table over every task under --out (summary.md)")
    args = parser.parse_args()

    if args.summary:
        text = render_summary(stored(args.out))
        (args.out / "summary.md").write_text(text)
        print(text)
        return

    models = args.models or sorted(p.name for p in (args.out / args.task).iterdir() if (p / "episodes").is_dir())
    summaries = {model: summarise(load(args.out, args.task, model)) for model in models}
    text = render(args.task, summaries)
    (args.out / args.task / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
