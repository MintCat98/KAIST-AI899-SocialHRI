"""One model turn on a T1 scene: checks API access, image input and the tool call returned (no robot motion).

    uv run python -m social_hri.smoke --model fable
    uv run python -m social_hri.smoke --model astra
"""

from __future__ import annotations

import argparse
import json

from .embodiment import HriEmbodiment
from .policy import AGENT_MODELS, make_agent_policy
from .run import load_dotenv
from .sim import HriSim
from .tasks import t1_episodes, to_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(AGENT_MODELS), required=True)
    parser.add_argument("--model-id", help="override the provider model ID")
    args = parser.parse_args()

    load_dotenv()
    sim = HriSim()
    episode = t1_episodes(sim, n_layouts=1)[0]
    scene = to_task("smoke", [episode]).scenes[0]
    embodiment = HriEmbodiment([episode], sim=sim, control="eef")
    policy = make_agent_policy(args.model, args.model_id, max_llm_calls=1, wire_capture=False)
    policy.bind(embodiment.info)
    policy.reset(scene)
    chunk = policy.act(embodiment.reset(scene))
    embodiment.close()

    print(f"model: {policy.config.model} (wire: {policy.config.wire})")
    for message in policy.transcript():
        if message.get("role") != "assistant":
            continue
        if isinstance(message.get("content"), str) and message["content"]:
            print("--- text ---")
            print(message["content"])
        for call in message.get("tool_calls") or []:
            function = call["function"]
            print(f"--- tool call: {function['name']} ---")
            print(json.dumps(json.loads(function["arguments"]), ensure_ascii=False, indent=2))
    terminal = f", ending the episode ({chunk.terminal.kind})" if chunk.terminal else ""
    print(f"--- {len(chunk.actions)} actions would be played{terminal} ---")


if __name__ == "__main__":
    main()
