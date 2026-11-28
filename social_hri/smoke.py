"""Single-frame check of model access, image input and code return (no robot motion).

    uv run python -m social_hri.smoke --model fable
    uv run python -m social_hri.smoke --model astra
"""

from __future__ import annotations

import argparse

from .embodiment import HriEmbodiment
from .interpreter import PolicyCodeError, Program, extract_code
from .policy import CodePolicy
from .providers import PROVIDERS, make_provider
from .run import load_dotenv
from .sim import HriSim
from .tasks import t1_episodes, to_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=PROVIDERS, required=True)
    parser.add_argument("--model-id", help="override the provider model ID")
    args = parser.parse_args()

    load_dotenv()
    sim = HriSim()
    episode = t1_episodes(sim, n_layouts=1)[0]
    scene = to_task("smoke", [episode]).scenes[0]
    embodiment = HriEmbodiment([episode], sim=sim)
    policy = CodePolicy(make_provider(args.model, args.model_id))
    policy.bind(embodiment.info)
    policy.reset(scene)
    request = policy._request(embodiment.reset(scene))
    reply = policy.model.generate(request)
    embodiment.close()

    print(f"model returned: {reply.model}")
    print(f"tokens in/out: {reply.input_tokens}/{reply.output_tokens}, latency: {reply.latency_s}s, meta: {reply.meta}")
    print(f"image bytes sent: {len(request.image_png)}")
    print("--- reply ---")
    print(reply.text)
    try:
        Program(extract_code(reply.text), policy.cameras)
        print("--- code accepted by the interpreter ---")
    except PolicyCodeError as exc:
        print(f"--- code rejected: {exc} ---")


if __name__ == "__main__":
    main()
