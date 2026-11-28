"""Claude Messages API adapter for Claude Fable 5.2."""

from __future__ import annotations

import base64
import time

import anthropic

from ..models import ModelConnectionError, ModelReply, ModelRequest

MODEL = "claude-fable-5-2"


class FableModel:
    name = "fable"

    def __init__(self, model: str = MODEL, max_tokens: int = 16000, effort: str | None = None, client=None):
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.client = client or anthropic.Anthropic()

    def generate(self, request: ModelRequest) -> ModelReply:
        image = base64.standard_b64encode(request.image_png).decode("ascii")
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
            {"type": "text", "text": request.text},
        ]
        # Thinking is always on for this model and sampling parameters are rejected, so neither
        # is sent. No refusal fallback either: another model must not answer in a comparison.
        options = {"output_config": {"effort": self.effort}} if self.effort else {}
        started = time.monotonic()
        try:
            with self.client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=request.system,
                messages=[{"role": "user", "content": content}],
                **options,
            ) as stream:
                message = stream.get_final_message()
        except anthropic.APIConnectionError as exc:
            raise ModelConnectionError(f"connection: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise ModelConnectionError(f"rate limit: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise ModelConnectionError(f"api status {exc.status_code}: {exc.message}") from exc
        details = message.stop_details
        return ModelReply(
            text="".join(block.text for block in message.content if block.type == "text"),
            model=message.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            latency_s=round(time.monotonic() - started, 3),
            meta={
                "provider": "anthropic",
                "stop_reason": message.stop_reason,
                "refusal_category": getattr(details, "category", None) if details else None,
                "effort": self.effort or "default",
                "max_tokens": self.max_tokens,
            },
        )
