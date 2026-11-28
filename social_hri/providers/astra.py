"""OpenAI Responses API adapter for GPT-6 Astra."""

from __future__ import annotations

import base64
import time

import openai

from ..models import ModelConnectionError, ModelReply, ModelRequest

MODEL = "gpt-6-astra"


class AstraModel:
    name = "astra"

    def __init__(self, model: str = MODEL, max_output_tokens: int = 16000, client=None):
        self.model, self.max_output_tokens = model, max_output_tokens
        self.client = client or openai.OpenAI()

    def generate(self, request: ModelRequest) -> ModelReply:
        image = base64.standard_b64encode(request.image_png).decode("ascii")
        content = [
            {"type": "input_image", "image_url": f"data:image/png;base64,{image}"},
            {"type": "input_text", "text": request.text},
        ]
        started = time.monotonic()
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=request.system,
                input=[{"role": "user", "content": content}],
                max_output_tokens=self.max_output_tokens,
            )
        except openai.APIConnectionError as exc:
            raise ModelConnectionError(f"connection: {exc}") from exc
        except openai.RateLimitError as exc:
            raise ModelConnectionError(f"rate limit: {exc.message}") from exc
        except openai.APIStatusError as exc:
            raise ModelConnectionError(f"api status {exc.status_code}: {exc.message}") from exc
        usage, incomplete = response.usage, response.incomplete_details
        return ModelReply(
            text=response.output_text,
            model=response.model,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            latency_s=round(time.monotonic() - started, 3),
            meta={
                "provider": "openai",
                "status": response.status,
                "incomplete_reason": getattr(incomplete, "reason", None) if incomplete else None,
                "max_output_tokens": self.max_output_tokens,
            },
        )
