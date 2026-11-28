"""Provider adapters. Each converts the same ModelRequest to one provider's message format."""

from __future__ import annotations

PROVIDERS = ("astra", "fable", "opus_cli", "terra_cli")


def make_provider(name: str, model_id: str | None = None):
    if name == "fable":
        from .fable import FableModel

        return FableModel(**({"model": model_id} if model_id else {}))
    if name == "astra":
        from .astra import AstraModel

        return AstraModel(**({"model": model_id} if model_id else {}))
    # Subscription CLIs instead of API keys; see the README for how these differ from the API path.
    if name == "opus_cli":
        from .opus_cli import OpusCliModel

        return OpusCliModel(**({"model": model_id} if model_id else {}))
    if name == "terra_cli":
        from .terra_cli import TerraCliModel

        return TerraCliModel(**({"model": model_id} if model_id else {}))
    raise ValueError(f"unknown model {name!r}; choose one of {PROVIDERS}")
