"""Provider adapters. Each converts the same ModelRequest to one provider's message format."""

from __future__ import annotations

PROVIDERS = ("astra", "fable")


def make_provider(name: str, model_id: str | None = None):
    if name == "fable":
        from .fable import FableModel

        return FableModel(**({"model": model_id} if model_id else {}))
    if name == "astra":
        from .astra import AstraModel

        return AstraModel(**({"model": model_id} if model_id else {}))
    raise ValueError(f"unknown model {name!r}; choose one of {PROVIDERS}")
