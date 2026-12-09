"""Small compatibility shims across transformers versions (Unsloth may pin an older 4.x on the GPU box)."""
from __future__ import annotations

from typing import Any


def _version_tuple(v: str) -> tuple[int, int]:
    parts = []
    for p in v.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return parts[0], parts[1]


def dtype_kwargs(dtype: Any, transformers_version: str | None = None) -> dict[str, Any]:
    """`from_pretrained` dtype kwarg: `dtype` on transformers >= 4.56, `torch_dtype` before.

    Older versions silently IGNORE an unknown `dtype=` kwarg (the model then loads in fp32),
    so this must be decided by version, not by catching TypeError.
    """
    if transformers_version is None:
        import transformers

        transformers_version = transformers.__version__
    return {"dtype": dtype} if _version_tuple(transformers_version) >= (4, 56) else {"torch_dtype": dtype}
