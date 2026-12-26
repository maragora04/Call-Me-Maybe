"""Load the vocabulary and map token ids to their text."""

import json
from pathlib import Path


def load_vocab(path: str) -> dict[int, str]:
    """Return a mapping token id -> decoded text (Ġ becomes a space)."""
    with Path(path).open(encoding="utf-8") as f:
        raw: dict[str, int] = json.load(f)
    return {
        tid: tok.replace("Ġ", " ").replace("Ċ", "\n")
        for tok, tid in raw.items()
    }
