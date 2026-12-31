"""Deterministic image-level splits and a test-access log (protocol section 6)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List

DEFAULT_FRACTIONS = {"dev": 0.2, "test": 0.8}


def assign_split(image_id: int, seed: int, fractions: Dict[str, float] = DEFAULT_FRACTIONS) -> str:
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    h = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2 ** 64
    acc = 0.0
    for name, frac in fractions.items():
        acc += frac
        if u < acc:
            return name
    return list(fractions)[-1]


def split_ids(ids: Iterable[int], seed: int, fractions: Dict[str, float] = DEFAULT_FRACTIONS) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {k: [] for k in fractions}
    for i in ids:
        out[assign_split(i, seed, fractions)].append(i)
    return out


def log_test_access(path: str | Path, **info) -> None:
    """Append one line per run that touches a test split. Never rewritten, never deleted by code."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}, default=str) + "\n")
