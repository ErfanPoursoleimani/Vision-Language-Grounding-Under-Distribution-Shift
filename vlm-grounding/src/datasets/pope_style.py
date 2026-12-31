"""POPE-style existence probes built from COCO instance annotations.

This follows the polling idea of POPE (Li et al., EMNLP 2023) but is OUR OWN construction, not the
official POPE files: numbers are therefore not directly comparable to published POPE results.
Negatives = categories with no annotated instance in the image (COCO annotations are incomplete, so
some "negatives" may in fact be present: a known source of label noise). Negative sampling:
  random      uniformly from absent categories
  popular     the most frequent absent categories in the pool
  adversarial absent categories that co-occur most with the image's present categories
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Sequence

from .coco import CocoImage

KINDS = ("pos", "random", "popular", "adversarial")


@dataclass(frozen=True)
class ProbeItem:
    image_id: int
    category: str
    label: int  # 1 = present
    kind: str


def with_article(name: str) -> str:
    return ("an " if name[0].lower() in "aeiou" else "a ") + name


def build_pope_style(images: Sequence[CocoImage], all_categories: Sequence[str], n_images: int, seed: int,
                     n_pos: int = 3, n_neg: int = 3) -> List[ProbeItem]:
    # eligible = enough present objects for n_pos positives AND enough absent categories for n_neg negatives,
    # decided BEFORE sampling so the requested n_images is honoured whenever the pool allows it
    pool = [im for im in images if len(im.categories) >= n_pos and len(all_categories) - len(im.categories) >= n_neg]
    freq: Counter = Counter()
    cooc: dict = defaultdict(Counter)
    for im in pool:
        cats = sorted(im.categories)
        freq.update(cats)
        for a in cats:
            for b in cats:
                if a != b:
                    cooc[a][b] += 1
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n_images, len(pool)))
    chosen.sort(key=lambda im: im.image_id)
    items: List[ProbeItem] = []
    for im in chosen:
        present = sorted(im.categories)
        absent = sorted(c for c in all_categories if c not in im.categories)
        for c in rng.sample(present, n_pos):
            items.append(ProbeItem(im.image_id, c, 1, "pos"))
        for c in rng.sample(absent, n_neg):
            items.append(ProbeItem(im.image_id, c, 0, "random"))
        popular = sorted(absent, key=lambda c: (-freq[c], c))[:n_neg]
        items += [ProbeItem(im.image_id, c, 0, "popular") for c in popular]
        score = {c: sum(cooc[p][c] for p in present) for c in absent}
        adv = sorted(absent, key=lambda c: (-score[c], c))[:n_neg]
        items += [ProbeItem(im.image_id, c, 0, "adversarial") for c in adv]
    return items
