"""Object-level masking edits on real photographs (COCO instance polygons) and matched control regions.

Masking is NOT inpainting: the object's pixels are replaced (gray / blurred / noise), which leaves a visible artifact. The artifact is the
same for the matched control mask, so the comparison target-vs-control isolates the dependence on THAT object. Limits: COCO
annotations are incomplete (an unannotated second instance may stay visible) and polygons are approximate.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GRAY = (124, 116, 104)  # ImageNet mean colour
FILLS = ("gray", "blur", "noise")


def polygons_mask(polys: List[List[float]], w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([(p[i], p[i + 1]) for i in range(0, len(p) - 1, 2)], fill=255)
    return np.asarray(im) > 0


def category_mask(instances, cat: str, w: int, h: int, shape: str = "polygon") -> np.ndarray:
    """Union of the category's instances. shape='polygon' follows the object outline (the outline itself can leak the category:
    a gray octagon on a pole is still a stop sign); shape='bbox' hides each instance's bounding rectangle (no silhouette, but
    also hides some context)."""
    if shape not in ("polygon", "bbox"):
        raise ValueError("shape must be 'polygon' or 'bbox'")
    m = np.zeros((h, w), dtype=bool)
    for ins in instances:
        if ins.category == cat and ins.iscrowd == 0 and ins.polygons:
            if shape == "polygon":
                m |= polygons_mask(ins.polygons, w, h)
            else:
                xs = [p[i] for p in ins.polygons for i in range(0, len(p) - 1, 2)]
                ys = [p[i + 1] for p in ins.polygons for i in range(0, len(p) - 1, 2)]
                m[max(0, int(min(ys))):min(h, int(max(ys)) + 1), max(0, int(min(xs))):min(w, int(max(xs)) + 1)] = True
    return m


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    im = Image.fromarray((mask * 255).astype("uint8")).filter(ImageFilter.MaxFilter(2 * radius + 1))
    return np.asarray(im) > 0


def default_radius(w: int, h: int) -> int:
    return max(1, round(0.008 * max(w, h)))


def apply_mask(img: Image.Image, mask: np.ndarray, fill: str = "gray", seed: int = 0) -> Image.Image:
    base = img.convert("RGB")
    a = np.asarray(base).copy()
    if fill == "gray":
        a[mask] = GRAY
    elif fill == "blur":
        b = np.asarray(base.filter(ImageFilter.GaussianBlur(0.05 * max(base.size))))
        a[mask] = b[mask]
    elif fill == "noise":
        a[mask] = np.random.default_rng(seed).integers(0, 256, (int(mask.sum()), 3), dtype=np.uint8)
    else:
        raise ValueError(f"unknown fill {fill!r}; choose from {FILLS}")
    return Image.fromarray(a)


def choose_control(instances, target_cat: str, target_mask: np.ndarray, w: int, h: int, rng: random.Random,
                   ratio_lo: float = 0.7, max_overlap: float = 0.1, radius: int = 1, shape: str = "polygon") -> Optional[Tuple[np.ndarray, str, float]]:
    """Matched control region: another category's instances (preferred) with area within [ratio_lo, 1/ratio_lo] of the target,
    overlapping the target by at most max_overlap of its own area; otherwise a same-area rectangle at a random free position.
    Returns (mask, 'instance:<category>' | 'rect', area ratio control/target) or None."""
    ta = int(target_mask.sum())
    if ta == 0:
        return None
    best = None
    for c in sorted({i.category for i in instances} - {target_cat}):
        m = dilate(category_mask(instances, c, w, h, shape), radius)
        a = int(m.sum())
        if a == 0:
            continue
        ratio = a / ta
        if ratio_lo <= ratio <= 1 / ratio_lo and (m & target_mask).sum() / a <= max_overlap:
            if best is None or abs(math.log(ratio)) < abs(math.log(best[2])):
                best = (m, f"instance:{c}", ratio)
    if best is not None:
        return best
    ys, xs = np.nonzero(target_mask)
    aspect = max(0.25, min(4.0, (ys.max() - ys.min() + 1) / max(1, xs.max() - xs.min() + 1)))
    rw = max(2, int(round(math.sqrt(ta / aspect))))
    rh = max(2, int(round(ta / rw)))
    if rw >= w or rh >= h:
        return None
    for _ in range(80):
        x0, y0 = rng.randint(0, w - rw), rng.randint(0, h - rh)
        m = np.zeros((h, w), dtype=bool)
        m[y0:y0 + rh, x0:x0 + rw] = True
        if (m & target_mask).sum() / m.sum() <= max_overlap:
            return m, "rect", m.sum() / ta
    return None
