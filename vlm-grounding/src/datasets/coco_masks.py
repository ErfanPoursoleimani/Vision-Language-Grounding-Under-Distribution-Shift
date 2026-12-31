"""COCO instance segmentations (polygons) for object-level edits. Crowd regions (RLE) are skipped: only polygon instances are used."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class Instance:
    category: str
    polygons: List[List[float]] = field(default_factory=list)  # flat [x1, y1, x2, y2, ...] lists
    area: float = 0.0
    iscrowd: int = 0


def load_instances_with_masks(root: str | Path, split: str = "val2017") -> Dict[int, dict]:
    root = Path(root)
    p = root / "annotations" / f"instances_{split}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found (see docs/datasets.md)")
    data = json.loads(p.read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {i["id"]: {"path": root / split / i["file_name"], "width": i["width"], "height": i["height"], "instances": []}
            for i in data["images"]}
    for a in data["annotations"]:
        seg = a.get("segmentation")
        polys = [q for q in seg if isinstance(q, list) and len(q) >= 6] if isinstance(seg, list) else []
        imgs[a["image_id"]]["instances"].append(Instance(cat[a["category_id"]], polys, float(a.get("area", 0.0)), int(a.get("iscrowd", 0))))
    return imgs
