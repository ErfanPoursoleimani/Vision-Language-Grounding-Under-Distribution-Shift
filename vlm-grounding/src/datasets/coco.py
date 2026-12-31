"""Local COCO instances loader. Expects the official layout:
   <root>/<split>/<file>.jpg   and   <root>/annotations/instances_<split>.json   (e.g. split='val2017')
Nothing is downloaded here; see docs/datasets.md for sources and license reminders.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class CocoImage:
    image_id: int
    path: Path
    width: int
    height: int
    area_frac: Dict[str, float] = field(default_factory=dict)  # category -> summed instance area / image area (can exceed 1 with overlaps)

    @property
    def categories(self) -> set:
        return set(self.area_frac)


def load_coco_instances(root: str | Path, split: str = "val2017") -> Tuple[List[CocoImage], List[str]]:
    root = Path(root)
    ann_path = root / "annotations" / f"instances_{split}.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"{ann_path} not found. Download COCO {split} images + annotations first (docs/datasets.md).")
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    cat_name = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {i["id"]: CocoImage(i["id"], root / split / i["file_name"], i["width"], i["height"]) for i in data["images"]}
    for a in data["annotations"]:
        im = imgs[a["image_id"]]
        name = cat_name[a["category_id"]]
        im.area_frac[name] = im.area_frac.get(name, 0.0) + a["area"] / float(im.width * im.height)
    return sorted(imgs.values(), key=lambda x: x.image_id), sorted(cat_name.values())
