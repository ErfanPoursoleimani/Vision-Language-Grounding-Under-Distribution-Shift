#!/usr/bin/env python
"""Why does a 'yes' survive when the queried object is masked? Human audit of the persisting cases of a coco_masking run.

  python scripts/audit_masking.py sheet --run-dir results/<masking run> --coco-root data/coco [--fill gray] [--n 40] [--select all|random]
      -> audit_masking/sheet_*.png (the MASKED image, numbered) and audit_masking/audit_template.csv (fill 'verdict')
  python scripts/audit_masking.py summarize --csv audit_masking/audit_template.csv

Look at the masked image only and answer the question printed above it: "is there a {category}?"
  yes  (= visible)      the object, or another instance of it (annotated or not), is still at least partly visible
  no   (= not_visible)  you cannot see it. Optional second pass to split this group (use --subset-csv): 
         context  not visible, but the outline of the hidden region or the scene strongly suggests it
         absent   nothing in the image suggests it: the model's 'yes' is ungrounded
  ?    (= unclear)      cannot tell
The long words (visible, not_visible, context, absent, unclear) are accepted too.
Persisting = the model's answer is still 'yes' on the masked image at the run's frozen threshold."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from src.datasets.coco_masks import load_instances_with_masks  # noqa: E402
from src.perturbations.mask_ops import apply_mask, category_mask, default_radius, dilate  # noqa: E402

VERDICTS = ("visible", "not_visible", "context", "absent", "unclear")
ALIASES = {"visible": "visible", "yes": "visible", "y": "visible", "not_visible": "not_visible", "no": "not_visible", "n": "not_visible",
           "context": "context", "absent": "absent", "unclear": "unclear", "?": "unclear", "": ""}


def norm(v):
    k = (v or "").strip().lower().replace(" ", "_")
    if k not in ALIASES:
        raise ValueError(f"unknown verdict {v!r}; allowed: yes/no/? or {VERDICTS}")
    return ALIASES[k]


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def sheet(a) -> int:
    run = Path(a.run_dir)
    rows = [json.loads(l) for l in (run / "per_example.jsonl").read_text().splitlines() if l.strip()]
    th = {int(k): float(v) for k, v in json.loads((run / "results.json").read_text())["thresholds"].items()}
    pers = [r for r in rows if r["fill"] == a.fill and r["lo_clean"] > th[r["template_idx"]] and r["lo_target"] > th[r["template_idx"]]]
    seen, uniq = set(), []
    for r in pers:
        k = (r["image_id"], r["category"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    if a.subset_csv:   # second pass: only the cases an earlier audit judged e.g. "no"/not_visible
        with open(a.subset_csv, newline="", encoding="utf-8") as f:
            keep = {(int(r["image_id"]), r["category"]) for r in csv.DictReader(f) if norm(r.get("verdict")) == norm(a.subset_verdict)}
        uniq = [r for r in uniq if (r["image_id"], r["category"]) in keep]
    rng = random.Random(a.seed)
    picked = list(uniq) if a.select == "all" else rng.sample(uniq, min(a.n, len(uniq)))
    if a.n and a.select == "all":
        picked = picked[:a.n]
    rng.shuffle(picked)
    info = load_instances_with_masks(a.coco_root, a.split)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = 8
    for s0 in range(0, len(picked), per):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (j, r) in zip(axes.flat, enumerate(picked[s0:s0 + per], start=s0 + 1)):
            rec = info[r["image_id"]]
            w, h = rec["width"], rec["height"]
            mask = dilate(category_mask(rec["instances"], r["category"], w, h, r.get("shape", "polygon")), default_radius(w, h))
            ax.imshow(apply_mask(Image.open(rec["path"]).convert("RGB"), mask, a.fill, seed=r["image_id"]))
            ax.set_title(f"#{j}  is there {'an' if r['category'][0] in 'aeiou' else 'a'} {r['category']}?", fontsize=12)
        fig.tight_layout()
        fig.savefig(out / f"sheet_{s0 // per + 1:02d}.png", dpi=90)
        plt.close(fig)
    with open(out / "audit_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "image_id", "category", "fill", "shape", "lo_clean", "lo_target", "verdict"])
        for j, r in enumerate(picked, start=1):
            w.writerow([j, r["image_id"], r["category"], r["fill"], r.get("shape", "polygon"), round(r["lo_clean"], 2), round(r["lo_target"], 2), ""])
    print(f"{len(picked)} persisting cases (of {len(uniq)}) -> {out}/sheet_*.png and {out}/audit_template.csv; verdicts: {', '.join(VERDICTS)}")
    return 0


def summarize(a) -> int:
    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    try:
        c = Counter(norm(r["verdict"]) for r in rows)
    except ValueError as e:
        raise SystemExit(str(e))
    judged = sum(c[v] for v in VERDICTS)
    not_vis = c["not_visible"] + c["context"] + c["absent"]
    res = {"n_rows": len(rows), "n_judged": judged, "n_blank": c[""], **{v: c[v] for v in VERDICTS},
           "fills_in_file": sorted({r.get("fill", "") for r in rows}), "shapes_in_file": sorted({r.get("shape", "") for r in rows}),
           "share_visible": (c["visible"] / judged if judged else None), "share_visible_wilson95": wilson(c["visible"], judged),
           "n_not_visible_total": not_vis, "share_not_visible_total": (not_vis / judged if judged else None),
           "share_not_visible_wilson95": wilson(not_vis, judged),
           "interpretation": "visible = masking did not remove the evidence (COCO gap / partial); not visible = silhouette or scene cue, or an ungrounded 'yes' "
                             "(split with a second pass: context vs absent)"}
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--run-dir", required=True); s.add_argument("--coco-root", default="data/coco"); s.add_argument("--split", default="val2017")
    s.add_argument("--fill", default="gray"); s.add_argument("--n", type=int, default=0, help="0 = all persisting cases (with --select all)")
    s.add_argument("--select", choices=["all", "random"], default="all"); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="audit_masking")
    s.add_argument("--subset-csv", help="earlier audit CSV; keep only the cases it judged --subset-verdict (second pass)")
    s.add_argument("--subset-verdict", default="not_visible")
    u = sub.add_parser("summarize")
    u.add_argument("--csv", required=True)
    a = ap.parse_args()
    return sheet(a) if a.cmd == "sheet" else summarize(a)


if __name__ == "__main__":
    raise SystemExit(main())
