"""Instance-level dependence on real photographs (protocol H1b / M3 on COCO).

For each COCO existence item whose object IS annotated, ask the same question on (a) the image with that object's pixels masked
and (b) the image with an area-matched CONTROL region masked (another object, or a rectangle). Among the items the model answers
'yes' on the clean image:
  persistence_target  P(still 'yes' | target masked)       persistence_control  P(still 'yes' | control masked)
  CSS_local = flip_target - flip_control  (the object-specific part of the answer change), shift = log-odds drop, shift-AUROC.
Also: does the text-only language prior predict which 'yes' answers survive the masking (right for the wrong reasons)?
Gold answers are NOT used: COCO misses instances, so the masked image may still contain the category; the control comparison is
what carries the inference. Thresholds must come from a pope_style dev run of the same model (calibration needs both classes).
"""
from __future__ import annotations

import json
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
from tqdm import tqdm

from ..datasets.coco import load_coco_instances
from ..datasets.coco_masks import load_instances_with_masks
from ..datasets.pope_style import build_pope_style
from ..datasets.splits import log_test_access, split_ids
from ..metrics.classification import auroc
from ..perturbations.mask_ops import FILLS, apply_mask, category_mask, choose_control, default_radius, dilate
from .counterfactual import cluster_bootstrap
from .probes import make_question


def select_items(pool, cats, info, n_images: int, seed: int, min_area: float = 0.005, max_area: float = 0.4, shape: str = "polygon"):
    items = [it for it in build_pope_style(pool, cats, n_images, seed) if it.kind == "pos"]
    keep, skipped = [], 0
    for it in items:
        rec = info[it.image_id]
        w, h = rec["width"], rec["height"]
        frac = category_mask(rec["instances"], it.category, w, h, shape).mean()   # area of the region that will actually be hidden
        if min_area <= frac <= max_area:
            keep.append(it)
        else:
            skipped += 1
    return keep, skipped


def run_masking(model, items, info, templates: Sequence[str], fills: Sequence[str], seed: int = 0, progress: bool = True,
                examples_dir: Optional[Path] = None, max_examples: int = 12, shape: str = "polygon") -> List[dict]:
    by_img: Dict[int, list] = defaultdict(list)
    for it in items:
        by_img[it.image_id].append(it)
    rows, n_ex = [], 0
    for image_id in tqdm(sorted(by_img), disable=not progress, desc="images"):
        rec = info[image_id]
        w, h = rec["width"], rec["height"]
        clean = Image.open(rec["path"]).convert("RGB")
        rad = default_radius(w, h)
        for it in by_img[image_id]:
            tm = dilate(category_mask(rec["instances"], it.category, w, h, shape), rad)
            ctrl = choose_control(rec["instances"], it.category, tm, w, h, random.Random(f"{seed}:{image_id}:{it.category}"), radius=rad, shape=shape)
            for fill in fills:
                im_t = apply_mask(clean, tm, fill, seed=image_id)
                im_c = apply_mask(clean, ctrl[0], fill, seed=image_id + 1) if ctrl else None
                if examples_dir is not None and n_ex < max_examples and ctrl is not None:
                    from .counterfactual import side_by_side
                    tri = Image.new("RGB", (w * 3 + 20, h), "black")
                    for k, im in enumerate((clean, im_t, im_c)):
                        tri.paste(im, (k * (w + 10), 0))
                    examples_dir.mkdir(parents=True, exist_ok=True)
                    tri.save(examples_dir / f"{n_ex:02d}_{it.category}_{fill}_{image_id}_ctrl-{ctrl[1].replace(':', '-')}.png")
                    n_ex += 1
                for ti, tpl in enumerate(templates):
                    q = make_question(tpl, it.category)
                    rows.append({"image_id": image_id, "scene_id": image_id, "category": it.category, "template_idx": ti, "fill": fill,
                                 "question": q, "shape": shape, "area_frac": float(tm.mean()), "control_type": ctrl[1] if ctrl else None,
                                 "control_area_ratio": float(ctrl[2]) if ctrl else None,
                                 "lo_clean": float(model.yes_no_logodds(clean, q)), "lo_target": float(model.yes_no_logodds(im_t, q)),
                                 "lo_control": float(model.yes_no_logodds(im_c, q)) if im_c is not None else None,
                                 "blind_lo": float(model.yes_no_logodds(None, q))})
    return rows


def aggregate_masking(rows: List[dict], thresholds: Dict[int, float], n_boot: int = 300, seed: int = 0) -> dict:
    out: dict = {"thresholds": thresholds, "fills": {}}
    for fill in sorted({r["fill"] for r in rows}):
        rs = [r for r in rows if r["fill"] == fill and r["lo_clean"] > thresholds.get(r["template_idx"], 0.0)]  # clean answer = yes
        us = [{**r, "has_ctrl": r["lo_control"] is not None} for r in rs]
        th = lambda r: thresholds.get(r["template_idx"], 0.0)  # noqa: E731

        def stat(fn):
            return lambda u: fn(u)

        def pers_t(u):
            return float(np.mean([r["lo_target"] > th(r) for r in u])) if u else float("nan")

        def matched(u):
            return [r for r in u if r["has_ctrl"]]

        def pers_c(u):
            m = matched(u)
            return float(np.mean([r["lo_control"] > th(r) for r in m])) if m else float("nan")

        def css(u):
            m = matched(u)
            return float(np.mean([r["lo_target"] <= th(r) for r in m]) - np.mean([r["lo_control"] <= th(r) for r in m])) if m else float("nan")

        def pers_t_matched(u):
            m = matched(u)
            return float(np.mean([r["lo_target"] > th(r) for r in m])) if m else float("nan")

        def shift_auc(u):
            m = matched(u)
            if not m:
                return float("nan")
            st = [r["lo_clean"] - r["lo_target"] for r in m]
            sc = [r["lo_clean"] - r["lo_control"] for r in m]
            return auroc(st + sc, [1] * len(st) + [0] * len(sc))

        def prior_auc(u):
            lab = [int(r["lo_target"] > th(r)) for r in u]
            return auroc([r["blind_lo"] for r in u], lab) if len(set(lab)) > 1 else float("nan")

        def conf_auc(u):
            lab = [int(r["lo_target"] > th(r)) for r in u]
            return auroc([r["lo_clean"] for r in u], lab) if len(set(lab)) > 1 else float("nan")

        ci = lambda fn: dict(zip(("est", "lo", "hi"), cluster_bootstrap(us, fn, n_boot, seed))) if us else None  # noqa: E731
        m = matched(us)
        out["fills"][fill] = {
            "n_rows_clean_yes": len(us), "n_with_control": len(m),
            "n_items_clean_yes": len({(r["image_id"], r["category"]) for r in us}),
            "control_types": {k: sum(1 for r in m if (r["control_type"] or "").split(":")[0] == k) for k in ("instance", "rect")},
            "persistence_target": ci(pers_t), "persistence_target_matched_subset": ci(pers_t_matched), "persistence_control": ci(pers_c),
            "CSS_local": ci(css), "shift_AUROC_target_vs_control": ci(shift_auc),
            "mean_shift_target": float(np.mean([r["lo_clean"] - r["lo_target"] for r in us])) if us else None,
            "mean_shift_control": float(np.mean([r["lo_clean"] - r["lo_control"] for r in m])) if m else None,
            "prior_predicts_persistence_AUROC": ci(prior_auc), "confidence_predicts_persistence_AUROC": ci(conf_auc)}
        out["fills"][fill].update(_extras(us, th, ci, n_boot, seed))
    return out


def _extras(us: List[dict], th, ci, n_boot: int, seed: int) -> dict:
    """Threshold sensitivity (the frozen threshold sits at log-odds -1.6 to -3.2, so 'yes' survives even when confidence collapses)
    and breakdowns that show where persistence comes from. Descriptive; subsets are small."""
    def at(thr):
        return lambda u: float(np.mean([r["lo_target"] > thr for r in u])) if u else float("nan")
    ex: dict = {"persistence_target_threshold_sensitivity": {"frozen": ci(lambda u: float(np.mean([r["lo_target"] > th(r) for r in u])) if u else float("nan")),
                                                           "at_zero": ci(at(0.0)), "logodds_above_5": ci(at(5.0))},
                "lo_target_quantiles_25_50_75": [float(x) for x in np.percentile([r["lo_target"] for r in us], [25, 50, 75])] if us else None}
    by_ct: dict = {}
    for ct in ("instance", "rect"):
        sub = [r for r in us if r["has_ctrl"] and (r["control_type"] or "").startswith(ct)]
        if len(sub) >= 5:
            f = lambda u: float(np.mean([r["lo_target"] <= th(r) for r in u]) - np.mean([r["lo_control"] <= th(r) for r in u])) if u else float("nan")  # noqa: E731
            by_ct[ct] = {"n": len(sub), "persistence_target": float(np.mean([r["lo_target"] > th(r) for r in sub])),
                         "persistence_control": float(np.mean([r["lo_control"] > th(r) for r in sub])),
                         "CSS_local": dict(zip(("est", "lo", "hi"), cluster_bootstrap(sub, f, n_boot, seed)))}
    ex["by_control_type"] = by_ct
    if len(us) >= 9:
        q = np.quantile([r["area_frac"] for r in us], [1 / 3, 2 / 3])
        bins = [("small", lambda a: a <= q[0]), ("medium", lambda a: q[0] < a <= q[1]), ("large", lambda a: a > q[1])]
        ex["by_object_area_tertile"] = {name: {"n": len([r for r in us if f(r["area_frac"])]),
                                               "area_frac_range": [float(min(r["area_frac"] for r in us if f(r["area_frac"]))), float(max(r["area_frac"] for r in us if f(r["area_frac"])))],
                                               "persistence_target": float(np.mean([r["lo_target"] > th(r) for r in us if f(r["area_frac"])]))}
                                        for name, f in bins if any(f(r["area_frac"]) for r in us)}
    cats: Dict[str, list] = defaultdict(list)
    for r in us:
        cats[r["category"]].append(r)
    ex["by_category_n_at_least_8"] = {c: {"n": len(v), "persistence_target": float(np.mean([r["lo_target"] > th(r) for r in v]))}
                                      for c, v in sorted(cats.items(), key=lambda kv: -len(kv[1])) if len(v) >= 8}
    return ex


def run_coco_masking(cfg: dict, model, out_root, allow_testing_only: bool = False, progress: bool = True,
                     test_log="results/test_access_log.jsonl"):
    from ..models.cache import CachedVLM
    from .engine import _git
    from .probes import DEFAULT_TEMPLATES
    testing_only = bool(model.metadata().get("testing_only"))
    if testing_only and not allow_testing_only:
        raise SystemExit("refusing to write results for a testing-only model")
    d, pr = cfg["dataset"], cfg.get("probe", {})
    if not pr.get("thresholds_file"):
        raise SystemExit("coco_masking needs probe.thresholds_file: the thresholds.json of a pope_style DEV run of the same model")
    th = {int(k): float(v) for k, v in json.loads(Path(pr["thresholds_file"]).read_text())["thresholds"].items()}
    split = d.get("our_split", "dev")
    images, cats = load_coco_instances(d["root"], d.get("split", "val2017"))
    info = load_instances_with_masks(d["root"], d.get("split", "val2017"))
    keep = set(split_ids([im.image_id for im in images], seed=d.get("split_seed", 0))[split])
    shape = cfg.get("masking", {}).get("shape", "polygon")
    items, skipped = select_items([im for im in images if im.image_id in keep], cats, info, d.get("n_images", 100), d.get("seed", 0),
                                  d.get("min_area_frac", 0.005), d.get("max_area_frac", 0.4), shape)
    if split == "test" and test_log and not testing_only:
        log_test_access(test_log, config=cfg["name"], model=model.metadata(), n_items=len(items), git=_git())
    fills = cfg.get("masking", {}).get("fills", ["gray"])
    templates = pr.get("templates", DEFAULT_TEMPLATES[:1])
    m = CachedVLM(model, cfg.get("cache", f"cache/{model.name}.sqlite"))
    out = Path(out_root) / f"{cfg['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    (out / "plots").mkdir(parents=True)
    t0 = time.perf_counter()
    rows = run_masking(m, items, info, templates, fills, d.get("seed", 0), progress, examples_dir=out / "examples", shape=shape)
    res = aggregate_masking(rows, th)
    res.update(n_items_selected=len(items), n_items_skipped_by_area=skipped, threshold_source=pr["thresholds_file"], mask_shape=shape)
    with open(out / "per_example.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    _plots(out, res, rows)
    (out / "manifest.json").write_text(json.dumps({
        "config": cfg, "model_metadata": model.metadata(), "git_commit": _git(), "python": platform.python_version(),
        "runtime": model.runtime_info() if hasattr(model, "runtime_info") else None, "n_rows": len(rows),
        "seconds": time.perf_counter() - t0, "cache_hits": m.hits, "cache_misses": m.misses,
        "note": "masking is not inpainting; COCO annotations are incomplete; gold answers are not used"}, indent=2, default=str))
    return out


def _plots(out: Path, res: dict, rows: List[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fills = [f for f, v in res["fills"].items() if v["persistence_target"]]
    if not fills:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(fills))
    for off, key, lab in ((-0.2, "persistence_target_matched_subset", "yes persists: target masked"), (0.2, "persistence_control", "yes persists: control masked")):
        est = [res["fills"][f][key]["est"] for f in fills]
        lo = [max(0, res["fills"][f][key]["est"] - res["fills"][f][key]["lo"]) for f in fills]
        hi = [max(0, res["fills"][f][key]["hi"] - res["fills"][f][key]["est"]) for f in fills]
        ax[0].bar(x + off, np.nan_to_num(est), 0.4, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], capsize=3, label=lab)
    ax[0].set_xticks(x); ax[0].set_xticklabels(fills); ax[0].set_ylim(0, 1.05); ax[0].legend(fontsize=7)
    ax[0].set_title("answers that stay 'yes' after masking (95% CI over images)")
    for f in fills:
        rs = [r for r in rows if r["fill"] == f and r["lo_control"] is not None]
        ax[1].hist([r["lo_clean"] - r["lo_target"] for r in rs], bins=30, alpha=0.5, label=f"target ({f})")
        ax[1].hist([r["lo_clean"] - r["lo_control"] for r in rs], bins=30, alpha=0.5, label=f"control ({f})")
    ax[1].set_xlabel("log-odds drop vs clean"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "plots" / "masking.png", dpi=150); plt.close(fig)
