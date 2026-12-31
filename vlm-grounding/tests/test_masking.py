import json
import random

import numpy as np
import pytest
from PIL import Image

from src.datasets.coco_masks import Instance, load_instances_with_masks
from src.evaluation.engine import TASKS
from src.evaluation.masking import aggregate_masking
from src.models import build_model
from src.perturbations.mask_ops import apply_mask, category_mask, choose_control, dilate, polygons_mask

W, H = 80, 60
CATS = ["person", "car", "dog", "umbrella", "chair", "cup", "bus", "orange"]


def rect(x0, y0, x1, y1):
    return [float(x0), float(y0), float(x1), float(y0), float(x1), float(y1), float(x0), float(y1)]


@pytest.fixture()
def coco_seg(tmp_path):
    rng = random.Random(2)
    root = tmp_path / "coco"
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    images, anns, aid = [], [], 1
    slots = [(4, 4), (44, 4), (4, 34), (44, 34)]   # four free 30x22 slots, never overlapping
    for i in range(1, 61):
        fn = f"{i:06d}.jpg"
        v = rng.randint(40, 215)
        Image.new("RGB", (W, H), (v, v, v)).save(root / "val2017" / fn)
        images.append({"id": i, "file_name": fn, "width": W, "height": H})
        for slot, c in zip(slots, rng.sample(range(len(CATS)), rng.randint(3, 4))):
            x, y = slot
            anns.append({"id": aid, "image_id": i, "category_id": c + 1, "area": 300.0, "iscrowd": 0,
                         "segmentation": [rect(x, y, x + 20, y + 15)]})
            aid += 1
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps({
        "images": images, "annotations": anns, "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CATS)]}))
    return root


def test_polygon_mask_area_union_and_crowd_skipped():
    assert polygons_mask([rect(10, 10, 20, 30)], W, H).sum() in range(200, 252)   # 10x20 rectangle (edge pixels may be included)
    a = Instance("cat", [rect(0, 0, 10, 10)]); b = Instance("cat", [rect(30, 30, 40, 40)])
    union = category_mask([a, b], "cat", W, H)
    assert union[5, 5] and union[35, 35] and not union[20, 20]
    crowd = Instance("cat", [rect(0, 0, 10, 10)], iscrowd=1)
    assert category_mask([crowd], "cat", W, H).sum() == 0 and category_mask([a], "dog", W, H).sum() == 0


def test_dilate_and_fills():
    img = Image.fromarray((np.random.default_rng(0).random((H, W, 3)) * 255).astype("uint8"))
    m = polygons_mask([rect(30, 20, 40, 30)], W, H)
    assert dilate(m, 2).sum() > m.sum() and (dilate(m, 2) & m).sum() == m.sum() and dilate(m, 0) is m
    orig = np.asarray(img)
    for fill in ("gray", "blur", "noise"):
        out = np.asarray(apply_mask(img, m, fill, seed=1))
        assert (out[~m] == orig[~m]).all(), fill                    # pixels outside the mask are untouched
        assert (out[m] != orig[m]).any(), fill
    assert (np.asarray(apply_mask(img, m, "gray"))[m] == (124, 116, 104)).all()
    assert np.asarray(apply_mask(img, m, "noise", 3)).tobytes() == np.asarray(apply_mask(img, m, "noise", 3)).tobytes()
    with pytest.raises(ValueError):
        apply_mask(img, m, "paint")


def test_choose_control_instance_preferred_then_rect_and_never_overlaps():
    insts = [Instance("a", [rect(2, 2, 22, 17)]), Instance("b", [rect(40, 30, 60, 45)]), Instance("c", [rect(40, 2, 44, 6)])]
    tm = category_mask(insts, "a", W, H)
    mask, kind, ratio = choose_control(insts, "a", tm, W, H, random.Random(0), radius=0)
    assert kind == "instance:b" and 0.7 <= ratio <= 1 / 0.7 and (mask & tm).sum() == 0     # same-size other object chosen over the tiny one
    lone = [Instance("a", [rect(2, 2, 22, 17)])]
    mask2, kind2, ratio2 = choose_control(lone, "a", category_mask(lone, "a", W, H), W, H, random.Random(0), radius=0)
    assert kind2 == "rect" and abs(ratio2 - 1) < 0.15 and (mask2 & tm).sum() / mask2.sum() <= 0.1
    assert choose_control([], "a", np.zeros((H, W), bool), W, H, random.Random(0)) is None


def _rows(target_flips, control_flips, n=20):
    rows = []
    for i in range(n):
        for fill in ("gray",):
            rows.append({"image_id": i, "scene_id": i, "category": "c", "template_idx": 0, "fill": fill, "question": "q",
                         "area_frac": 0.1, "control_type": "rect", "control_area_ratio": 1.0, "lo_clean": 5.0,
                         "lo_target": -5.0 if target_flips else 5.0, "lo_control": -5.0 if control_flips else 5.0, "blind_lo": float(i % 3)})
    return rows


@pytest.mark.parametrize("tf,cf,css,pt,pc", [(True, False, 1.0, 0.0, 1.0), (False, False, 0.0, 1.0, 1.0), (True, True, 0.0, 0.0, 0.0)])
def test_aggregate_known_cases(tf, cf, css, pt, pc):
    r = aggregate_masking(_rows(tf, cf), {0: 0.0}, n_boot=20)["fills"]["gray"]
    assert r["CSS_local"]["est"] == css and r["persistence_target"]["est"] == pt and r["persistence_control"]["est"] == pc
    assert r["n_with_control"] == 20 and r["control_types"]["rect"] == 20


def test_only_clean_yes_items_are_analyzed_and_prior_auc():
    rows = _rows(True, False)
    for r in rows[:5]:
        r["lo_clean"] = -3.0                                    # clean answer 'no': excluded
    assert aggregate_masking(rows, {0: 0.0}, n_boot=10)["fills"]["gray"]["n_rows_clean_yes"] == 15
    rows = _rows(False, False)                                  # persistence is predicted perfectly by the prior
    for i, r in enumerate(rows):
        r["lo_target"] = 5.0 if r["blind_lo"] >= 1 else -5.0
    assert aggregate_masking(rows, {0: 0.0}, n_boot=10)["fills"]["gray"]["prior_predicts_persistence_AUROC"]["est"] == 1.0


def test_loader_and_end_to_end_with_dummy(coco_seg, tmp_path):
    info = load_instances_with_masks(coco_seg, "val2017")
    assert len(info) == 60 and all(v["instances"] and v["instances"][0].polygons for v in info.values())
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"thresholds": {"0": 0.0}}))
    cfg = {"name": "mask", "task": "coco_masking", "cache": str(tmp_path / "c.sqlite"),
           "dataset": {"root": str(coco_seg), "split": "val2017", "our_split": "dev", "split_seed": 0, "n_images": 6, "seed": 0},
           "probe": {"templates": ["Is there {a_obj} in the image?"], "thresholds_file": str(th)}, "masking": {"fills": ["gray", "blur"]}}
    out = TASKS["coco_masking"](cfg, build_model({"type": "dummy_brightness"}), tmp_path / "res", allow_testing_only=True, progress=False, test_log=None)
    for f in ("per_example.jsonl", "results.json", "manifest.json", "plots/masking.png"):
        assert (out / f).exists(), f
    r = json.loads((out / "results.json").read_text())
    assert set(r["fills"]) == {"gray", "blur"} and r["n_items_selected"] > 0
    assert any((out / "examples").iterdir())
    rows = [json.loads(l) for l in (out / "per_example.jsonl").read_text().splitlines()]
    assert all(x["lo_control"] is not None and x["control_type"] for x in rows)   # fixture always allows a control
    cfg["probe"].pop("thresholds_file")
    with pytest.raises(SystemExit, match="thresholds_file"):
        TASKS["coco_masking"](cfg, build_model({"type": "dummy_brightness"}), tmp_path / "r2", allow_testing_only=True, progress=False, test_log=None)
    with pytest.raises(SystemExit):
        TASKS["coco_masking"](dict(cfg, probe={"thresholds_file": str(th)}), build_model({"type": "dummy_brightness"}), tmp_path / "r3", progress=False, test_log=None)


def test_bbox_shape_is_a_rectangle_superset_without_silhouette():
    tri = Instance("a", [[10.0, 40.0, 30.0, 10.0, 50.0, 40.0]])              # a triangle: outline differs from its bounding box
    poly = category_mask([tri], "a", W, H)
    box = category_mask([tri], "a", W, H, shape="bbox")
    assert (poly & box).sum() == poly.sum() and box.sum() > poly.sum() * 1.5
    ys, xs = np.nonzero(box)
    assert box.sum() == (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)  # exactly a rectangle
    with pytest.raises(ValueError):
        category_mask([tri], "a", W, H, shape="blob")


def test_threshold_sensitivity_and_breakdowns():
    rows = []
    for i in range(30):
        for ctype in ("instance:b", "rect"):
            rows.append({"image_id": i * 2 + (ctype == "rect"), "scene_id": i * 2 + (ctype == "rect"), "category": "cup" if i % 2 else "dog",
                         "template_idx": 0, "fill": "gray", "question": "q", "area_frac": 0.01 + 0.01 * i, "control_type": ctype,
                         "control_area_ratio": 1.0, "lo_clean": 20.0, "lo_target": 2.0, "lo_control": 20.0, "blind_lo": 0.0})
    r = aggregate_masking(rows, {0: -2.0}, n_boot=10)["fills"]["gray"]
    ts = r["persistence_target_threshold_sensitivity"]
    # log-odds after masking stay at +2: 'yes' at the frozen threshold (-2) and at 0, but not when requiring > +5
    assert ts["frozen"]["est"] == 1.0 and ts["at_zero"]["est"] == 1.0 and ts["logodds_above_5"]["est"] == 0.0
    assert set(r["by_control_type"]) == {"instance", "rect"} and r["by_control_type"]["rect"]["persistence_control"] == 1.0
    assert set(r["by_object_area_tertile"]) == {"small", "medium", "large"}
    assert set(r["by_category_n_at_least_8"]) == {"cup", "dog"} and r["lo_target_quantiles_25_50_75"] == [2.0, 2.0, 2.0]


def test_select_items_filters_by_the_area_that_will_actually_be_hidden():
    from src.datasets.coco import CocoImage
    from src.evaluation.masking import select_items
    big_tri = Instance("person", [[10.0, 52.0, 40.0, 8.0, 70.0, 52.0]])             # triangle: polygon ~ 1/2 of its bounding box (about 0.28 vs 0.55 of the image)
    info = {1: {"path": None, "width": W, "height": H, "instances": [big_tri, Instance("dog", [rect(5, 5, 20, 20)]), Instance("cup", [rect(30, 5, 40, 15)]),
                                                                  Instance("car", [rect(50, 5, 60, 15)])]}}
    pool = [CocoImage(1, None, W, H, {"person": 1.0, "dog": 0.1, "cup": 0.1, "car": 0.1})]
    cats = ["person", "dog", "cup", "car", "bus", "bed", "tv", "chair"]
    poly_frac = category_mask(info[1]["instances"], "person", W, H).mean()
    box_frac = category_mask(info[1]["instances"], "person", W, H, "bbox").mean()
    assert 0.25 < poly_frac < 0.4 < box_frac                                       # inside the limit as a polygon, outside as a box
    items_poly, _ = select_items(pool, cats, info, 1, 0, shape="polygon")
    items_box, skipped = select_items(pool, cats, info, 1, 0, shape="bbox")
    assert "person" in {i.category for i in items_poly} and "person" not in {i.category for i in items_box} and skipped >= 1


def test_audit_masking_sheet_and_summarize(coco_seg, tmp_path):
    import csv
    import subprocess
    import sys
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"thresholds": {"0": -1e6}}))                          # everything persists
    cfg = {"name": "mask", "task": "coco_masking", "cache": str(tmp_path / "c.sqlite"),
           "dataset": {"root": str(coco_seg), "split": "val2017", "our_split": "dev", "split_seed": 0, "n_images": 6, "seed": 0},
           "probe": {"templates": ["Is there {a_obj} in the image?"], "thresholds_file": str(th)}, "masking": {"fills": ["gray"], "shape": "bbox"}}
    out = TASKS["coco_masking"](cfg, build_model({"type": "dummy_brightness"}), tmp_path / "res", allow_testing_only=True, progress=False, test_log=None)
    aud = tmp_path / "aud"
    r = subprocess.run([sys.executable, "scripts/audit_masking.py", "sheet", "--run-dir", str(out), "--coco-root", str(coco_seg), "--out", str(aud)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(aud / "audit_template.csv", newline="") as f:
        t = list(csv.DictReader(f))
    assert len(t) > 0 and t[0]["shape"] == "bbox" and t[0]["verdict"] == "" and (aud / "sheet_01.png").exists()
    for i, row in enumerate(t):                       # the natural yes/no answers to the printed question, plus '?'
        row["verdict"] = ["yes", "no", "no", "?"][i % 4]
    with open(aud / "filled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t[0]))
        w.writeheader(); w.writerows(t)
    s = subprocess.run([sys.executable, "scripts/audit_masking.py", "summarize", "--csv", str(aud / "filled.csv")], capture_output=True, text=True)
    res = json.loads(s.stdout)
    n_no = sum(1 for i in range(len(t)) if i % 4 in (1, 2))
    assert res["n_judged"] == len(t) and res["visible"] + res["not_visible"] + res["unclear"] == len(t) and res["not_visible"] == n_no
    assert res["shapes_in_file"] == ["bbox"] and res["fills_in_file"] == ["gray"] and abs(res["share_not_visible_total"] - n_no / len(t)) < 1e-9
    # second pass: only the cases judged 'no' are regenerated, to split context vs absent
    aud2 = tmp_path / "aud2"
    r2 = subprocess.run([sys.executable, "scripts/audit_masking.py", "sheet", "--run-dir", str(out), "--coco-root", str(coco_seg), "--out", str(aud2),
                         "--subset-csv", str(aud / "filled.csv")], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    with open(aud2 / "audit_template.csv", newline="") as f:
        t2 = list(csv.DictReader(f))
    assert {(x["image_id"], x["category"]) for x in t2} == {(x["image_id"], x["category"]) for x in t if x["verdict"] == "no"}
    t[0]["verdict"] = "banana"
    with open(aud / "bad.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t[0]))
        w.writeheader(); w.writerows(t)
    assert subprocess.run([sys.executable, "scripts/audit_masking.py", "summarize", "--csv", str(aud / "bad.csv")], capture_output=True, text=True).returncode != 0
