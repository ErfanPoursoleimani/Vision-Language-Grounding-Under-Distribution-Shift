# Experiment log — masking on real photos: object outline (polygon) vs bounding rectangle, Qwen3-VL-4B-Instruct, COCO dev

**Status: exploratory, dev only.** Same 205 items / 195 answered "yes" on the clean image, 1 paraphrase, same frozen thresholds as the polygon log (`2026-10-28_…`). The polygon column is that run re-aggregated with the new metric code (`results_v2.json`); the bbox column is `coco_masking_qwen3vl_dev_bbox` (163 items have a control: 54 instance, 109 rectangle; the polygon run has 184). 95% CIs resample images.

| | polygon gray | **bbox gray** | polygon blur | **bbox blur** |
|---|---|---|---|---|
| "yes" survives masking the object (frozen threshold) | 0.554 (0.494–0.618) | **0.318 (0.255–0.376)** | 0.585 (0.521–0.649) | **0.354 (0.290–0.418)** |
| … at threshold 0 | 0.497 (0.428–0.567) | 0.246 (0.187–0.306) | 0.477 (0.415–0.537) | 0.318 (0.260–0.375) |
| … log-odds still > +5 (still confident) | 0.241 (0.182–0.311) | 0.103 (0.062–0.151) | 0.256 (0.203–0.321) | 0.113 (0.070–0.159) |
| log-odds after masking, quartiles 25/50/75 | −5.5 / −0.3 / 4.3 | −12.6 / −5.7 / −0.3 | −5.6 / −0.5 / 5.0 | −11.5 / −5.0 / 1.3 |
| "yes" survives masking the matched **control** | 1.000 (184/184) | 1.000 (163/163) | 1.000 | 1.000 |
| CSS_local (flip target − flip control) | 0.462 (0.399–0.531) | **0.693 (0.626–0.765)** | 0.424 (0.366–0.492) | **0.693 (0.626–0.767)** |
| mean log-odds drop, target / control | 13.8 / 0.27 | 18.6 / 0.12 | 13.4 / 0.25 | 17.6 / 0.02 |
| AUROC of text-only prior for "yes persists" | 0.588 (0.513–0.659) | 0.620 (0.544–0.705) | 0.590 (0.512–0.663) | 0.581 (0.512–0.662) |
| AUROC of clean confidence for the same | 0.597 (0.519–0.678) | 0.432 (0.356–0.517) | 0.611 (0.525–0.687) | 0.515 (0.433–0.604) |

## Reading rule fixed before the bbox run, applied
"If bbox persistence is clearly lower than polygon persistence (disjoint intervals), outline leakage explains part of the persistence." **Met for both fills:** gray 0.376 < 0.494 (drop 0.24), blur 0.418 < 0.521 (drop 0.23).

## Findings
1. **The outline of the hidden region leaked the object.** Hiding a rectangle instead of the outline lowers the surviving "yes" answers by about a quarter (0.55 → 0.32 gray, 0.59 → 0.35 blur) and raises the object-specific effect from 0.46 to 0.69. Supporting pattern: with polygons, persistence rises with object size (gray 0.48 / 0.57 / 0.62 for small / medium / large) and is highest for people (0.69–0.74, n = 42), whose silhouettes are most recognizable; with rectangles both patterns disappear or shrink (size 0.28 / 0.37 / 0.31; person 0.31–0.45).
2. **With the silhouette hidden, masking the object's region flips about 70% of the "yes" answers, while masking an equal-area region elsewhere flips none** (163 of 163 controls; also none of the 54 instance controls that hide another real object of similar size). The answers are strongly tied to where the object is.
3. **Not everything flips.** 25–32% of "yes" answers survive (threshold 0 / frozen), about 10% remain confident (log-odds > +5). Whether these are ungrounded cannot be told from the numbers: unannotated or partly visible instances, context, or leftover cues all produce the same signature. `scripts/audit_masking.py` is built for that judgement.
4. **Language prior vs confidence.** In the bbox/gray version the text-only prior predicts which answers persist (AUROC 0.62, lower bound 0.54), while clean confidence does not (0.43, interval includes 0.5). The other three versions give 0.58–0.59 for the prior with lower bounds just above 0.5. Prediction 3 (> 0.6 with lower bound > 0.5) is therefore met in one of four versions; with overlapping intervals and four looks this is suggestive, not established.

## Caveats and corrections
- **Upper bound.** A rectangle also hides more surroundings than the outline, so the 0.24 drop is an **upper bound** of the outline effect. Equal-area bbox controls never flip the answer, which shows that hiding area alone is not what changes it, but it does not exclude an effect of hiding the object's immediate context.
- **Filter bug found while reading the per-example file (fixed).** The 0.5–40% area filter used the polygon area, so in bbox mode 22 of 205 rows hid more than 40% of the image (up to 99.5%), and most of those have no control. `select_items` now filters on the area of the region actually hidden. The bbox config should be re-run for a clean item set (about 20 fewer items; cached probes are reused).
- One model, dev split, one paraphrase, ~195 items, objects covering 0.5–40% of the image; confidence intervals are ±0.06.

## Next
1. Re-run `coco_masking_qwen3vl_dev_bbox.yaml` (area filter fixed).
2. Audit the persisting cases: `python scripts/audit_masking.py sheet --run-dir results/<bbox run> --coco-root data/coco`, judge each masked image (`visible` / `context` / `absent` / `unclear`), then `summarize`. The share judged `absent` is the share of persisting "yes" answers with no visible evidence at all.
3. Second model family and test split before anything is called a result; BLIP-2 comparison optional (`coco_masking_blip2_dev.yaml`, needs its thresholds file).

---
# Update — audit of the persisting cases, first pass (yes/no)

64 persisting cases were judged by looking at the masked image and answering the printed question "is there a {category}?": **24 yes (object still visible), 40 no (not visible)**. (The first version of the tool rejected yes/no; it now accepts them, maps yes → `visible`, no → `not_visible`, and its summary reports the fill and mask shape found in the CSV. The summary printed for this file did not, so the run is assumed to be the bounding-box/gray re-run; to be confirmed with the new summary.)

| verdict | n | share of judged (Wilson 95%) |
|---|---|---|
| object still visible (annotated or not, whole or partial) | 24 | 37.5% (26.7–49.7%) |
| not visible | 40 | 62.5% (50.3–73.3%) |

## Reading
1. About **three eighths** of the "yes" answers that survive masking are explained by the evidence still being in the picture: masking did not remove it (a second or unannotated instance, partial occlusion, polygon/box misses). They are not evidence of ungrounded answers; they are a limit of the intervention.
2. About **five eighths** survive although the object cannot be seen. This group mixes (a) scene or context cues that make the category likely (e.g. a place setting implying a dining table), which is inference from visible evidence, and (b) answers with no visible support at all (language prior): the part closest to "plausible but ungrounded". The yes/no pass cannot split them. Second pass: `sheet --subset-csv audit_masking/audit_template.csv --out audit_masking_pass2`, verdicts `context` / `absent` / `unclear`.
3. Rough scale, **assuming** the earlier bounding-box/gray figures (32% of the clean-"yes" answers persist, 68% flip): ≈ 12% of all clean "yes" answers persist with the object still visible, ≈ 20% persist with the object not visible, and ≈ 68% flip. To be recomputed from the exact run; the share of "absent" within the 20% is unknown until the second pass.
4. Caveats: 64 cases, one judge (no inter-rater check), one model, dev split, objects 0.5–40% of the image.
