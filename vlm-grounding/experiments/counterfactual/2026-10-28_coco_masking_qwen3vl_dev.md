# Experiment log — masking the queried object on real photos (Qwen3-VL-4B-Instruct, COCO dev, polygon masks)

**Status: exploratory, dev only.** 100 dev images × 3 present objects = 300 items; 95 skipped by the area filter (object < 0.5% or > 40% of the image), 205 analyzed, 1 paraphrase, thresholds from the same model's pope_style dev run (frozen per-template values −1.6 / −3.2 / −1.9 on the log-odds scale). 195 of the 205 were answered "yes" on the clean image; 184 of those have a control (67 instance controls, 117 rectangle controls). Four example triptychs were inspected by eye (stop sign gray/blur, laptop gray/blur). 95% CIs resample images.

| | gray fill | blur fill |
|---|---|---|
| answers still "yes" with the **object** masked (matched subset) | 0.554 (0.494–0.618) (0.538) | 0.585 (0.521–0.649) (0.576) |
| answers still "yes" with the **control** masked | **1.000** (184/184) | **1.000** |
| CSS_local = flip(target) − flip(control) | 0.462 (0.399–0.531) | 0.424 (0.366–0.492) |
| mean log-odds drop, target / control | 13.8 / 0.27 | 13.4 / 0.25 |
| shift-AUROC, target vs control | 0.953 (0.931–0.976) | 0.949 (0.923–0.975) |
| AUROC of the text-only prior for predicting which "yes" persist | 0.588 (0.513–0.659) | 0.590 (0.512–0.663) |
| AUROC of the clean confidence for the same | 0.597 (0.519–0.678) | 0.611 (0.525–0.687) |

## Predictions written before the run
1. CSS_local ≥ 0.5 (gray) and control persistence ≥ 0.9: **control part met (1.000); CSS_local 0.462, point estimate below 0.5 (interval 0.40–0.53 includes it): not met.**
2. persistence(blur) ≥ persistence(gray): **direction holds** (0.576 vs 0.538 matched; 0.585 vs 0.554 overall), difference ≈ 0.03, intervals overlap: not distinguishable.
3. Prior AUROC > 0.6 with lower bound > 0.5: **point estimate 0.588 below 0.6: not met; not falsified either** (lower bound 0.513 > 0.5). Clean confidence predicts persistence equally well (0.60–0.61), so there is no sign that the language prior adds anything beyond confidence (not tested jointly).
Pre-stated decision flag: persistence_target > 0.5 for the gray fill (0.554) ⇒ check the triptychs and the persisting items before interpreting. **Triggered.**

## Observations from the numbers and the images
1. **Masking the queried object changes the answer far more than masking something else.** The control never changed an answer (0 of 184), the object mask changed 42–46%, the mean log-odds drop is 13.8 vs 0.27, and shift-AUROC is 0.95. The answers do depend on the object's region; generic disruption by a gray blob does not explain it.
2. **Still, 54–58% of "yes" answers survive at the frozen threshold.** This must not yet be read as "55% of correct answers are ungrounded". Candidate explanations not yet separated:
   - *Silhouette leakage:* the stop-sign example leaves a gray octagon on a pole, and the laptop example leaves a laptop-shaped region (the blur fill even keeps the dark laptop shape). The outline of the hidden region can identify the category.
   - *Threshold artifact:* the frozen threshold sits at log-odds −1.6 to −3.2, so "yes" survives while confidence has collapsed (mean drop 13.8 on a ±25 scale). The persisting items may be those whose log-odds fell from +15 to ≈ 0.
   - *COCO incompleteness / partly visible instances,* small or occluded objects, and context inference (pole, scene).
   - *Control strength:* 64% of controls are rectangles over mostly background; the 67 instance controls are the stricter comparison and have not been analyzed separately yet.
3. Selection: 32% of the items were excluded by the area filter, so results concern medium-sized objects (0.5–40% of the image), in the 195 items the model answered "yes", with one paraphrase, one model, dev only.

## Added after seeing these results (post-hoc, labelled as such)
- Threshold sensitivity (persistence at the frozen threshold, at 0, and requiring log-odds > +5), log-odds quantiles after masking, breakdowns by control type, object-area tertile and category: `scripts/reaggregate_masking.py` recomputes them from the existing run without the model.
- `masking.shape: bbox` (hide each instance's bounding rectangle, no silhouette): `coco_masking_qwen3vl_dev_bbox.yaml`. Reading rule fixed now: if bbox persistence is clearly lower than polygon persistence (disjoint intervals), outline leakage explains part of the persistence; if similar, it does not.

## Next
1. `python scripts/reaggregate_masking.py --run-dir results/<masking run>` (no GPU).
2. Run the bbox config (a few minutes).
3. Inspect ~20 persisting items by eye (is the object still visible, a second instance, or inferred from context?).
