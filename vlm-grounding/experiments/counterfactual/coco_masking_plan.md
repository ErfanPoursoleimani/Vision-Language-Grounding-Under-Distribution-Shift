# Real-photo masking experiment (instance-level dependence) — written BEFORE any model was run on it

**Question.** Does a model's "yes, there is a {object}" depend on the pixels of THAT object, or does it survive when they are hidden (right answer, but not grounded in that evidence)? Probe-level analysis (H1 log) cannot answer this: within a category it reduces to confidence.

**Design.** COCO val2017 existence items whose object is annotated (3 positives per image from the POPE-style builder, same dev/test split rules). For each item, among the cases where the model answers "yes" on the clean image: re-ask on (a) the image with all annotated instances of that category masked (polygon masks, dilated by ≈ 0.8% of the image side) and (b) the image with an **area-matched control region** masked: another category's instances with area within 0.7–1.43× of the target and ≤ 10% overlap with it (preferred), else a same-area rectangle at a random free position. Fills: `gray` (constant), `blur` (heavily blurred content, keeps colour cues). Targets covering < 0.5% or > 40% of the image are skipped. Thresholds are the per-template thresholds of the same model's pope_style dev run. Gold answers are **not** used (COCO misses instances); the target-vs-control contrast carries the inference. Edited triptychs (clean | target masked | control masked) are saved for a human audit of edit validity.

**Metrics** (95% CIs resample images): persistence_target = P(still yes | target masked); persistence_control; **CSS_local = flip_target − flip_control** on items with a control; mean log-odds drop and shift-AUROC (target vs control); AUROC of the text-only language prior (and of the clean confidence) for predicting which "yes" answers persist after masking the target ("right for the wrong reasons").

**Predictions fixed now (Qwen3-VL-4B, dev) so they can fail.**
1. CSS_local ≥ 0.5 for the gray fill, with persistence_control ≥ 0.9 (the control mask alone should rarely change the answer).
2. persistence_target(blur) ≥ persistence_target(gray): blur leaves colour/texture cues of the object.
3. The text-only prior predicts persistence: AUROC > 0.6 with a lower bound above 0.5. Falsified if the interval includes 0.5.
Decision rules: persistence_target > 0.5 for gray ⇒ "the model's yes answers mostly do not depend on the annotated object's pixels (or annotations are incomplete / masking does not remove the object)"; check the example triptychs and the persisting items before interpreting.

**Known limits.** Masking is not removal: it leaves an artifact (identical for the control, hence the control) and, for blur, retains cues. COCO polygons are approximate and annotations incomplete (an unannotated second instance may remain visible). Only items answered "yes" are analyzed, so recall failures are not examined. Hallucinated mentions have no instance to mask: for them an intervention on context objects would be needed (not implemented). Single model, dev split, small samples (≈ 300 items): CIs will be wide.

## Addendum 2026-10-28 (post-hoc, after the first dev run)
Added: persistence at several decision thresholds, breakdowns (control type, object area, category), a `bbox` mask shape and `scripts/reaggregate_masking.py`. Reason: the first run triggered the pre-stated flag (persistence > 0.5) and the triptychs showed that the mask outline can reveal the object. See `2026-10-28_coco_masking_qwen3vl_dev.md`.

## Addendum 2026-10-29
The bbox variant met its pre-stated reading rule (outline leakage explains a substantial part of the persistence). The area filter now uses the area of the region actually hidden (bug found in bbox mode). New tool for the remaining persistence: `scripts/audit_masking.py` (verdicts visible / context / absent / unclear). See `2026-10-29_coco_masking_polygon_vs_bbox_qwen3vl_dev.md`.
