#!/usr/bin/env python
"""Recompute a finished coco_masking run with the CURRENT metric code (no model needed): adds threshold sensitivity and breakdowns.
   python scripts/reaggregate_masking.py --run-dir results/<run> [--out results_v2.json]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.masking import aggregate_masking  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="results_v2.json")
    a = ap.parse_args()
    d = Path(a.run_dir)
    rows = [json.loads(l) for l in (d / "per_example.jsonl").read_text().splitlines() if l.strip()]
    th = {int(k): float(v) for k, v in json.loads((d / "results.json").read_text())["thresholds"].items()}
    res = aggregate_masking(rows, th)
    (d / a.out).write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({f: {k: v for k, v in x.items() if k in ("persistence_target_threshold_sensitivity", "by_control_type", "by_object_area_tertile", "by_category_n_at_least_8", "lo_target_quantiles_25_50_75")} for f, x in res["fills"].items()}, indent=2, default=float))
    print("wrote", d / a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
