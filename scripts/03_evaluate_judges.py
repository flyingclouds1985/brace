"""Guide Part B, step 2 (and Part C): evaluate creative ranking models ("judges" in the code) offline, noise-aware, and compare them paired on the same test pairs.

Each judge is a CSV with one score per creative: columns creative, score (higher = more clicks expected).
The first judge listed is the reference (e.g. the production hard-label judge); every other judge is compared
with it: difference in label accuracy, high-confidence accuracy and outcome agreement, with 95% CIs from an
ad-level bootstrap.

Adaptive delivery: if pairs.csv.gz came from 01 with --source-col, evaluation uses the randomized slice by
default (--eval-on slice): slice label counts, slice soft/hard labels, slice outcome counts, and pick lift on
slice outcome traffic (pass the same --source-col here). The paper's two primary metrics are hc_acc and
outcome_agree; each paired comparison ends with a "verdict": "gain" only if the
model is better on both by at least 2 standard errors (the paper's rule), "loss" if worse on either by 2 SE,
else "tie".

Example
  python scripts/03_evaluate_judges.py --pairs out/pairs.csv.gz --logs creative_daily.csv \
      --judge control=scores_hard.csv --judge treatment=scores_soft.csv --out out/eval.json
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import evaluate as be, fit as bf, pairs as bp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--judge", action="append", required=True, help="name=path.csv; first one is the reference")
    ap.add_argument("--logs", default=None, help="daily logs, for pick lift on the outcome period (optional)")
    ap.add_argument("--ad-col", default="ad_id")
    ap.add_argument("--creative-col", default="creative_id")
    ap.add_argument("--day-col", default="date")
    ap.add_argument("--impr-col", default="impressions")
    ap.add_argument("--click-col", default="clicks")
    ap.add_argument("--label-frac", type=float, default=2 / 3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-estimator", action="store_true")
    ap.add_argument("--eval-on", choices=["auto", "slice", "all"], default="auto",
                    help="auto = slice if the pairs carry slice labels, else all traffic")
    ap.add_argument("--source-col", default=None, help="as in 01; needed for slice pick lift")
    ap.add_argument("--slice-value", default="slice")
    ap.add_argument("--min-pairs", type=int, default=200, help="fewest HC / outcome pairs for a verdict")
    ap.add_argument("--out", default="eval.json")
    a = ap.parse_args()
    P, on_slice = be.load_test_pairs(a.pairs, a.split, a.eval_on)
    C = bf.ceiling(P)
    outcome = None
    if a.logs:
        df = bp.time_split(bp.load_logs(a.logs, a.ad_col, a.creative_col, a.day_col, a.impr_col, a.click_col,
                                        source_col=a.source_col, slice_value=a.slice_value), a.label_frac)
        outcome = df[df.period == "outcome"]
        if on_slice and "source" in outcome:
            outcome = outcome[outcome.source == "slice"]
    judges = []
    for j in a.judge:
        name, path = j.split("=", 1)
        judges.append((name, pd.read_csv(path, dtype={"creative": str})[["creative", "score"]]))
    res = {"evaluated_on": "randomized slice" if on_slice else "all traffic", "test_pairs": int(len(P)), "ceiling": C, "metrics": {}, "paired_vs_" + judges[0][0]: {}}
    for name, sc in judges:
        res["metrics"][name] = be.judge_metrics(P, sc, C, outcome, estimator=not a.no_estimator)
        print(name, json.dumps(res["metrics"][name]))
    for name, sc in judges[1:]:
        res["paired_vs_" + judges[0][0]][name] = be.compare(P, judges[0][1], sc, min_pairs=a.min_pairs)
        print(name, "minus", judges[0][0], json.dumps(res["paired_vs_" + judges[0][0]][name]))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
