"""Guide Part D, steps 3, 4 and 6: analyse the pretest, the A/A test and the A/B test.

For the A/A (treatment at a very large m), the lift should be about 0 with a CI covering 0 and no SRM; a
significant A/A lift means logging or assignment is broken. For the A/B, run once on triggered impressions only
(primary: the ads where the two rules disagree, known in both arms from the logged selections) and once on all
impressions (secondary). Without the logging, all impressions is the only and primary analysis.

Input: one row per (arm, unit) with summed impressions and clicks over the test window (and optionally a value
column such as revenue). Arms are named 'control' and 'treatment' (configurable).

Reports: sample-ratio-mismatch check, CTR lift with delta-method 95% CI and p-value, a unit-bootstrap CI as a
check, and the same for value per impression if --value-col is given.

Example
  python scripts/05_ab_analyze.py --results ab_units.csv --value-col revenue --out ab_result.json
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import abtest as ab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--arm-col", default="arm")
    ap.add_argument("--control", default="control")
    ap.add_argument("--treatment", default="treatment")
    ap.add_argument("--value-col", default=None)
    ap.add_argument("--out", default="ab_result.json")
    a = ap.parse_args()
    df = pd.read_csv(a.results)
    res = {"srm": ab.srm_check(df, a.arm_col)}
    res["ctr"] = ab.analyze(df, a.arm_col, a.control, a.treatment, "clicks", "impressions", metric_name="CTR")
    res["ctr"]["bootstrap_ci95_pct"] = ab.bootstrap_lift(df, a.arm_col, a.control, a.treatment)
    if a.value_col:
        res["value_per_impression"] = ab.analyze(df, a.arm_col, a.control, a.treatment, a.value_col, "impressions",
                                                 metric_name=f"{a.value_col} per impression")
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    if res["srm"]["srm_suspected"]:
        print("WARNING: sample ratio mismatch; do not trust the lift until the assignment is explained")


if __name__ == "__main__":
    main()
