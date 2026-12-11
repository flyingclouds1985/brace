"""Guide Part D, step 4: how big must the A/B test be?

Input: one row per randomization unit (same unit and roughly the same duration as the planned test), with
summed impressions and clicks. Best: the A/A test's unit table (both arms pooled; an `arm` column is ignored),
since it has the real unit definition, traffic and variance. Otherwise a historical table of the surface.
The A/B's primary metric is CTR on exposed impressions (ads where the two rules pick different creatives), so
size it on a unit table of exposed impressions, with the replay's lift on those ads (picker.md) as the target.
Run it again on all impressions for the secondary metric.

Examples
  python scripts/04_ab_power.py --units hist_units.csv                         # MDE at several traffic shares
  python scripts/04_ab_power.py --units units_exposed.csv --target-lift 2       # units needed for a 2% lift on exposed impressions
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import abtest as ab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--num-col", default="clicks")
    ap.add_argument("--den-col", default="impressions")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.8)
    ap.add_argument("--target-lift", type=float, default=None, help="relative lift in percent")
    a = ap.parse_args()
    h = pd.read_csv(a.units)
    out = {"units_in_history": int(len(h)), "mde_by_traffic_share": []}
    for share in (0.01, 0.02, 0.05, 0.10, 0.25, 0.5, 1.0):
        r = ab.power_mde(h, a.num_col, a.den_col, treat_share=0.5, units_total=int(len(h) * share),
                         alpha=a.alpha, power=a.power)
        out["mde_by_traffic_share"].append({"share_of_units_in_test": share, "units_total": r["units_total"],
                                            "mde_relative_lift_pct": round(r["mde_relative_lift_pct"], 3)})
    if a.target_lift:
        out["units_needed_for_target"] = ab.units_for_mde(h, a.target_lift, a.num_col, a.den_col,
                                                          alpha=a.alpha, power=a.power)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
