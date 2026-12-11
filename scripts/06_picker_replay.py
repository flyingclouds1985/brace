"""Guide Part D, step 2: offline replay of the BRACE selector ("picker" in the code) on slice logs (the go/no-go before the online test).

What it answers: if the daily re-pick used the BRACE picker instead of the judge's top score, how much higher
would the chosen image's CTR be on later days? Truth comes from the randomized slice of the outcome period, so it
does not depend on which image production happened to serve. beta and m are chosen on one half of the ads and
applied to the other half (cross-fitting), so the lift is not tuned on the ads it is measured on.

Outputs in --out: picker.json and picker.md with
  lift_pct          judge alone (today's rule), observed CTR (raw, and smoothed = picker with beta 0), BRACE picker
  diff_points       picker minus each, with 95% ad-bootstrap CIs. Go online only if picker - judge alone has a CI
                    above 0.
  chosen            beta and m per fold. beta > 0 in both folds = the judge still carries signal (monitor this).
  stability         with --judge2 (the same judge after a retrain): share of ads whose pick flips, judge alone vs
                    picker with its settings held fixed (paper, Section 7 and Table 5). A measurement, not a test.

Example
  python scripts/06_picker_replay.py --logs creative_daily.parquet --source-col traffic_source --slice-value slice \
      --judge scores_prod_judge.csv --judge2 scores_prod_judge_next.csv --out out/picker/
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import pairs as bp, picker as pk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--judge", required=True, help="CSV creative,score: the production judge")
    ap.add_argument("--judge2", default=None, help="CSV creative,score: the same judge after a retrain (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ad-col", default="ad_id")
    ap.add_argument("--creative-col", default="creative_id")
    ap.add_argument("--day-col", default="date")
    ap.add_argument("--impr-col", default="impressions")
    ap.add_argument("--click-col", default="clicks")
    ap.add_argument("--source-col", default=None, help="column marking the randomized slice; strongly recommended")
    ap.add_argument("--slice-value", default="slice")
    ap.add_argument("--count-source", choices=["all", "slice"], default="all",
                    help="clicks the picker may use: all traffic (as in production) or the slice only")
    ap.add_argument("--label-frac", type=float, default=2 / 3)
    ap.add_argument("--split", choices=["test", "all"], default="test",
                    help="ads to replay on: the test split of 01 (same --seed/--test-frac/--val-frac) or all")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    df = bp.load_logs(a.logs, a.ad_col, a.creative_col, a.day_col, a.impr_col, a.click_col,
                      source_col=a.source_col, slice_value=a.slice_value)
    df = bp.time_split(bp.assign_split(df, a.test_frac, a.val_frac, a.seed), a.label_frac)
    if a.split == "test":
        df = df[df.split == "test"]
    lab, out = df[df.period == "label"], df[df.period == "outcome"]
    if "source" in df:
        out = out[out.source == "slice"]
        if a.count_source == "slice":
            lab = lab[lab.source == "slice"]
    else:
        print("warning: no --source-col; the truth uses all outcome traffic, which adaptive delivery biases")
    judge = pd.read_csv(a.judge, dtype={"creative": str})[["creative", "score"]]
    T = pk.creative_table(lab, out, judge)
    res = pk.replay(T, n_boot=a.n_boot)
    res.pop("_scores")
    if a.judge2:
        j2 = pd.read_csv(a.judge2, dtype={"creative": str})[["creative", "score"]]
        res["stability"] = pk.stability(T, j2, res["chosen"]["brace_picker"])
    res["settings"] = {"count_source": a.count_source, "split": a.split, "truth": "outcome period, randomized slice"
                       if "source" in df else "outcome period, all traffic"}
    res["runtime_sec"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(a.out, "picker.json"), "w"), indent=1)
    L, D = res["lift_pct"], res["diff_points"]
    md = ["# BRACE picker replay", "",
          f"{res['ads']:,} ads, {res['creatives']:,} creatives. Truth: {res['settings']['truth']}.", "",
          "| Picker | Pick lift (%) |", "|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v:.2f} |" for k, v in L.items()]
    md += ["", "| Difference | Points | 95% CI |", "|---|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v['diff']:+.3f} | {v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f} |" for k, v in D.items()]
    md += ["", f"Chosen settings per fold: {res['chosen']['brace_picker']}. "
           f"Judge carries signal (beta > 0 in both folds): {res['judge_carries_signal']}."]
    go = D["brace_minus_judge_alone"]["ci95"][0] > 0
    md += ["", f"**Go/no-go for the online test: {'GO' if go else 'NO-GO'}** "
           "(GO needs the picker-minus-judge-alone CI above 0)."]
    md += ["", "| Traffic tercile (mean label impressions per creative) | Ads | Judge alone (%) | Picker (%) | "
           "Picker - judge (points, 95% CI) |", "|---|---|---|---|---|"]
    for k, v in res["by_traffic"].items():
        d = v["brace_minus_judge_alone"]
        md.append(f"| {k} ({v['mean_impr_per_creative']:.0f}) | {v['ads']:,} | {v['lift_pct_judge_alone']:.2f} | "
                  f"{v['lift_pct_brace_picker']:.2f} | {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) |")
    tr = res["triggered"]
    md += ["", f"Triggered ads (picker and judge alone pick different creatives): {tr['ads_share_pct']:.1f}% of ads; "
           f"on them the picker's pick has {tr['relative_lift_pct']:+.2f}% relative CTR over the judge's pick. "
           "Expected change on all impressions: about this lift times the triggered share of impressions. Use "
           "these two numbers to size the A/B (script 04)."]
    if "stability" in res:
        s = res["stability"]
        md += ["", f"Pick stability across a judge retrain ({s['ads']:,} ads): picks change in "
               f"{s['pick_changes_pct_judge_alone']:.1f}% of ads under the judge alone and "
               f"{s['pick_changes_pct_brace_picker']:.1f}% under the picker."]
    ps = res["production_setting"]
    md += ["", f"Setting to deploy (best on all replay ads): beta = {ps['beta']}, m = {ps['m']}. "
           f"{len(ps['settings_within_0.02_points'])} grid settings are within 0.02 points of it; "
           "if the two folds' choices differ, this flatness is why."]
    md += ["", "picker.json and picker.md hold aggregates only and can be shared outside the team."]
    open(os.path.join(a.out, "picker.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
