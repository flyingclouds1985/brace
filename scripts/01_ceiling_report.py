"""Part A: how noisy are our creative labels? One command, from daily creative logs to the numbers for the paper.

Input: CSV/Parquet, one row per (ad, creative, day) with impressions and clicks (column names configurable).
Outputs in --out:
  report.json / report.md     ceiling, ceiling by clicks, filter table (incl. the production >=100-impression
                              recipe), split-half check (odd vs even days), high-confidence test set size and C_S
  pairs.csv.gz                every within-ad pair with label-period counts, outcome-period counts, odd/even-day
                              counts, split (train/val/test), tie, hard, soft. Input to scripts 02 and 03.

Example
  python scripts/01_ceiling_report.py --logs creative_daily.csv --out out/ \
      --ad-col ad_id --creative-col creative_id --day-col ds --impr-col impressions --click-col clicks

Adaptive delivery (production): add --source-col <column marking the randomized exploration slice> (and
--slice-value if the slice is not marked 'slice'). Then, as in the paper's Section 4:
  - training labels (soft, hard, tie) come from ALL traffic, counted only over days on which both images served,
    with traffic levels by the ad's total impressions and G fitted per impression-ratio bin;
  - evaluation labels (soft_slice, hard_slice, tie_slice, s_out_*) come from the randomized slice alone;
  - the report gives the ceiling, split-half check and high-confidence set on the slice AND on all traffic,
    plus the cross-source check (adaptive-only labels vs slice labels). The paper's numbers are the slice ones.
Override the defaults with --level-by, --ratio-bins / --no-ratio-bins and --matched-days / --no-matched-days.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import pairs as bp, fit as bf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ad-col", default="ad_id")
    ap.add_argument("--creative-col", default="creative_id")
    ap.add_argument("--day-col", default="date")
    ap.add_argument("--impr-col", default="impressions")
    ap.add_argument("--click-col", default="clicks")
    ap.add_argument("--label-frac", type=float, default=2 / 3, help="share of each ad's days in the label period")
    ap.add_argument("--prod-min-impr", type=int, default=100, help="the production label filter, per image")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-pairs-per-ad", type=int, default=0, help="0 = all pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-col", default=None, help="column marking the randomized slice (adaptive mode)")
    ap.add_argument("--slice-value", default="slice", help="value of --source-col on slice rows")
    ap.add_argument("--level-by", choices=["min_pair", "ad_total"], default=None,
                    help="traffic levels for the training-label fit (default: ad_total in adaptive mode)")
    ap.add_argument("--ratio-bins", dest="ratio_bins", action="store_true", default=None)
    ap.add_argument("--no-ratio-bins", dest="ratio_bins", action="store_false")
    ap.add_argument("--matched-days", dest="matched", action="store_true", default=None)
    ap.add_argument("--no-matched-days", dest="matched", action="store_false")
    a = ap.parse_args()
    adaptive = a.source_col is not None
    level_by = a.level_by or ("ad_total" if adaptive else "min_pair")
    ratio_bins = bf.RATIO_BINS if (adaptive if a.ratio_bins is None else a.ratio_bins) else None
    matched = adaptive if a.matched is None else a.matched
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # 1. Daily logs -> standard columns; train/val/test by ad; label period (first 2/3 days) vs outcome period.
    df = bp.load_logs(a.logs, a.ad_col, a.creative_col, a.day_col, a.impr_col, a.click_col,
                      source_col=a.source_col, slice_value=a.slice_value)
    df = bp.assign_split(df, a.test_frac, a.val_frac, a.seed)
    df = bp.time_split(df, a.label_frac)
    lab_rows, out_rows = df[df.period == "label"], df[df.period == "outcome"]
    # 2. Pairs from label-period totals (all traffic). Counts are then (re)computed per window below.
    lab = bp.aggregate(df, "label").merge(df[["ad", "split"]].drop_duplicates(), on="ad")
    P = bp.build_pairs(lab, a.max_pairs_per_ad or None, a.seed)
    P = P.merge(df[["ad", "split"]].drop_duplicates(), on="ad")
    P["ad_impr"] = P["ad"].map(bp.ad_impressions(lab_rows)).to_numpy(float)
    # 3. Count windows on the same pairs. Main counts (n_a...) = label period, all traffic (matched days if set);
    #    out_ = outcome period; h0_/h1_ = even/odd label days (split-half check).
    P = bp.window_counts(P, lab_rows, "", matched)
    P = bp.window_counts(P, out_rows, "out_", matched)
    even = (lab_rows.day_rank % 2) == 0
    P = bp.window_counts(P, lab_rows[even], "h0_", matched)
    P = bp.window_counts(P, lab_rows[~even], "h1_", matched)
    if adaptive:   # slice counts (s_*), and adaptive-only counts (x_*) for the cross-source check
        sl = lab_rows.source == "slice"
        P = bp.window_counts(P, lab_rows[sl], "s_")
        P = bp.window_counts(P, out_rows[out_rows.source == "slice"], "s_out_")
        P = bp.window_counts(P, lab_rows[sl & even], "s_h0_")
        P = bp.window_counts(P, lab_rows[sl & ~even], "s_h1_")
        P = bp.window_counts(P, lab_rows[~sl], "x_", matched)
    keep = (P.n_a > 0) & (P.n_b > 0)                  # matched days can leave a pair with no shared day
    P = P[keep].reset_index(drop=True)
    print(f"loaded {len(df):,} rows, {df.ad.nunique():,} ads, {len(P):,} pairs ({time.time() - t0:.0f}s)", flush=True)

    # 4. Fit the label model; adds tie, hard, soft, level, group to every pair (training labels).
    P, res = bf.fit_brace(P, seed=a.seed, level_by=level_by, ratio_bins=ratio_bins)
    if adaptive:   # evaluation labels from the randomized slice alone, fitted as on randomized data
        P, res_s = bf.fit_on(P, "s_", "_slice", seed=a.seed)
    print(f"BRACE fitted ({time.time() - t0:.0f}s)", flush=True)

    cre_clicks = lab.clicks.to_numpy()
    rep = {
        "data": {"rows": int(len(df)), "ads": int(df.ad.nunique()), "creatives": int(len(lab)),
                 "days": [str(df.day.min().date()), str(df.day.max().date())],
                 "pairs": int(len(P)), "ties_pct": 100 * float(P.tie.mean()),
                 "creatives_with_le2_label_clicks_pct": 100 * float((cre_clicks <= 2).mean()),
                 "median_label_clicks_per_creative": float(np.median(cre_clicks)),
                 "delivery_balanced_pct": 100 * float((np.maximum(P.n_a, P.n_b) / (P.n_a + P.n_b) <= 0.6).mean())},
        "settings": {"adaptive": adaptive, "level_by": level_by, "ratio_bins": ratio_bins, "matched_days": matched},
        "runtime_sec": None}
    if adaptive:
        rep["data"]["slice_impressions_pct"] = 100 * float(df.loc[df.source == "slice", "impressions"].sum()
                                                           / df.impressions.sum())

    def section(Q, r, label_note):
        """Everything the paper needs for one set of labels, as aggregates only (no IDs)."""
        nt = ~Q.tie.to_numpy(bool)
        test = (Q.split == "test").to_numpy()
        hc = bf.hc_mask(Q)
        return {"labels": label_note,
                "pairs": int(len(Q)),
                "ceiling_all_pairs": bf.ceiling(Q),
                "ceiling_test_pairs": bf.ceiling(Q, test),
                "soft_between_0.4_and_0.6_pct": 100 * float(((Q.soft > 0.4) & (Q.soft < 0.6))[nt].mean()),
                "G_sd_by_group": r.report["G_sd_by_group"],
                "G_mean_by_group": r.report.get("G_mean_by_group"),
                "ceiling_by_min_clicks": bf.ceiling_by_min_clicks(Q),
                "filters": bf.filter_table(Q, bf.default_filters(a.prod_min_impr)),
                "split_half": bf.split_half_check(Q, r),
                "hc_test_set": {"pairs": int((hc & test).sum()),
                                "pct_of_test_pairs": 100 * float((hc & test).sum() / max((nt & test).sum(), 1)),
                                "C_S": bf.ceiling(Q, hc & test),
                                "bound_points": 100 * (1 - bf.ceiling(Q, hc & test))}}

    rep["all_traffic"] = section(P, res, "all traffic" + (" (matched days, ad-total levels, ratio bins)" if adaptive else ""))
    if adaptive:
        S = P[P.soft_slice.notna()].reset_index(drop=True)
        S = S.assign(n_a=S.s_n_a, c_a=S.s_c_a, n_b=S.s_n_b, c_b=S.s_c_b, h0_n_a=S.s_h0_n_a, h0_c_a=S.s_h0_c_a,
                     h0_n_b=S.s_h0_n_b, h0_c_b=S.s_h0_c_b, h1_n_a=S.s_h1_n_a, h1_c_a=S.s_h1_c_a,
                     h1_n_b=S.s_h1_n_b, h1_c_b=S.s_h1_c_b, tie=S.tie_slice.astype(bool),
                     hard=S.hard_slice.astype(int), soft=S.soft_slice, level=S.level_slice.astype(int))
        S = S.drop(columns=["group", "flip"])
        rep["slice"] = section(S, res_s, "randomized slice only (the paper's production numbers)")
        rep["cross_source_check"] = bf.cross_source_check(P, res_s)
    rep["runtime_sec"] = round(time.time() - t0)
    # backward-compatible top-level keys (the primary section: slice if available)
    prim = rep["slice"] if adaptive else rep["all_traffic"]
    for k in ("ceiling_all_pairs", "ceiling_test_pairs", "soft_between_0.4_and_0.6_pct", "ceiling_by_min_clicks",
              "filters", "split_half", "hc_test_set"):
        rep[k] = prim[k]
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    P.to_csv(os.path.join(a.out, "pairs.csv.gz"), index=False)

    md = ["# BRACE report", "",
          f"Data: {rep['data']['ads']:,} ads, {rep['data']['creatives']:,} creatives, {rep['data']['pairs']:,} pairs, "
          f"{rep['data']['days'][0]} to {rep['data']['days'][1]}. Ties: {rep['data']['ties_pct']:.1f}% of pairs. "
          f"{rep['data']['creatives_with_le2_label_clicks_pct']:.0f}% of creatives have at most 2 label-period clicks. "
          f"Delivery balanced (neither image > 60% of the pair's impressions) in {rep['data']['delivery_balanced_pct']:.0f}% of pairs.",
          f"Settings: {rep['settings']}."]
    if adaptive:
        md.append(f"Randomized slice: {rep['data']['slice_impressions_pct']:.1f}% of impressions.")

    def md_section(sec):
        out = ["", f"## Labels: {sec['labels']}", "",
               f"**Noise ceiling:** {100 * sec['ceiling_all_pairs']:.1f}% (all non-tied pairs), "
               f"{100 * sec['ceiling_test_pairs']:.1f}% (test pairs). "
               f"{sec['soft_between_0.4_and_0.6_pct']:.0f}% of soft labels lie between 0.4 and 0.6.", "",
               "| Filter | Pairs kept | Ceiling |", "|---|---|---|"]
        for r in sec["filters"]:
            out.append(f"| {r['filter']} | {r['pairs_kept_pct']:.1f}% | {'' if r['ceiling'] is None else f'{100 * r['ceiling']:.1f}%'} |")
        out += ["", "| Min clicks on the weaker image | Pairs | Ceiling |", "|---|---|---|"]
        for r in sec["ceiling_by_min_clicks"]:
            out.append(f"| {r['min_clicks']} | {r['pairs']:,} | {'' if r['ceiling'] is None else f'{100 * r['ceiling']:.1f}%'} |")
        out += ["", "Split-half check (labels from even vs odd days):", "", "| Subset | Pairs | Observed | Predicted |", "|---|---|---|---|"]
        for r in sec["split_half"]:
            out.append(f"| {r['subset']} | {r['pairs']:,} | {100 * r['observed']:.1f}% | {100 * r['predicted']:.1f}% |")
        h = sec["hc_test_set"]
        out += ["", f"**High-confidence test set:** {h['pairs']:,} pairs ({h['pct_of_test_pairs']:.1f}% of test pairs), "
                f"C_S = {100 * h['C_S']:.2f}%, so label and true accuracy there differ by at most {h['bound_points']:.2f} points "
                "in expectation if the label model holds.", "", f"G standard deviation by fit group: {sec['G_sd_by_group']}"]
        if sec.get("G_mean_by_group"):
            out.append(f"G mean by fit group (> 0: the more-served image tends to be truly better): {sec['G_mean_by_group']}")
        return out
    if adaptive:
        md += md_section(rep["slice"])
        md += ["", "## Cross-source check (labels from adaptive-only clicks vs labels from the slice)", "",
               "| Subset | Pairs | Observed | Predicted |", "|---|---|---|---|"]
        for r in rep["cross_source_check"]:
            md.append(f"| {r['subset']} | {r['pairs']:,} | {100 * r['observed']:.1f}% | {100 * r['predicted']:.1f}% |")
        md.append("A shortfall of more than ~2 points means adaptive clicks are biased: train on slice labels instead.")
    md += md_section(rep["all_traffic"])
    md += ["", "Share only this file and report.json outside the team: they hold aggregates, no ad or creative IDs."]
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
