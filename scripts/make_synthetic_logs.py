"""Synthetic data in the same formats as the real inputs, to test the pipeline before touching production data.

Writes to --out:
  creative_daily.csv   ad_id, creative_id, date, impressions, clicks   (input to 01 and 03)
  scores_control.csv   creative, score   a weak judge (noisy view of true CTR)
  scores_treatment.csv creative, score   a slightly better judge
  hist_units.csv       unit, impressions, clicks                      (input to 04)
  truth.csv            creative, logit   true CTR logit (tests only; never exists for real data)
  ab_units.csv         arm, unit, impressions, clicks, revenue        (input to 05; treatment has +1% CTR)
  scores_retrained.csv creative, score   the control judge after a retrain (for the picker's stability check)

With --adaptive: creative_daily.csv gains a 'source' column. A --slice-share of each ad's daily traffic is
randomized evenly over its creatives (source='slice'); the rest goes mostly to the image the control judge
scores highest (source='adaptive'), as in production. Input to 01 / 03 / 06 with --source-col source.

Example
  python scripts/make_synthetic_logs.py --out synth/ --ads 4000
"""
import argparse, os
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ads", type=int, default=4000)
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--units", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adaptive", action="store_true", help="add a randomized slice and judge-driven delivery")
    ap.add_argument("--slice-share", type=float, default=0.1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    rows, truth = [], []
    dates = pd.date_range("2026-10-01", periods=a.days).strftime("%Y-%m-%d")
    for ad in range(a.ads):
        k = rng.integers(2, 6)
        base = rng.normal(-4.2, 0.5)                         # ad-level CTR around 1.5%
        eff = rng.normal(0, 0.15, k)                         # creative effects, small: most pairs are close
        eff[rng.random(k) < 0.15] += rng.normal(0, 0.6)      # a few creatives are clearly different
        vol = rng.lognormal(4.0, 1.4)                        # daily impressions of the ad, heavy-tailed
        share = rng.dirichlet(np.full(k, 2.0))               # uneven delivery across creatives
        active = rng.integers(7, a.days + 1)
        start = rng.integers(0, a.days - active + 1)
        judge = base + eff + rng.normal(0, 0.20, k)              # what the production judge sees
        if a.adaptive:                                         # most traffic to the judge's favourite image
            ad_share = np.exp(3 * (judge - judge.max())); ad_share /= ad_share.sum()
        for j in range(k):
            cid = f"c{ad}_{j}"
            truth.append((cid, base + eff[j], judge[j]))
            p = 1 / (1 + np.exp(-(base + eff[j])))
            for d in range(start, start + active):
                day_vol = vol * rng.lognormal(0, 0.3)
                if not a.adaptive:
                    n = rng.poisson(day_vol * share[j])
                    if n:
                        rows.append((f"ad{ad}", cid, dates[d], n, rng.binomial(n, p), "all"))
                    continue
                for src, sh in (("slice", a.slice_share / k), ("adaptive", (1 - a.slice_share) * ad_share[j])):
                    n = rng.poisson(day_vol * sh)
                    if n:
                        rows.append((f"ad{ad}", cid, dates[d], n, rng.binomial(n, p), src))
    df = pd.DataFrame(rows, columns=["ad_id", "creative_id", "date", "impressions", "clicks", "source"])
    if not a.adaptive:
        df = df.drop(columns="source")
    df.to_csv(os.path.join(a.out, "creative_daily.csv"), index=False)

    t = pd.DataFrame(truth, columns=["creative", "logit", "judge"])
    t[["creative", "logit"]].to_csv(os.path.join(a.out, "truth.csv"), index=False)   # for tests only
    pd.DataFrame({"creative": t.creative, "score": t.judge}).to_csv(os.path.join(a.out, "scores_control.csv"), index=False)
    pd.DataFrame({"creative": t.creative, "score": t.logit + rng.normal(0, 0.15, len(t))}) \
        .to_csv(os.path.join(a.out, "scores_treatment.csv"), index=False)
    pd.DataFrame({"creative": t.creative, "score": t.judge + rng.normal(0, 0.10, len(t))}) \
        .to_csv(os.path.join(a.out, "scores_retrained.csv"), index=False)

    def units(n, lift=0.0, arm=None):
        imp = rng.poisson(rng.lognormal(4.5, 1.0, n)) + 1
        ctr = np.clip(rng.lognormal(np.log(0.015), 0.5, n) * (1 + lift), 0, 1)
        clk = rng.binomial(imp, ctr)
        d = {"unit": np.arange(n), "impressions": imp, "clicks": clk}
        if arm:
            d = {"arm": arm, **d, "revenue": clk * rng.gamma(2.0, 0.4, n)}
        return pd.DataFrame(d)
    units(a.units).to_csv(os.path.join(a.out, "hist_units.csv"), index=False)
    pd.concat([units(a.units // 2, 0.0, "control"), units(a.units // 2, 0.01, "treatment")]) \
        .to_csv(os.path.join(a.out, "ab_units.csv"), index=False)
    print(f"{len(df):,} daily rows, {a.ads:,} ads, {len(t):,} creatives -> {a.out}")


if __name__ == "__main__":
    main()
