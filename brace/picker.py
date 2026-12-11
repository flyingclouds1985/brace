"""The BRACE picker: the judge as a prior that each image's clicks update (paper Section 3.4; guide Part D). The paper calls it
the BRACE selector and its pick lift "selection lift"; the code keeps the older names.

For creative i of ad p, with n_i impressions, c_i clicks and judge score s_i, the picker serves the image with
the highest

    r_i = (c_i + m * pbar_p * w_i) / (n_i + m),    w_i = exp(beta * (s_i - mean_p s)) / mean_p exp(beta * (s - mean_p s))

the posterior mean of its CTR under a Gamma prior centred on the judge. pbar_p is the ad's CTR, shrunk toward the
global CTR with 1,000 pseudo-impressions (so ads with no clicks still rank by the judge). Two settings:
  beta  how strongly the judge's score moves the prior (0 = the judge is ignored)
  m     how many impressions the prior is worth (m -> infinity = the judge alone, today's rule; m -> 0 = raw CTR)

Scores are standardized first (divided by the spread of within-ad score deviations), so one beta grid fits any
judge. beta and m are chosen by cross-fitting over ads: fit on one half by pick lift, apply to the other half.

Offline replay (what scripts/06_picker_replay.py runs)
  counts   label-period impressions and clicks per creative (all traffic: what the production picker would see)
  truth    outcome-period CTR per creative from the RANDOMIZED SLICE only (unbiased by who was served), shrunk
           toward the ad's CTR with 200 pseudo-impressions, as in evaluate._pick_lift
  lift     sum over ads of (truth of the picked image - mean truth of the ad's images) / sum of the means, in %

Functions
  creative_table(...)   one row per creative: ad, creative, n, c, score, truth weight
  scores(T, beta, m)    picker score r for every creative
  replay(T, ...)        cross-fitted beta and m; lift of the judge alone, raw and smoothed observed CTR and the
                        picker; paired differences with ad-bootstrap CIs
  stability(T, s2, ...) share of ads whose pick changes when the judge is retrained, judge alone vs picker
"""
import hashlib
import numpy as np
import pandas as pd

BETAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
MS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
M_JUDGE_ALONE = 1e12          # effectively infinite: picks by the judge's score alone


def _fold(ads, seed=11):
    return np.array([int(hashlib.md5(f"{seed}:{a}".encode()).hexdigest()[:8], 16) % 2 for a in ads])


def creative_table(count_rows, truth_rows, judge, m_truth=200.0):
    """count_rows: daily rows (ad, creative, impressions, clicks) the picker may use (label period).
    truth_rows: daily rows for the truth (outcome period, randomized slice).
    judge: DataFrame[creative, score].
    Keeps ads with >= 2 creatives that have a score and truth impressions."""
    C = count_rows.groupby(["ad", "creative"], as_index=False)[["impressions", "clicks"]].sum()
    C = C.rename(columns={"impressions": "n", "clicks": "c"})
    O = truth_rows.groupby(["ad", "creative"], as_index=False)[["impressions", "clicks"]].sum()
    O = O[O.impressions > 0]
    tot = O.groupby("ad")[["impressions", "clicks"]].transform("sum")
    O["v"] = (O.clicks + m_truth * tot.clicks / tot.impressions) / (O.impressions + m_truth)
    T = O[["ad", "creative", "v"]].merge(C, on=["ad", "creative"], how="left").fillna({"n": 0.0, "c": 0.0})
    T = T.merge(judge.rename(columns={judge.columns[0]: "creative", judge.columns[1]: "score"}), on="creative")
    return finish_table(T)


def finish_table(T):
    """From columns ad, creative, v (truth), n, c (counts the picker may use), score: keep ads with >= 2
    creatives and add pbar (ad CTR shrunk toward the global CTR), z (standardized within-ad score) and fold.
    Use directly when the truth is already computed (e.g. the CreativeRanking pick set for the Qwen judge)."""
    T = T[T.groupby("ad").creative.transform("size") >= 2].reset_index(drop=True)
    g = float(T.c.sum() / max(T.n.sum(), 1))
    ad_n, ad_c = T.groupby("ad").n.transform("sum"), T.groupby("ad").c.transform("sum")
    T["pbar"] = (ad_c + 1000 * g) / (ad_n + 1000)
    dev = T.score - T.groupby("ad").score.transform("mean")
    T["z"] = dev / (dev.std() if dev.std() > 0 else 1.0)        # standardized within-ad score deviation
    T["fold"] = _fold(T.ad.to_numpy())
    return T


def scores(T, beta, m, z=None):
    z = T.z.to_numpy() if z is None else z
    e = np.exp(beta * z)
    w = e / pd.Series(e).groupby(T.ad.to_numpy()).transform("mean").to_numpy()
    if m >= M_JUDGE_ALONE:
        return z + 0.0        # judge alone (ties broken like the judge)
    return (T.c.to_numpy() + m * T.pbar.to_numpy() * w) / (T.n.to_numpy() + m)


def _picks(T, r, seed=0):
    """Index of the picked creative per ad (ties broken at random, reproducibly)."""
    jitter = np.random.default_rng(seed).random(len(T)) * 1e-12
    return pd.Series(r + jitter).groupby(T.ad.to_numpy()).idxmax().to_numpy()


def _contrib(T, r):
    """Per-ad numerator (picked truth - mean truth) and denominator (mean truth)."""
    mean_v = T.groupby("ad").v.transform("mean").to_numpy()
    pk = _picks(T, r)
    ads = T.ad.to_numpy()[pk]
    return pd.DataFrame({"ad": ads, "num": T.v.to_numpy()[pk] - mean_v[pk], "den": mean_v[pk]}).set_index("ad")


def lift(T, r, mask=None):
    d = _contrib(T, r)
    if mask is not None:
        d = d[d.index.isin(set(T.ad[mask]))]
    return float(100 * d.num.sum() / d.den.sum())


def _choose(T, fold, betas, ms):
    """Best (beta, m) on one fold of ads by pick lift."""
    mask = (T.fold == fold).to_numpy()
    sub = T[mask].reset_index(drop=True)
    best = None
    for b in betas:
        for m in ms:
            v = lift(sub, scores(sub, b, m))
            if best is None or v > best[0]:
                best = (v, b, m)
    return best[1], best[2]


def choose_all(T, betas, ms):
    """Best (beta, m) on ALL ads: the setting to deploy, once the cross-fitted replay has shown the gain is real.
    Also returns the lift of every grid point, to show how flat the optimum is."""
    grid = {(b, m): lift(T, scores(T, b, m)) for b in betas for m in ms}
    (b, m) = max(grid, key=grid.get)
    return b, m, grid


def crossfit_scores(T, betas, ms):
    """Picker scores with (beta, m) chosen on the other fold. Returns (r, {fold: (beta, m)})."""
    r = np.zeros(len(T))
    chosen = {}
    for k in (0, 1):
        b, m = _choose(T, 1 - k, betas, ms)
        chosen[k] = (b, m)
        mk = (T.fold == k).to_numpy()
        r[mk] = scores(T, b, m)[mk]
    return r, chosen


def _boot(T, ra, rb, n_boot=1000, seed=0):
    """Ad-bootstrap of lift(rb) - lift(ra), in points; returns (diff, lo, hi)."""
    A, B = _contrib(T, ra), _contrib(T, rb).reindex(_contrib(T, ra).index)
    na, nb, den = A.num.to_numpy(), B.num.to_numpy(), A.den.to_numpy()
    est = 100 * (nb.sum() - na.sum()) / den.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(A), size=(n_boot, len(A)))
    bs = 100 * (nb[idx].sum(1) - na[idx].sum(1)) / den[idx].sum(1)
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def replay(T, betas=BETAS, ms=MS, n_boot=1000):
    """The offline go/no-go for the picker arm (guide Part D, step 2)."""
    r_judge = scores(T, 0, M_JUDGE_ALONE)
    r_raw = np.where(T.n.to_numpy() > 0, T.c.to_numpy() / np.maximum(T.n.to_numpy(), 1), T.pbar.to_numpy())
    r_obs, ch_obs = crossfit_scores(T, [0.0], ms)                  # observed CTR smoothed toward the ad (beta = 0)
    r_brace, ch = crossfit_scores(T, betas, ms)
    out = {"ads": int(T.ad.nunique()), "creatives": int(len(T)),
           "lift_pct": {"judge_alone": lift(T, r_judge), "observed_ctr_raw": lift(T, r_raw),
                        "observed_ctr_smoothed": lift(T, r_obs), "brace_picker": lift(T, r_brace)},
           "chosen": {"brace_picker": {str(k): {"beta": b, "m": m} for k, (b, m) in ch.items()},
                      "observed_ctr_smoothed": {str(k): {"m": m} for k, (b, m) in ch_obs.items()}},
           "diff_points": {}}
    for name, ra in (("brace_minus_judge_alone", r_judge), ("brace_minus_observed_smoothed", r_obs),
                     ("brace_minus_observed_raw", r_raw)):
        e, lo, hi = _boot(T, ra, r_brace, n_boot)
        out["diff_points"][name] = {"diff": e, "ci95": [lo, hi]}
    b_all, m_all, grid = choose_all(T, betas, ms)
    best = grid[(b_all, m_all)]
    near = sorted([(round(v, 4), b, m) for (b, m), v in grid.items() if v >= best - 0.02], reverse=True)[:10]
    out["production_setting"] = {"beta": b_all, "m": m_all, "lift_pct_in_sample": best,
                                 "settings_within_0.02_points": [{"beta": b, "m": m, "lift_pct": v} for v, b, m in near]}
    betas_chosen = [b for b, _ in ch.values()]
    out["judge_carries_signal"] = bool(min(betas_chosen) > 0)
    out.update(breakdowns(T, r_judge, r_brace, n_boot))
    out["_scores"] = {"judge": r_judge, "brace": r_brace}
    return out


def breakdowns(T, r_judge, r_brace, n_boot=1000):
    """What the online test needs from the replay.
    by_traffic: lift of the judge alone and of the picker, and their difference with a CI, in terciles of the ad's
      mean label-period impressions per creative (the paper's Table 4 columns).
    triggered: share of ads where the picker and the judge alone pick different creatives, and on those ads the
      relative CTR change of the picker's pick over the judge's pick (truth = outcome-period slice CTR). The
      expected change on ALL impressions is about triggered_relative_lift_pct x the triggered share of impressions;
      the ad share is a rough stand-in for the impression share."""
    out = {"by_traffic": {}}
    per_ad = T.groupby("ad").n.mean()
    q = per_ad.quantile([1 / 3, 2 / 3]).to_numpy()
    terc = pd.cut(per_ad, [-np.inf, q[0], q[1], np.inf], labels=["low", "mid", "high"])
    for name in ("low", "mid", "high"):
        ads = set(terc.index[terc == name])
        mk = T.ad.isin(ads).to_numpy()
        S = T[mk].reset_index(drop=True)
        rj, rb = r_judge[mk], r_brace[mk]
        e, lo, hi = _boot(S, rj, rb, n_boot)
        out["by_traffic"][name] = {"ads": len(ads), "mean_impr_per_creative": float(per_ad[terc == name].mean()),
                                   "lift_pct_judge_alone": lift(S, rj), "lift_pct_brace_picker": lift(S, rb),
                                   "brace_minus_judge_alone": {"diff": e, "ci95": [lo, hi]}}
    pj, pb = _picks(T, r_judge), _picks(T, r_brace)
    diff = T.creative.to_numpy()[pj] != T.creative.to_numpy()[pb]
    vj, vb = T.v.to_numpy()[pj][diff], T.v.to_numpy()[pb][diff]
    out["triggered"] = {"ads_share_pct": float(100 * diff.mean()), "ads": int(diff.sum()),
                        "relative_lift_pct": float(100 * (vb.sum() / vj.sum() - 1)) if diff.any() else 0.0}
    return out


def _apply(T, chosen):
    """Picker scores with the given per-fold settings {fold: {'beta': b, 'm': m}}."""
    r = np.zeros(len(T))
    for k, bm in chosen.items():
        mk = (T.fold == int(k)).to_numpy()
        r[mk] = scores(T, bm["beta"], bm["m"])[mk]
    return r


def stability(T, judge2, chosen):
    """Share of ads whose pick changes when the judge is retrained, on the same clicks: under the judge alone,
    and under the picker with its settings held fixed across the retrain (as in production, where beta and m
    are refitted on their own schedule). chosen: replay()['chosen']['brace_picker']. judge2: DataFrame[creative, score]."""
    s2 = judge2.rename(columns={judge2.columns[0]: "creative", judge2.columns[1]: "score"})
    T2 = T.drop(columns=["score", "z"]).merge(s2, on="creative", how="left")      # keeps T's row order
    ok = T2.groupby("ad").score.transform(lambda x: x.notna().all()).to_numpy(bool)
    T1, T2 = T[ok].reset_index(drop=True), T2[ok].reset_index(drop=True)
    dev = T2.score - T2.groupby("ad").score.transform("mean")
    T2["z"] = dev / (dev.std() if dev.std() > 0 else 1.0)
    p1j, p2j = _picks(T1, scores(T1, 0, M_JUDGE_ALONE)), _picks(T2, scores(T2, 0, M_JUDGE_ALONE))
    p1b, p2b = _picks(T1, _apply(T1, chosen)), _picks(T2, _apply(T2, chosen))
    return {"ads": int(len(p1j)),
            "pick_changes_pct_judge_alone": float(100 * (T1.creative.to_numpy()[p1j] != T2.creative.to_numpy()[p2j]).mean()),
            "pick_changes_pct_brace_picker": float(100 * (T1.creative.to_numpy()[p1b] != T2.creative.to_numpy()[p2b]).mean())}
