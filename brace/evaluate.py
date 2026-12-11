"""Noise-aware evaluation of creative judges.

A judge is given as one score per creative (higher = more clicks expected); a pair's prediction is
score_a > score_b. Test pairs P must carry label-period counts, BRACE columns (tie, hard, soft) and, for the
outcome metrics, outcome-period counts out_n_a, out_c_a, out_n_b, out_c_b (see scripts/01_ceiling_report.py).

Metrics, from cheapest/noisiest to most meaningful
  label_acc            accuracy against hard labels on non-tied test pairs. What everyone reports; capped by C.
  pct_of_ceiling       (label_acc - 50%) / (C - 50%): how much of the achievable gain over chance we get.
  hc_acc               accuracy on the high-confidence test set: close to TRUE accuracy (labels ~always right).
                       Few pairs, so wider CIs, but it is the honest number.
  outcome_agree        agreement with which creative wins in the LATER outcome period (unseen days). Proxy for
                       "would picking by this judge have helped". Noisy per pair, unbiased for comparisons.
  est_true_acc_all_pairs  estimated P(judge picks the truly better creative), on ALL test pairs, via the
                       confidence-conditioned estimator below. outcome_agree_predicted is its self-check: if it
                       matches the observed outcome_agree, the estimator is calibrated on this data.
  pick_lift_pct        outcome-period CTR of each ad's top-scored creative vs the ad's average creative.
                       Closest offline analogue of the online metric.

judge_metrics(P, scores, C)              one judge, all metrics above
compare(P, scores_A, scores_B, ...)      paired difference B - A on each metric with ad-level bootstrap CIs

Why paired and why ad-bootstrap: both judges are scored on the same pairs, so most noise cancels in the
difference; pairs from the same ad are correlated, so we resample ads, not pairs.
"""
import numpy as np
import pandas as pd
from . import model
from .fit import hc_mask


def load_test_pairs(path, split="test", eval_on="auto"):
    """Test pairs from scripts/01_ceiling_report.py. With eval_on "slice" (or "auto" when the pairs carry slice
    labels, i.e. 01 ran with --source-col), the randomized-slice counts and labels replace the all-traffic ones,
    so every metric below is computed on the slice without changing the metric code. Returns (P, on_slice)."""
    P = pd.read_csv(path, dtype={"ad": str, "a": str, "b": str})
    P = P[P.split == split].reset_index(drop=True)
    on_slice = eval_on == "slice" or (eval_on == "auto" and "soft_slice" in P)
    if on_slice:
        P = P[P.soft_slice.notna()].reset_index(drop=True)
        for w in ("", "out_"):
            for s_ in ("n_a", "c_a", "n_b", "c_b"):
                P[f"{w}{s_}"] = P[f"s_{w}{s_}"]
        P["tie"], P["hard"] = P.tie_slice.astype(bool), P.hard_slice.astype(int)
        P["soft"], P["level"] = P.soft_slice, P.level_slice.astype(int)
    return P, on_slice


def pair_scores(P, scores, creative_col="creative", score_col="score"):
    """score(a) - score(b) per pair (NaN if a creative has no score)."""
    m = scores.set_index(creative_col)[score_col]
    sa, sb = P["a"].map(m).to_numpy(float), P["b"].map(m).to_numpy(float)
    return sa - sb


def _oriented(P, pred):
    """Re-orient every pair so that 'first' = the judge's predicted winner. Returns (clicks of predicted winner,
    total clicks, log impression ratio winner/loser)."""
    ka = np.where(pred, P.c_a, P.c_b).astype(float)
    K = (P.c_a + P.c_b).to_numpy(float)
    lr = np.where(pred, np.log(P.n_a / P.n_b), np.log(P.n_b / P.n_a))
    return ka, K, lr


def estimated_true_accuracy(P, diff, bins=10):
    """Confidence-conditioned estimator (paper Section 3.2) of the judge's TRUE accuracy on all pairs.

    Steps: orient each pair by the judge's predicted winner (so theta > 0 means the judge is right), bin pairs by
    |score difference| (the judge is more often right when it is confident), fit an ASYMMETRIC G per bin (the
    judge's picks are not symmetric: if it is any good, theta leans positive), and average the posterior
    probability that the predicted winner truly wins.

    Also returns the predicted agreement with outcome-period labels when outcome counts are present: compare it
    with the observed outcome agreement as a check of the estimator. Returns (est_true_acc, predicted_outcome_agree).
    """
    pred = diff > 0
    ka, K, lr = _oriented(P, pred)
    conf = np.abs(diff)
    edges = np.quantile(conf, np.linspace(0, 1, bins + 1))          # equal-count confidence bins
    b = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, bins - 1)
    est = np.empty(len(P))
    has_out = all(c in P for c in ("out_n_a", "out_n_b"))
    num = den = 0.0
    if has_out:
        oK = (P.out_c_a + P.out_c_b).to_numpy(float)
        on1 = np.where(pred, P.out_n_a, P.out_n_b).astype(float)    # outcome impressions, predicted winner
        on2 = np.where(pred, P.out_n_b, P.out_n_a).astype(float)    # outcome impressions, predicted loser
        has = (on1 > 0) & (on2 > 0)
    for k in range(bins):
        mk = np.flatnonzero(b == k)
        if len(mk) == 0:
            continue
        g, w = model.fit_npmle(ka[mk], K[mk], lr[mk], symmetric=False, iters=300)
        for s0 in range(0, len(mk), 20000):                         # chunked posterior (memory)
            ii = mk[s0:s0 + 20000]
            LL = model.loglik(ka[ii], K[ii], lr[ii], g)
            LL -= LL.max(1, keepdims=True)
            Pm = np.exp(LL) * w[None, :]
            Pm /= Pm.sum(1, keepdims=True)
            est[ii] = Pm[:, g > 1e-12].sum(1) + 0.5 * Pm[:, np.abs(g) <= 1e-12].sum(1)
            if has_out:
                h = has[ii]
                if h.any():
                    # P(outcome label says predicted winner wins), conditional on non-tie, under the posterior
                    pw, pt, _ = model.label_probs(oK[ii][h], on1[ii][h], on2[ii][h], g)
                    num += float((Pm[h] * pw).sum())
                    den += float((Pm[h] * (1 - pt)).sum())
    return float(est.mean()), (num / den if has_out and den > 0 else None)


def _pick_lift(P, scores, outcome, m_prior=200.0):
    """Outcome-period CTR of each ad's top-scored creative vs the ad's average creative, in percent.

    Per-creative outcome CTRs are shrunk toward the ad's CTR with m_prior pseudo-impressions (otherwise a
    creative with 10 impressions and 1 click has "10% CTR" and dominates). Only ads in P (the test split) with
    >= 2 creatives in the outcome period count. Lift is summed over ads (larger ads count proportionally to CTR)."""
    o = outcome.groupby(["ad", "creative"], as_index=False)[["impressions", "clicks"]].sum()
    o = o[o.impressions > 0]
    tot = o.groupby("ad")[["impressions", "clicks"]].transform("sum")
    o["v"] = (o.clicks + m_prior * tot.clicks / tot.impressions) / (o.impressions + m_prior)
    o = o[o.groupby("ad").creative.transform("size") >= 2]
    o = o.merge(scores.rename(columns={scores.columns[0]: "creative", scores.columns[1]: "score"}), on="creative")
    o = o[o.ad.isin(set(P["ad"]))]
    if o.empty:
        return None
    mean_v = o.groupby("ad").v.mean()
    pick = o.loc[o.groupby("ad").score.idxmax()].set_index("ad").v
    return float(100 * (pick - mean_v.loc[pick.index]).sum() / mean_v.loc[pick.index].sum())


def judge_metrics(P, scores, C, outcome=None, estimator=True):
    """All metrics for one judge. scores: DataFrame[creative, score]. C: ceiling of these test pairs.
    outcome: daily logs restricted to the outcome period (for pick lift), optional.
    estimator=False skips est_true_acc (the slowest part, ~1 min per 1M pairs)."""
    diff = pair_scores(P, scores)
    if np.isnan(diff).any():
        raise ValueError(f"{int(np.isnan(diff).sum())} test pairs have a creative without a score")
    pred = diff > 0
    nt = ~P.tie.to_numpy(bool)
    y = P.hard.to_numpy() == 1
    hc = hc_mask(P)
    m = {"label_acc": float((pred == y)[nt].mean())}
    m["pct_of_ceiling"] = float((m["label_acc"] - 0.5) / (C - 0.5))
    m["hc_pairs"] = int(hc.sum())
    m["hc_acc"] = float((pred == y)[hc].mean())
    if "out_n_a" in P:
        oa, ob = P.out_c_a / P.out_n_a.replace(0, np.nan), P.out_c_b / P.out_n_b.replace(0, np.nan)
        ok = (oa.notna() & ob.notna() & (oa != ob)).to_numpy()     # both served, not tied, in outcome period
        m["outcome_pairs"] = int(ok.sum())
        m["outcome_agree"] = float((pred[ok] == (oa > ob).to_numpy()[ok]).mean()) if ok.any() else None
    if estimator:
        m["est_true_acc_all_pairs"], m["outcome_agree_predicted"] = estimated_true_accuracy(P, diff)
    if outcome is not None:
        m["pick_lift_pct"] = _pick_lift(P, scores, outcome)
    return m


def _boot_diff(P, val_a, val_b, mask, n_boot, rng):
    """Ad-level bootstrap of mean(val_b - val_a) over pairs in mask. Resamples whole ads (with their pairs)."""
    d = pd.DataFrame({"ad": P["ad"].to_numpy()[mask], "d": (val_b - val_a)[mask]})
    g = d.groupby("ad").d.agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    est = s.sum() / n.sum()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return float(est), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(boots.std(ddof=1))


def compare(P, scores_a, scores_b, n_boot=2000, seed=0, min_pairs=200):
    """Paired comparison on the same test pairs: B minus A, in accuracy points, with 95% ad-bootstrap CIs,
    bootstrap standard errors and the number of pairs behind each metric.

    verdict applies the paper's rule: B is better only if it is better on BOTH primary metrics (hc_acc and
    outcome_agree) by at least twice the standard error ("gain"); worse on either by 2 SE is "loss"; anything
    else is "tie". With fewer than min_pairs pairs behind either primary metric the verdict is "insufficient
    data" (a handful of HC pairs gives SEs of 10+ points and meaningless calls). label_acc is reported but does
    not enter the verdict."""
    rng = np.random.default_rng(seed)
    pa, pb = pair_scores(P, scores_a) > 0, pair_scores(P, scores_b) > 0
    y = P.hard.to_numpy() == 1
    nt = ~P.tie.to_numpy(bool)
    out = {}
    for name, mask in (("label_acc", nt), ("hc_acc", hc_mask(P))):
        e, lo, hi, se = _boot_diff(P, (pa == y).astype(float), (pb == y).astype(float), mask, n_boot, rng)
        out[name] = {"diff_points": 100 * e, "ci95": [100 * lo, 100 * hi], "se_points": 100 * se,
                     "pairs": int(mask.sum())}
    if "out_n_a" in P:
        oa, ob = P.out_c_a / P.out_n_a.replace(0, np.nan), P.out_c_b / P.out_n_b.replace(0, np.nan)
        ok = (oa.notna() & ob.notna() & (oa != ob)).to_numpy()
        yo = (oa > ob).to_numpy()
        e, lo, hi, se = _boot_diff(P, (pa == yo).astype(float), (pb == yo).astype(float), ok, n_boot, rng)
        out["outcome_agree"] = {"diff_points": 100 * e, "ci95": [100 * lo, 100 * hi], "se_points": 100 * se,
                                "pairs": int(ok.sum())}
    out["verdict"] = verdict(out, min_pairs)
    return out


def verdict(cmp, min_pairs=200):
    """The paper's decision rule on a compare() result: "gain" if B beats A on both hc_acc and outcome_agree by
    at least 2 SE (and by more than 0), "loss" if B is worse on either by at least 2 SE (and by more than 0),
    else "tie". "insufficient data" when outcome counts are missing or either metric rests on fewer than
    min_pairs pairs."""
    prim = [cmp.get(k) for k in ("hc_acc", "outcome_agree")]
    if any(r is None for r in prim):
        return "insufficient data (no outcome counts)"
    small = [k for k, r in zip(("hc_acc", "outcome_agree"), prim) if r.get("pairs", min_pairs) < min_pairs]
    if small:
        detail = ", ".join(f"{k}: {cmp[k]['pairs']} pairs" for k in small)
        return f"insufficient data ({detail}; need {min_pairs})"
    if all(r["diff_points"] > 0 and r["diff_points"] >= 2 * r["se_points"] for r in prim):
        return "gain"
    if any(r["diff_points"] < 0 and r["diff_points"] <= -2 * r["se_points"] for r in prim):
        return "loss"
    return "tie"
