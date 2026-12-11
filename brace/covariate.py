"""Covariate-informed BRACE: centre each pair's prior on what a judge predicts from the images.
(Content-informed labels, treatment S+I of guide Part B; paper Section 3.3.)

Idea. Plain BRACE treats every pair the same before seeing clicks: "most pairs are close". But an image model
may already know that A looks much better than B. Covariate-informed BRACE moves pair i's prior to centre on
beta * s_i, where s_i is the judge's score difference, and lets clicks update from there. For pairs with few
clicks this sharpens the soft label using image information; for pairs with many clicks, clicks dominate.

  theta_i = beta * s_i + e_i,   e_i ~ G_level

Two safety rules, both implemented here:
  1. CROSS-FITTING. s_i must come from a judge that did NOT see pair i's clicks, otherwise the judge's own
     training labels leak into the prior (it would learn its own noise back). Split ads into two folds, train a
     judge on fold 0's click-only soft labels and score fold 1's creatives, and vice versa.
  2. beta IS LEARNED, can be 0. beta is chosen from a grid by the profile marginal likelihood (how well the
     clicks are predicted), summed over traffic levels, each with its own G. If the judge carries no
     information beyond traffic, beta = 0 wins and the labels fall back to plain BRACE (Proposition 2).
     The beta = 0 fit uses a wider grid so it can absorb the spread that beta * s would otherwise explain;
     without that, beta > 0 could win just because its grid is effectively wider.

Usage
  fold = cross_fit_folds(P)                    # 0/1 per pair, by ad
  ... train judge_0 on pairs with fold == 0 (soft labels), score creatives of fold-1 ads -> m1(creative)
  ... train judge_1 on fold == 1, score creatives of fold-0 ads -> m0(creative)
  s = score_difference(P, scores)              # scores: DataFrame[creative, score] holding the cross-fitted scores
  P2, info = covariate_labels(P, s)            # adds column 'soft_cov'; info has beta and the profile

Diagnostics in info: if corr_s_with_traffic is large (|r| > 0.3), the judge score mostly tracks traffic, not
image quality; be cautious. If at_grid_top is True, rerun script 02 with a wider --betas grid.
"""
import hashlib
import numpy as np
import pandas as pd
from . import model
from .fit import traffic_level, counts, TRAFFIC_LEVELS

BETAS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]   # candidate values of beta (score-difference units)


def cross_fit_folds(P, seed=777):
    """Fold 0/1 per pair, by hash of the ad (all pairs of an ad in the same fold)."""
    ads = pd.Series(P["ad"].unique())
    f = ads.map(lambda a: int(hashlib.md5(f"{seed}:{a}".encode()).hexdigest()[:8], 16) % 2)
    return P["ad"].map(dict(zip(ads, f))).to_numpy()


def score_difference(P, scores, creative_col="creative", score_col="score"):
    """s_i = score(a) - score(b) from a (creative, score) table. Every creative must have a score."""
    m = scores.set_index(creative_col)[score_col]
    sa, sb = P["a"].map(m), P["b"].map(m)
    if sa.isna().any() or sb.isna().any():
        raise ValueError(f"{int(sa.isna().sum() + sb.isna().sum())} creatives have no cross-fitted score")
    return (sa - sb).to_numpy(float)


def _grid_limit(ka, K, logr):
    """Grid half-width from the 99.9th percentile of empirical log CTR ratios (see model.default_grid)."""
    m = K > 0
    d = np.log((ka[m] + 0.5) / (K[m] - ka[m] + 0.5)) - logr[m]
    return 1.1 * float(np.quantile(np.abs(d), 0.999))


def _grids(ka, K, logr, s, betas, cap=12.0, step=0.02):
    """Two grids with the same spacing: one for beta > 0 (residual e), and a wider one for beta = 0 that covers
    max(beta) * |s| more, so the beta = 0 model can represent everything the beta > 0 models can (fair test)."""
    lim = float(np.clip(max(_grid_limit(ka, K, logr + b * s) for b in betas), 1.0, cap))
    q = float(np.quantile(np.abs(s), 0.999))
    lim0 = min(cap + max(betas) * q, lim + max(betas) * q)
    mk = lambda L: model.symmetric_grid(L, 2 * int(np.ceil(L / step)) + 1)
    return mk(lim), mk(lim0)


def select_beta(P, s, betas=BETAS, fit_n=60000, seed=0, min_level=50):
    """Choose beta by profile marginal likelihood: for each candidate beta, fit G per traffic level on the
    shifted offsets and sum the log-likelihoods; pick the best. Returns (beta, {beta: loglik - loglik(beta=0)}).
    A positive profile difference of a few hundred log-likelihood units on 60k pairs is decisive."""
    rng = np.random.default_rng(seed)
    na, ca, nb, cb = counts(P)
    K, lr = ca + cb, np.log(na / nb)
    lev = P["level"].to_numpy() if "level" in P.columns else traffic_level(P)   # same levels as fit_brace
    has = np.flatnonzero(K > 0)
    sub = rng.choice(has, min(fit_n, len(has)), replace=False)    # one shared sample for all betas
    ka_, K_, lr_, s_, lv_ = ca[sub], K[sub], lr[sub], s[sub], lev[sub]
    g_pos, g_zero = _grids(ka_, K_, lr_, s_, betas)
    levels = [lv for lv in np.unique(lv_) if (lv_ == lv).sum() >= min_level]
    prof = {}
    for b in betas:
        grid = g_zero if b == 0 else g_pos
        tot = 0.0
        for lv in levels:
            m = lv_ == lv
            # theta = b*s + e  <=>  offset becomes logr + b*s and e has prior G (asymmetric: s breaks symmetry)
            _, w = model.fit_npmle(ka_[m], K_[m], lr_[m] + b * s_[m], grid=grid, symmetric=False)
            tot += model.marginal_loglik(ka_[m], K_[m], lr_[m] + b * s_[m], grid, w)
        prof[b] = tot
    bhat = max(prof, key=prof.get)
    return bhat, {str(k): v - prof[0] for k, v in prof.items()}


def covariate_labels(P, s, betas=BETAS, fit_n=60000, seed=0, min_level=50):
    """Adds 'soft_cov' = P(beta*s + e > 0 | clicks). Pairs with no clicks follow the prior centred on beta * s,
    so unlike plain BRACE they are not all 0.5. Returns (P with soft_cov, info dict for the report)."""
    bhat, prof = select_beta(P, s, betas, fit_n, seed, min_level)
    rng = np.random.default_rng(seed + 1)
    na, ca, nb, cb = counts(P)
    K, lr = ca + cb, np.log(na / nb)
    lev = P["level"].to_numpy() if "level" in P.columns else traffic_level(P)   # same levels as fit_brace
    out = np.full(len(P), 0.5)
    for lv in np.unique(lev):
        m = lev == lv
        cand = np.flatnonzero(m & (K > 0))
        if len(cand) < min_level:
            cand = np.flatnonzero(K > 0)
        idx = rng.choice(cand, min(fit_n, len(cand)), replace=False)
        g, w = model.fit_npmle(ca[idx], K[idx], lr[idx] + bhat * s[idx], symmetric=False)
        out[m] = model.posterior_sign(ca[m], K[m], lr[m], g, w, shift=bhat * s[m])
    info = {"beta": bhat, "beta_profile_loglik_vs_0": prof, "sd_s": float(np.std(s)),
            "standardized_weight": float(bhat * np.std(s)),      # beta * sd(s): how much the prior moves, typically
            "corr_s_with_traffic": {
                "log_total_clicks": float(np.corrcoef(s[K > 0], np.log(K[K > 0]))[0, 1]),
                "log_impression_ratio": float(np.corrcoef(s, lr)[0, 1]),
                "traffic_level": float(np.corrcoef(s, lev)[0, 1])},
            "at_grid_top": bool(bhat == max(betas))}
    return P.assign(soft_cov=out), info
