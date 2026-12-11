"""Fit BRACE per traffic level and derive the three tools: soft labels, noise ceiling, high-confidence pairs.

What the three tools are (plain-language definitions used in the paper and the guide)
  soft label     sigma_i = P(A truly has the higher CTR | pair i's clicks). Replaces the 0/1 training label.
  noise ceiling  C = the accuracy a PERFECT judge (one that always knows the true winner) would score against
                 our hard labels. If C = 63%, a judge at 60% label accuracy is already close to perfect, and
                 "label accuracy 60% -> 61%" may be noise, not progress. Estimated without knowing the truth:
                 for each pair, the perfect judge agrees with the label with probability sigma_i if the label
                 says A, 1 - sigma_i if it says B; C is the average over non-tied pairs.
  HC test set    pairs whose soft label is > 0.95 or < 0.05. On these, the label is almost surely right, so
                 accuracy there is close to TRUE accuracy (gap <= 1 - C_S, Lemma 1c in the paper).

Why "per traffic level": pairs with little traffic and pairs with lots of traffic can come from different
populations of ads (bigger advertisers, different verticals) with different typical creative differences.
So G is fitted separately within bins of min(n_a, n_b), cut at 50 / 100 / 300 / 1000 impressions.

Adaptive delivery (production traffic outside the randomized slice; paper Section 4)
  level_by="ad_total"  traffic levels from the ad's total impressions (column ad_impr), cut at its quintiles,
                       because under adaptive delivery a pair's own impressions depend on how it was judged.
  ratio_bins=[...]     G is also fitted separately per bin of the impression share of the more-served image
                       (gaps tend to be larger where delivery is unbalanced). G stays symmetric by default.
  orient_by_share=True optional diagnostic: orient each pair so 'a' is the more-served image and let G be
                       asymmetric. G_mean_by_group > 0 then shows the served image tends to be truly better.
                       Do NOT train on these labels: the prior would encode the incumbent judge's serving
                       choices and feed them back into the next judge.
  cross_source_check() THE CHECK for adaptive traffic: labels from adaptive-only clicks vs labels from the
                       randomized slice, observed vs predicted agreement (like the split-half check).

Functions
  fit_brace(P)            -> FitResult with soft labels (P['soft']), hard labels, ties, fitted G per level
  ceiling(P)              -> C over non-tied pairs
  hc_mask(P, thr)         -> high-confidence pairs (soft > thr or < 1 - thr), non-tied
  split_half_check(...)   -> observed vs predicted agreement of labels from odd and even days (the model check)
  filter_table(...)       -> how common label filters (>= N impressions, CTR gap) change pairs kept and ceiling
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from . import model

TRAFFIC_LEVELS = [50, 100, 300, 1000]   # cut points on min(n_a, n_b), as in the paper
RATIO_BINS = [0.6, 0.75, 0.9]           # cut points on max(n_a, n_b) / (n_a + n_b) for adaptive traffic


def traffic_level(P, levels=TRAFFIC_LEVELS, by="min_pair"):
    """Traffic level index 0..len(levels) for every pair.
    by="min_pair": from the smaller side's impressions (randomized delivery, as in the paper).
    by="ad_total": from the ad's total label-period impressions, column ad_impr (adaptive delivery);
                   levels=None cuts at the quintiles over ads."""
    if by == "ad_total":
        x = P["ad_impr"].to_numpy(float)
        if levels is None:
            levels = list(np.quantile(P.drop_duplicates("ad")["ad_impr"], [0.2, 0.4, 0.6, 0.8]))
        return np.digitize(x, levels)
    return np.digitize(np.minimum(P.n_a.to_numpy(), P.n_b.to_numpy()), TRAFFIC_LEVELS if levels is None else levels)


def ratio_bin(P, bins=RATIO_BINS):
    """Bin of the more-served image's share of the pair's impressions (0 = balanced)."""
    na, nb = P.n_a.to_numpy(float), P.n_b.to_numpy(float)
    return np.digitize(np.maximum(na, nb) / (na + nb), bins)


def counts(P, prefix=""):
    """(n_a, c_a, n_b, c_b) as float arrays; prefix selects another window, e.g. 'out_' or 'h0_'."""
    na, ca = P[f"{prefix}n_a"].to_numpy(float), P[f"{prefix}c_a"].to_numpy(float)
    nb, cb = P[f"{prefix}n_b"].to_numpy(float), P[f"{prefix}c_b"].to_numpy(float)
    return na, ca, nb, cb


@dataclass
class FitResult:
    fits: dict = field(default_factory=dict)       # group -> (grid, w): the fitted prior G of that group
    levels: list = None                            # traffic-level cut points (None = defaults / quintiles)
    report: dict = field(default_factory=dict)     # summaries for report.json (e.g. sd of G per group)
    oriented: bool = False                         # True if fitted with a = more-served image (ratio bins)


def fit_brace(P, fit_n=60000, seed=0, levels=None, min_pairs=50, level_by="min_pair", ratio_bins=None,
              orient_by_share=False):
    """Fit G per traffic level (and per impression-ratio bin if ratio_bins) and add columns to the pair table:
      tie   observed CTRs exactly equal (includes 0 vs 0 clicks); every hard-label recipe drops these
      hard  1 if A's observed CTR is higher (the current production-style label), else 0
      soft  BRACE soft label sigma
      level traffic level index; group = the fit group (level, or level x ratio bin)
      flip  True where the pair was re-oriented (b more served) for fitting; soft is already turned back

    G is fitted per group on a random sample of up to fit_n non-tied pairs with clicks (the sample is plenty:
    G is a 1-D distribution), then APPLIED to all pairs of that group, including ties and 0-click pairs.
    Pairs with no clicks get soft = 0.5. A group with < min_pairs usable pairs borrows a pooled fit.
    Randomized delivery (default): symmetric G per traffic level, as in the paper. ratio_bins adds the
    impression-ratio bin to the fit group; orient_by_share is a diagnostic only (see the module docstring).

    Porting: fitting is the only step that needs one machine; the outputs (grid, w per group) are tiny and can
    be broadcast to compute 'soft' on any number of pairs (model.posterior_sign) in a distributed job.
    Returns (P with new columns, FitResult).
    """
    rng = np.random.default_rng(seed)
    na, ca, nb, cb = counts(P)
    tie = (ca / na) == (cb / nb)
    hard = ((ca / na) > (cb / nb)).astype(int)
    lev = traffic_level(P, levels, by=level_by)
    oriented = bool(orient_by_share)
    flip = (nb > na) if oriented else np.zeros(len(P), bool)
    oa, oca = np.where(flip, nb, na), np.where(flip, cb, ca)      # oriented counts: a = more-served image
    ob, ocb = np.where(flip, na, nb), np.where(flip, ca, cb)
    K = oca + ocb
    lr = np.log(oa / ob)
    grp = lev * 10 + ratio_bin(P, ratio_bins) if ratio_bins is not None else lev
    soft_o = np.full(len(P), 0.5)
    res = FitResult(levels=list(levels) if levels is not None else None)
    pooled = None
    for gv in np.unique(grp):
        m = grp == gv
        cand = np.flatnonzero(m & ~tie & (K > 0))
        if len(cand) < min_pairs:   # too few pairs: borrow the pooled fit
            if pooled is None:
                allc = np.flatnonzero(~tie & (K > 0))
                idx = rng.choice(allc, min(fit_n, len(allc)), replace=False)
                pooled = model.fit_npmle(oca[idx], K[idx], lr[idx], symmetric=not oriented)
            g, w = pooled
        else:
            idx = rng.choice(cand, min(fit_n, len(cand)), replace=False)
            g, w = model.fit_npmle(oca[idx], K[idx], lr[idx], symmetric=not oriented)
        res.fits[int(gv)] = (g, w)
        soft_o[m] = model.posterior_sign(oca[m], K[m], lr[m], g, w)
    soft = np.clip(np.where(flip, 1 - soft_o, soft_o), 0.0, 1.0)   # guard float round-off
    P = P.assign(tie=tie, hard=hard, soft=soft, level=lev, group=grp, flip=flip)
    # sd of G = typical size of true log-CTR differences between two creatives of the same ad, per group;
    # mean of G (oriented fits only) > 0 means the more-served image tends to be truly better
    res.report["G_sd_by_group"] = {str(k): round(float(np.sqrt((w * g ** 2).sum())), 3) for k, (g, w) in res.fits.items()}
    if oriented:
        res.report["G_mean_by_group"] = {str(k): round(float((w * g).sum()), 3) for k, (g, w) in res.fits.items()}
    res.report["level_by"], res.report["ratio_bins"] = level_by, ratio_bins
    res.report["group_code"] = "group = 10 * traffic level + ratio bin" if ratio_bins is not None else "group = traffic level"
    res.oriented = oriented
    return P, res


def fit_on(P, prefix, suffix, valid=None, **kw):
    """Fit BRACE on another set of counts in the same pair table (e.g. prefix 's_' = randomized-slice counts)
    and add tie{suffix}, hard{suffix}, soft{suffix}, level{suffix}. Pairs outside `valid` (default: both images
    have impressions in that window) get NaN. Returns (P, FitResult)."""
    na, ca, nb, cb = counts(P, prefix)
    ok = (na > 0) & (nb > 0) if valid is None else valid
    sub = pd.DataFrame({"n_a": na[ok], "c_a": ca[ok], "n_b": nb[ok], "c_b": cb[ok]})
    if "ad_impr" in P:
        sub["ad"], sub["ad_impr"] = P["ad"].to_numpy()[ok], P["ad_impr"].to_numpy()[ok]
    sub, res = fit_brace(sub, **kw)
    for c in ("tie", "hard", "soft", "level"):
        col = np.full(len(P), np.nan)
        col[ok] = sub[c].to_numpy(float)
        P[c + suffix] = col
    return P, res


def agreement(P):
    """Per pair: probability that a perfect judge agrees with the hard label = y sigma + (1 - y)(1 - sigma)."""
    s = P.soft.to_numpy()
    return np.where(P.hard.to_numpy() == 1, s, 1 - s)


def ceiling(P, mask=None):
    """Noise ceiling C = mean agreement over non-tied pairs (optionally within mask, e.g. test pairs or HC)."""
    m = ~P.tie.to_numpy(bool)
    if mask is not None:
        m &= mask
    return float(agreement(P)[m].mean()) if m.any() else float("nan")


def hc_mask(P, thr=0.95):
    """High-confidence pairs: non-tied and soft label beyond thr on either side."""
    s = P.soft.to_numpy()
    return (~P.tie.to_numpy(bool)) & ((s > thr) | (s < 1 - thr))


def ceiling_by_min_clicks(P, bins=(0, 2, 5, 10, 20, 50, np.inf)):
    """Ceiling within bins of the weaker side's clicks: shows how quickly labels become trustworthy."""
    nt = ~P.tie.to_numpy(bool)
    mc = np.minimum(P.c_a.to_numpy(), P.c_b.to_numpy())
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = nt & (mc >= lo) & (mc < hi)
        rows.append({"min_clicks": f"{int(lo)}-{'' if np.isinf(hi) else int(hi) - 1}", "pairs": int(m.sum()),
                     "ceiling": ceiling(P, m) if m.any() else None})
    return rows


def split_half_check(P, res, min_impr_sets=(0, 100, 1000)):
    """THE MODEL CHECK. P must carry even-day counts (h0_*) and odd-day counts (h1_*).

    Observed: how often the hard label from even days agrees with the hard label from odd days (pairs where
    both halves are non-tied). Predicted: the same rate computed from the fitted G (model.predicted_agreement).
    If the label model is right, the two match (in the paper: within ~0.5 points). This is what justifies
    trusting the ceiling and the soft labels on new data, so always report it. A gap > ~2 points means
    something is off (strong drift across days, clicks not binomial, wrong pairing unit): investigate first.
    """
    n0a, c0a, n0b, c0b = counts(P, "h0_")
    n1a, c1a, n1b, c1b = counts(P, "h1_")
    if res.oriented:                      # use the orientation the fit used (a = more-served image)
        f = P["flip"].to_numpy(bool)
        n0a, n0b = np.where(f, n0b, n0a), np.where(f, n0a, n0b)
        c0a, c0b = np.where(f, c0b, c0a), np.where(f, c0a, c0b)
        n1a, n1b = np.where(f, n1b, n1a), np.where(f, n1a, n1b)
        c1a, c1b = np.where(f, c1b, c1a), np.where(f, c1a, c1b)
    ok = (n0a > 0) & (n0b > 0) & (n1a > 0) & (n1b > 0)        # both creatives served in both halves
    r0 = np.where(ok, c0a / np.maximum(n0a, 1) - c0b / np.maximum(n0b, 1), 0)   # CTR gap, even days
    r1 = np.where(ok, c1a / np.maximum(n1a, 1) - c1b / np.maximum(n1b, 1), 0)   # CTR gap, odd days
    both = ok & (r0 != 0) & (r1 != 0)
    obs = (np.sign(r0) == np.sign(r1)).astype(float)
    pred = np.full(len(P), np.nan)
    lev = P.group.to_numpy() if "group" in P else P.level.to_numpy()
    for lv, (g, w) in res.fits.items():
        sel = np.flatnonzero(both & (lev == lv))
        if len(sel):
            pred[sel] = model.predicted_agreement(c0a[sel] + c0b[sel], n0a[sel], n0b[sel],
                                                  c1a[sel] + c1b[sel], n1a[sel], n1b[sel], g, w)
    mn = np.minimum(P.n_a.to_numpy(), P.n_b.to_numpy())
    out = []
    for t in min_impr_sets:
        m = both & (mn >= t)
        if m.sum() == 0:
            continue
        out.append({"subset": f">= {t} impressions per image" if t else "all pairs", "pairs": int(m.sum()),
                    "observed": float(obs[m].mean()), "predicted": float(np.nanmean(pred[m]))})
    return out


def cross_source_check(P, res_slice, x_prefix="x_", s_prefix="s_", level_col="level_slice"):
    """THE CHECK FOR ADAPTIVE TRAFFIC. Two independent labels per pair: one from adaptive-only clicks (x_*,
    matched days) and one from the randomized slice (s_*). Observed: how often their hard labels agree.
    Predicted: the agreement implied by the slice's fitted G if adaptive clicks follow the same model.
    A clear shortfall (observed below predicted by more than ~2 points) means adaptive clicks are biased, e.g. by
    serving that reacts to clicks or by time effects: then train on slice labels only, or correct further.
    Reported overall and per slice traffic level. Do not split by how unbalanced adaptive delivery was: the
    more-served image tends to be the better one (that is what the judge is for), so agreement rises with
    imbalance for reasons that have nothing to do with bias in the clicks."""
    na, ca, nb, cb = counts(P, x_prefix)
    sa, sca, sb, scb = counts(P, s_prefix)
    ok = (na > 0) & (nb > 0) & (sa > 0) & (sb > 0) & ~np.isnan(P[level_col].to_numpy(float))
    rx = np.where(ok, ca / np.maximum(na, 1) - cb / np.maximum(nb, 1), 0)
    rs = np.where(ok, sca / np.maximum(sa, 1) - scb / np.maximum(sb, 1), 0)
    both = ok & (rx != 0) & (rs != 0)
    obs = (np.sign(rx) == np.sign(rs)).astype(float)
    pred = np.full(len(P), np.nan)
    lev = P[level_col].to_numpy(float)
    for lv, (g, w) in res_slice.fits.items():
        sel = np.flatnonzero(both & (lev == lv))
        if len(sel):
            pred[sel] = model.predicted_agreement(ca[sel] + cb[sel], na[sel], nb[sel],
                                                  sca[sel] + scb[sel], sa[sel], sb[sel], g, w)
    out = []
    for name, m in [("all pairs", both)] + [(f"slice traffic level {int(lv)}", both & (lev == lv))
                                            for lv in np.unique(lev[both])]:
        m = m & ~np.isnan(pred)
        if m.sum() >= 200:
            out.append({"subset": name, "pairs": int(m.sum()), "observed": float(obs[m].mean()),
                        "predicted": float(pred[m].mean())})
    return out


def filter_table(P, filters):
    """filters: list of (name, fn) where fn(P) -> boolean mask over pairs. Reports share kept and ceiling,
    on non-tied pairs (ties are dropped by every published recipe). The point for the paper: common filters
    throw away most pairs and still leave labels far from clean (ceiling well below 100%)."""
    nt = ~P.tie.to_numpy(bool)
    rows = []
    for name, fn in filters:
        m = nt & fn(P)
        rows.append({"filter": name, "pairs_kept_pct": 100.0 * m.sum() / nt.sum(), "pairs": int(m.sum()),
                     "ceiling": ceiling(P, m) if m.any() else None})
    return rows


def default_filters(prod_min_impr=100):
    """The filters reported in the paper, plus our production recipe (>= prod_min_impr impressions per image).
    Edit this list to match exactly what the production label pipeline does."""
    mn = lambda P: np.minimum(P.n_a.to_numpy(), P.n_b.to_numpy())
    ctr_a = lambda P: P.c_a.to_numpy() / P.n_a.to_numpy()
    ctr_b = lambda P: P.c_b.to_numpy() / P.n_b.to_numpy()

    def gap(P):
        """Relative CTR gap hi/lo - 1 (infinite when the weaker side has 0 clicks)."""
        a, b = ctr_a(P), ctr_b(P)
        hi, lo = np.maximum(a, b), np.minimum(a, b)
        return np.where(lo > 0, hi / np.where(lo > 0, lo, 1) - 1, np.inf)
    return [
        ("None", lambda P: np.ones(len(P), bool)),
        ("Relative CTR gap >= 10%", lambda P: gap(P) >= 0.10),
        (f">= {prod_min_impr} impressions per image (production recipe)", lambda P: mn(P) >= prod_min_impr),
        (">= 1,000 impressions per image", lambda P: mn(P) >= 1000),
        (">= 1,000 impressions, gap > 5%", lambda P: (mn(P) >= 1000) & (gap(P) > 0.05)),
        ("BRACE high-confidence (soft > 0.95 or < 0.05)", lambda P: hc_mask(P)),
    ]
