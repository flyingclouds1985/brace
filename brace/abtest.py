"""Power and analysis for an online test of a creative judge (control = current judge, treatment = judge
retrained with BRACE soft labels).

Input for analysis: one row per (arm, unit), where unit is the RANDOMIZATION unit (user bucket, user, or ad,
whichever the experiment platform randomizes on), with summed impressions and clicks (optionally a value such as
revenue). Ratio metrics (CTR = clicks / impressions, value per impression) are analysed with the delta method,
clustered by unit, which is the correct variance when impressions within a unit are correlated.

power_mde(hist, ...)        minimum detectable relative lift from a historical (one-arm) unit table
units_for_mde(hist, lift)   units needed (both arms) for a target lift
analyze(df, ...)            lift, 95% CI and p-value per metric
srm_check(df)               sample-ratio-mismatch check (were units split as planned?)
bootstrap_lift(df)          unit-bootstrap CI, a sanity check on the delta method

Why the delta method (and not a t-test on per-impression clicks): impressions of the same user/unit are
correlated, so treating each impression as independent understates the variance and gives false positives.
We treat each randomization unit as one observation (x_i = clicks, y_i = impressions) and use the
first-order (delta-method) variance of the ratio sum(x)/sum(y). This is the standard ratio-metric analysis
used by online experimentation platforms; if Meta's experiment platform already reports CTR lift with CIs,
use its numbers for the paper and use this module only to plan and to cross-check.

Porting: inputs are small aggregated tables (one row per unit per arm), produced by one SQL query over the
experiment's exposure and click logs; no other dependency.
"""
import numpy as np
import pandas as pd
from scipy import stats


def _ratio_stats(x, y):
    """Ratio R = sum x / sum y over units, with delta-method variance of R (units i.i.d.).
    Var(R) ~= (Var x - 2 R Cov(x, y) + R^2 Var y) / (n * mean(y)^2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    mx, my = x.mean(), y.mean()
    R = mx / my
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    cxy = np.cov(x, y, ddof=1)[0, 1]
    var_R = (vx - 2 * R * cxy + R ** 2 * vy) / (n * my ** 2)
    return R, var_R, n


def srm_check(df, arm_col="arm", expected=None):
    """Chi-square test that units were split in the planned proportions (default: equal).
    expected: optional {arm: share}. p < 0.001 = "sample ratio mismatch": assignment or logging is broken
    (e.g. treatment crashes for some users, or bots filtered differently), and the lift cannot be trusted."""
    counts = df.groupby(arm_col).size()
    exp_share = np.full(len(counts), 1 / len(counts)) if expected is None else \
        np.array([expected[a] for a in counts.index], float)
    chi2, p = stats.chisquare(counts.to_numpy(), counts.sum() * exp_share / exp_share.sum())
    return {"units_per_arm": counts.to_dict(), "chi2": float(chi2), "p_value": float(p),
            "srm_suspected": bool(p < 0.001)}


def analyze(df, arm_col="arm", control="control", treatment="treatment", num_col="clicks", den_col="impressions",
            alpha=0.05, metric_name=None):
    """Relative lift of the ratio metric sum(num)/sum(den), treatment vs control, with a delta-method CI on the
    log ratio (so the CI is for the relative lift).
    Works for any ratio metric: CTR (clicks/impressions), revenue per impression (revenue/impressions), etc.
    Returns control and treatment values, relative lift in %, 95% CI in %, two-sided p-value."""
    c, t = df[df[arm_col] == control], df[df[arm_col] == treatment]
    Rc, vc, nc = _ratio_stats(c[num_col], c[den_col])
    Rt, vt, nt = _ratio_stats(t[num_col], t[den_col])
    log_lift = np.log(Rt / Rc)
    se = np.sqrt(vc / Rc ** 2 + vt / Rt ** 2)     # Var(log R) ~= Var(R) / R^2; arms independent
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * (1 - stats.norm.cdf(abs(log_lift) / se))
    return {"metric": metric_name or f"{num_col}/{den_col}", "control": Rc, "treatment": Rt,
            "units": {"control": nc, "treatment": nt},
            "relative_lift_pct": 100 * (np.exp(log_lift) - 1),
            "ci95_pct": [100 * (np.exp(log_lift - z * se) - 1), 100 * (np.exp(log_lift + z * se) - 1)],
            "p_value": float(p)}


def bootstrap_lift(df, arm_col="arm", control="control", treatment="treatment", num_col="clicks",
                   den_col="impressions", n_boot=2000, seed=0):
    """Unit-level bootstrap CI of the relative lift (a check on the delta method)."""
    rng = np.random.default_rng(seed)
    c, t = df[df[arm_col] == control], df[df[arm_col] == treatment]
    xc, yc, xt, yt = (a.to_numpy(float) for a in (c[num_col], c[den_col], t[num_col], t[den_col]))
    out = np.empty(n_boot)
    for i in range(n_boot):
        ic, it = rng.integers(0, len(xc), len(xc)), rng.integers(0, len(xt), len(xt))
        out[i] = (xt[it].sum() / yt[it].sum()) / (xc[ic].sum() / yc[ic].sum()) - 1
    return [100 * float(np.percentile(out, 2.5)), 100 * float(np.percentile(out, 97.5))]


def power_mde(hist, num_col="clicks", den_col="impressions", treat_share=0.5, units_total=None,
              alpha=0.05, power=0.8):
    """Minimum detectable relative lift (in %) for a two-arm test, from a historical table with one row per
    unit over a window like the planned test (same unit definition, same duration). units_total defaults to the
    number of units in `hist` (i.e. the whole population in the test); pass a smaller number for a slice."""
    x, y = hist[num_col].to_numpy(float), hist[den_col].to_numpy(float)
    R, var_R, n = _ratio_stats(x, y)
    # Logic: var_R * n is the variance contribution of ONE unit; dividing by R^2 puts it on the log scale.
    # With N_t, N_c units per arm, se(log lift) = sqrt(v1/N_t + v1/N_c); MDE = (z_{1-a/2} + z_power) * se.
    per_unit_var_log = var_R * n / R ** 2           # variance of log R for a single unit
    N = n if units_total is None else units_total
    nt, nc = N * treat_share, N * (1 - treat_share)
    se = np.sqrt(per_unit_var_log / nt + per_unit_var_log / nc)
    mde = (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se
    return {"baseline": R, "units_total": int(N), "treat_share": treat_share,
            "mde_relative_lift_pct": 100 * (np.exp(mde) - 1)}


def units_for_mde(hist, target_lift_pct, num_col="clicks", den_col="impressions", treat_share=0.5,
                  alpha=0.05, power=0.8):
    """Units needed (total, both arms) to detect a relative lift of target_lift_pct."""
    x, y = hist[num_col].to_numpy(float), hist[den_col].to_numpy(float)
    R, var_R, n = _ratio_stats(x, y)
    v1 = var_R * n / R ** 2
    d = np.log(1 + target_lift_pct / 100)
    zz = (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) ** 2
    N = zz * v1 * (1 / treat_share + 1 / (1 - treat_share)) / d ** 2
    return int(np.ceil(N))
