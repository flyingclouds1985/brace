"""From daily creative logs to pairs.

Input: one row per (ad, creative, day) with impressions and clicks. Column names are configurable.
An "ad" is the unit whose creatives are compared (CreativeRanking calls it a product): every pair is two
creatives of the same ad, so audience, placement and timing largely cancel.

Data flow (what scripts/01_ceiling_report.py does with these functions)

    daily logs ──load_logs──> [ad, creative, day, impressions, clicks]
               ──assign_split──> + split (train/val/test, by ad)
               ──time_split──> + period (label = first 2/3 of each ad's days, outcome = last 1/3), day_rank
               ──aggregate("label")──> per-creative label-period totals
               ──build_pairs──> one row per within-ad pair: ad, a, b, n_a, c_a, n_b, c_b
               ──attach_counts──> + out_* (outcome-period counts), h0_* / h1_* (even / odd label days)

Why the two time periods: labels (and the soft labels) are built from the label period only. The outcome period
is "the future": later days no label or judge has seen. A judge that is truly better should agree more often
with which creative wins in the outcome period. This is our offline proxy for online impact.

Main functions
  load_logs(path, cols)                       -> DataFrame[ad, creative, day, impressions, clicks]
  assign_split(df, test_frac, val_frac, seed) -> adds column 'split' (train/val/test) by ad, hash-stable
  time_split(df, label_frac)                  -> adds 'period' (label/outcome) per ad, by day order
  aggregate(df, period)                       -> per-creative totals in that period
  halves(df_label)                            -> per-creative totals on odd and even days of the label period
  build_pairs(cre, max_pairs_per_ad, seed)    -> one row per within-ad pair, randomly oriented
  window_counts(P, d, prefix, matched)        -> each pair's counts in a window of daily rows; matched=True keeps
                                                 only days on which BOTH creatives served (adaptive delivery)

Adaptive delivery (production; see the guide, Part A step 4)
  When the served image gets most of the traffic, an image's impressions depend on how it was judged, and its
  traffic may come on different days than its rival's. Two things in this file handle that:
  - load_logs(..., source_col=...) keeps a 'source' column: 'slice' for the randomized exploration slice,
    'adaptive' for everything else. Evaluation uses slice counts only (delivery there matches the label model).
  - window_counts(..., matched=True) counts a pair's clicks only over days on which both images were served, so
    a day-of-week or trend effect cannot masquerade as a creative difference.

Porting notes
  - These steps are plain group-bys and a self-join; for very large data do them in Presto/Spark SQL and hand
    the resulting pair table (same columns) to fit.py. The self-join in build_pairs grows as (creatives per ad)^2;
    use max_pairs_per_ad to cap ads with many creatives.
  - If the production label pipeline already produces pairs, the only things you must reproduce are: pairs are
    within one ad, both sides' counts come from the same time window, and the split is by ad.
"""
import hashlib
import numpy as np
import pandas as pd

STD = ["ad", "creative", "day", "impressions", "clicks"]   # internal column names used everywhere downstream


def load_logs(path, ad_col="ad_id", creative_col="creative_id", day_col="date",
              impr_col="impressions", click_col="clicks", source_col=None, slice_value="slice"):
    """Read CSV or Parquet and rename columns to the internal names.
    Duplicate (ad, creative, day[, source]) rows are summed. Rows with zero impressions are dropped.
    clicks > impressions is an error: it usually means the click and impression definitions do not match
    (e.g. clicks attributed over a longer window than impressions).
    source_col: optional column that marks the randomized exploration slice; rows whose value equals
    slice_value become source='slice', all others source='adaptive'."""
    df = pd.read_parquet(path) if str(path).endswith((".parquet", ".pq")) else pd.read_csv(path)
    keys = ["ad", "creative", "day"]
    if source_col:
        df["source"] = np.where(df[source_col].astype(str) == str(slice_value), "slice", "adaptive")
        keys.append("source")
    df = df.rename(columns={ad_col: "ad", creative_col: "creative", day_col: "day",
                            impr_col: "impressions", click_col: "clicks"})[STD + keys[3:]]
    df["ad"] = df["ad"].astype(str)              # IDs as strings so joins never silently mis-type
    df["creative"] = df["creative"].astype(str)
    df["day"] = pd.to_datetime(df["day"])
    df = df.groupby(keys, as_index=False)[["impressions", "clicks"]].sum()
    df = df[df.impressions > 0]
    bad = df.clicks > df.impressions
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have clicks > impressions; check the click definition")
    return df.reset_index(drop=True)


def _unit_hash(s, seed):
    """Deterministic pseudo-random number in [0, 1] from an ID (same on every machine and every rerun)."""
    return int(hashlib.md5(f"{seed}:{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign_split(df, test_frac=0.2, val_frac=0.1, seed=0):
    """Split by ad (never by pair), deterministically from a hash, so reruns agree.
    By ad, because pairs from the same ad share creatives: splitting by pair would put the same image in
    train and test and inflate test accuracy. If the production judge already has a train/test split, use
    that split instead (replace this column) so the test set is truly unseen by both judges."""
    ads = pd.Series(df["ad"].unique())
    u = ads.map(lambda a: _unit_hash(a, seed))
    split = np.where(u < test_frac, "test", np.where(u < test_frac + val_frac, "val", "train"))
    return df.merge(pd.DataFrame({"ad": ads, "split": split}), on="ad")


def time_split(df, label_frac=2 / 3):
    """First label_frac of each ad's days = label period (labels are built from it); the rest = outcome period
    (held out: later days nobody has trained on). Ads with one day are label-only.

    Days are ranked per ad (day_rank = 0, 1, 2, ... over the days the ad actually served), so ads that started
    at different dates are each split by their own timeline. day_rank is reused by halves()."""
    df = df.copy()
    df["day_rank"] = df.groupby("ad")["day"].rank(method="dense").astype(int) - 1
    nd = df.groupby("ad")["day_rank"].transform("max") + 1           # number of active days of the ad
    n_label = np.maximum(1, np.ceil(nd * label_frac)).astype(int)
    n_label = np.where(nd == 1, 1, np.minimum(n_label, nd - 1))      # keep >= 1 outcome day when possible
    df["period"] = np.where(df["day_rank"] < n_label, "label", "outcome")
    return df


def aggregate(df, period=None):
    """Per-creative totals (impressions, clicks), optionally restricted to one period."""
    d = df if period is None else df[df["period"] == period]
    return d.groupby(["ad", "creative"], as_index=False)[["impressions", "clicks"]].sum()


def halves(df_label):
    """Per-creative totals on even and odd days (by each ad's day rank) of the label period.
    Used by the split-half model check: two independent "replicates" of the same label, built from disjoint
    days. Alternating days (rather than first half / second half) keeps the two halves balanced in time."""
    h = df_label["day_rank"] % 2
    A = df_label[h == 0].groupby(["ad", "creative"])[["impressions", "clicks"]].sum()
    B = df_label[h == 1].groupby(["ad", "creative"])[["impressions", "clicks"]].sum()
    return A, B


def build_pairs(cre, max_pairs_per_ad=None, seed=0, min_impressions=1):
    """All within-ad pairs of creatives with >= min_impressions, randomly oriented (a vs b).

    Random orientation (coin flip for which creative is 'a') matters: the label model assumes the order is
    arbitrary (symmetric prior), and a judge evaluated on pairs that are always ordered e.g. by ID could look
    better or worse than it is. Output counts are floats (the model needs floats)."""
    rng = np.random.default_rng(seed)
    c = cre[cre.impressions >= min_impressions][["ad", "creative", "impressions", "clicks"]].reset_index(drop=True)
    c["i"] = c.groupby("ad").cumcount()                       # index of creative within its ad
    P = c.merge(c, on="ad", suffixes=("_a", "_b"))            # self-join within ad
    P = P[P.i_a < P.i_b].reset_index(drop=True)               # each unordered pair once
    if max_pairs_per_ad:                                      # optional cap: random subset of pairs per ad
        P = P.assign(_r=rng.random(len(P))).sort_values(["ad", "_r"])
        P = P[P.groupby("ad").cumcount() < max_pairs_per_ad].drop(columns="_r").reset_index(drop=True)
    flip = rng.random(len(P)) < 0.5
    return pd.DataFrame({
        "ad": P["ad"].values,
        "a": np.where(flip, P.creative_b, P.creative_a), "b": np.where(flip, P.creative_a, P.creative_b),
        "n_a": np.where(flip, P.impressions_b, P.impressions_a).astype(float),
        "c_a": np.where(flip, P.clicks_b, P.clicks_a).astype(float),
        "n_b": np.where(flip, P.impressions_a, P.impressions_b).astype(float),
        "c_b": np.where(flip, P.clicks_a, P.clicks_b).astype(float)})


def attach_counts(P, table, prefix):
    """Add per-creative counts from another window to the pair table, as {prefix}n_a, {prefix}c_a, {prefix}n_b,
    {prefix}c_b. `table` has index (ad, creative) and columns impressions, clicks. A creative absent from the
    table (did not serve in that window) gets 0 / 0.
    Prefixes used by the scripts: out_ = outcome period, h0_ / h1_ = even / odd days of the label period."""
    t = table if isinstance(table.index, pd.MultiIndex) else table.set_index(["ad", "creative"])
    for side in ("a", "b"):
        x = t.reindex(list(zip(P["ad"], P[side])))
        P[f"{prefix}n_{side}"] = x["impressions"].fillna(0).to_numpy(float)
        P[f"{prefix}c_{side}"] = x["clicks"].fillna(0).to_numpy(float)
    return P


def window_counts(P, d, prefix, matched=False):
    """Add {prefix}n_a, {prefix}c_a, {prefix}n_b, {prefix}c_b: each pair's impressions and clicks in the daily
    rows d (any subset: a period, a source, odd days...).

    matched=False: plain totals per creative over d (same as attach_counts).
    matched=True:  only days on which BOTH creatives of the pair have impressions in d. Use this for adaptive
                   traffic, where one image may be served mostly on days the other is not.
    Porting: matched=True is a join of the pair list with the daily table on (ad, a, day) and (ad, b, day); in
    SQL, group by pair after an inner join on day. Size grows with pairs x active days."""
    if not matched:
        return attach_counts(P, d.groupby(["ad", "creative"])[["impressions", "clicks"]].sum(), prefix)
    dd = d.groupby(["ad", "creative", "day"], as_index=False)[["impressions", "clicks"]].sum()
    key = pd.DataFrame({"pid": np.arange(len(P)), "ad": P["ad"].to_numpy(), "a": P["a"].to_numpy(),
                        "b": P["b"].to_numpy()})
    A = key.merge(dd, left_on=["ad", "a"], right_on=["ad", "creative"])[["pid", "day", "impressions", "clicks"]]
    B = key.merge(dd, left_on=["ad", "b"], right_on=["ad", "creative"])[["pid", "day", "impressions", "clicks"]]
    M = A.merge(B, on=["pid", "day"], suffixes=("_a", "_b"))
    S = M.groupby("pid")[["impressions_a", "clicks_a", "impressions_b", "clicks_b"]].sum().reindex(range(len(P)))
    S = S.fillna(0)
    P[f"{prefix}n_a"], P[f"{prefix}c_a"] = S.impressions_a.to_numpy(float), S.clicks_a.to_numpy(float)
    P[f"{prefix}n_b"], P[f"{prefix}c_b"] = S.impressions_b.to_numpy(float), S.clicks_b.to_numpy(float)
    return P


def ad_impressions(df_label):
    """Total label-period impressions of each ad (all creatives, all sources): the traffic level used for
    adaptive delivery, where the pair's own impressions depend on how the judge ranked its images."""
    return df_label.groupby("ad")["impressions"].sum()
