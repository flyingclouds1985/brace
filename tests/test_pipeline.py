"""End-to-end checks on synthetic data with known truth. Run: python -m pytest tests -q   (about 1 minute)"""
import os, subprocess, sys, json
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from brace import abtest as ab, model  # noqa: E402


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("synth"))
    run("scripts/make_synthetic_logs.py", "--out", d, "--ads", "3000", "--units", "20000")
    run("scripts/01_ceiling_report.py", "--logs", f"{d}/creative_daily.csv", "--out", f"{d}/out")
    return d


def test_ceiling_matches_truth(synth):
    P = pd.read_csv(f"{synth}/out/pairs.csv.gz", dtype={"a": str, "b": str})
    t = pd.read_csv(f"{synth}/truth.csv").set_index("creative").logit
    y = (t.loc[P.a].to_numpy() > t.loc[P.b].to_numpy()).astype(int)
    nt = ~P.tie.to_numpy(bool)
    true_C = (P.hard.to_numpy()[nt] == y[nt]).mean()
    rep = json.load(open(f"{synth}/out/report.json"))
    assert abs(rep["ceiling_all_pairs"] - true_C) < 0.015
    s = P.soft.to_numpy()
    hc = nt & ((s > 0.95) | (s < 0.05))
    assert (P.hard.to_numpy()[hc] == y[hc]).mean() > 0.95


def test_split_half_prediction(synth):
    for r in json.load(open(f"{synth}/out/report.json"))["split_half"]:
        if r["pairs"] > 2000:
            assert abs(r["observed"] - r["predicted"]) < 0.02


def test_downstream_scripts(synth):
    run("scripts/02_export_training_labels.py", "--pairs", f"{synth}/out/pairs.csv.gz", "--out", f"{synth}/lab",
        "--crossfit-scores", f"{synth}/scores_control.csv")
    tr = pd.read_csv(f"{synth}/lab/train_pairs.csv.gz")
    assert {"soft", "hard", "fold", "soft_cov"} <= set(tr.columns) and tr.soft.between(0, 1).all()
    assert tr.soft_cov.notna().all() and not np.allclose(tr.soft_cov, tr.soft)      # training pairs: content-informed
    va = pd.read_csv(f"{synth}/lab/val_pairs.csv.gz")
    assert np.allclose(va.soft_cov, va.soft)                                         # validation keeps click-only
    run("scripts/03_evaluate_judges.py", "--pairs", f"{synth}/out/pairs.csv.gz", "--logs", f"{synth}/creative_daily.csv",
        "--judge", f"control={synth}/scores_control.csv", "--judge", f"treatment={synth}/scores_treatment.csv",
        "--out", f"{synth}/eval.json")
    ev = json.load(open(f"{synth}/eval.json"))
    assert ev["metrics"]["treatment"]["est_true_acc_all_pairs"] > ev["metrics"]["control"]["est_true_acc_all_pairs"]
    run("scripts/04_ab_power.py", "--units", f"{synth}/hist_units.csv", "--target-lift", "1")
    run("scripts/05_ab_analyze.py", "--results", f"{synth}/ab_units.csv", "--value-col", "revenue",
        "--out", f"{synth}/ab.json")


def test_npmle_recovers_two_point_prior():
    rng = np.random.default_rng(1)
    theta = rng.choice([-0.5, 0.5], 20000)
    K = rng.integers(5, 60, 20000)
    ka = rng.binomial(K, 1 / (1 + np.exp(-theta)))
    g, w = model.fit_npmle(ka, K, np.zeros_like(theta, float))
    assert abs(np.sum(w * np.abs(g)) - 0.5) < 0.1


def test_ab_aa_coverage():
    """A/A tests: the delta-method 95% CI should cover zero about 95% of the time."""
    rng = np.random.default_rng(2)
    cover = 0
    for _ in range(200):
        n = 2000
        imp = rng.poisson(rng.lognormal(4, 1, n)) + 1
        clk = rng.binomial(imp, np.clip(rng.lognormal(np.log(0.02), 0.5, n), 0, 1))
        df = pd.DataFrame({"arm": np.where(rng.random(n) < 0.5, "control", "treatment"),
                           "impressions": imp, "clicks": clk})
        lo, hi = ab.analyze(df)["ci95_pct"]
        cover += lo <= 0 <= hi
    assert 0.90 <= cover / 200 <= 0.99


# ---------------------------------------------------------------- adaptive delivery and the picker (Nov 28)
from brace import pairs as bp, picker as pk  # noqa: E402


def test_matched_days_counts():
    d = pd.DataFrame({"ad": "x", "creative": ["a", "a", "b", "b"],
                      "day": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03"]),
                      "impressions": [10, 20, 30, 40], "clicks": [1, 2, 3, 4]})
    P = pd.DataFrame({"ad": ["x"], "a": ["a"], "b": ["b"]})
    m = bp.window_counts(P.copy(), d, "", matched=True)
    assert (m.n_a[0], m.c_a[0], m.n_b[0], m.c_b[0]) == (20, 2, 30, 3)     # only the shared day
    u = bp.window_counts(P.copy(), d, "", matched=False)
    assert (u.n_a[0], u.n_b[0]) == (30, 70)


def test_picker_nests_production_rules():
    rng = np.random.default_rng(3)
    rows = []
    for ad in range(300):
        for j in range(3):
            rows.append((f"ad{ad}", f"c{ad}_{j}", rng.random(), rng.integers(1, 500), rng.random()))
    T = pd.DataFrame(rows, columns=["ad", "creative", "v", "n", "score"])
    T["c"] = rng.binomial(T.n, 0.02)
    T["pbar"] = 0.02
    dev = T.score - T.groupby("ad").score.transform("mean")
    T["z"], T["fold"] = dev / dev.std(), 0
    judge_pick = T.groupby("ad").score.idxmax().to_numpy()
    assert (pk._picks(T, pk.scores(T, 1.0, pk.M_JUDGE_ALONE)) == judge_pick).all()      # m -> inf: judge alone
    assert (pk._picks(T, pk.scores(T, 2.0, 1e9)) == judge_pick).all()                    # very large m: same
    raw = T.c / T.n
    raw_pick = pk._picks(T, raw.to_numpy())
    assert (pk._picks(T, pk.scores(T, 0.0, 1e-6)) == raw_pick).mean() > 0.99            # m -> 0: raw CTR


@pytest.fixture(scope="module")
def synth_adaptive(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("synth_adaptive"))
    run("scripts/make_synthetic_logs.py", "--out", d, "--ads", "5000", "--units", "2000", "--adaptive",
        "--days", "28", "--slice-share", "0.2")
    run("scripts/01_ceiling_report.py", "--logs", f"{d}/creative_daily.csv", "--out", f"{d}/out", "--source-col", "source")
    return d


def test_adaptive_report_and_checks(synth_adaptive):
    rep = json.load(open(f"{synth_adaptive}/out/report.json"))
    assert rep["settings"]["adaptive"] and rep["settings"]["matched_days"] and rep["settings"]["level_by"] == "ad_total"
    assert "slice" in rep and "all_traffic" in rep
    for r in rep["slice"]["split_half"]:
        if r["pairs"] > 2000:
            assert abs(r["observed"] - r["predicted"]) < 0.03
    overall = rep["cross_source_check"][0]
    assert overall["subset"] == "all pairs" and abs(overall["observed"] - overall["predicted"]) < 0.025
    P = pd.read_csv(f"{synth_adaptive}/out/pairs.csv.gz", dtype={"a": str, "b": str})
    assert {"soft_slice", "hard_slice", "s_out_n_a", "x_n_a", "ad_impr"} <= set(P.columns)
    assert P.soft.between(0, 1).all()


def test_adaptive_eval_and_picker(synth_adaptive):
    d = synth_adaptive
    run("scripts/03_evaluate_judges.py", "--pairs", f"{d}/out/pairs.csv.gz", "--logs", f"{d}/creative_daily.csv",
        "--source-col", "source", "--judge", f"control={d}/scores_control.csv",
        "--judge", f"treatment={d}/scores_treatment.csv", "--out", f"{d}/eval.json", "--no-estimator")
    ev = json.load(open(f"{d}/eval.json"))
    assert ev["evaluated_on"] == "randomized slice"
    run("scripts/06_picker_replay.py", "--logs", f"{d}/creative_daily.csv", "--source-col", "source",
        "--judge", f"{d}/scores_control.csv", "--judge2", f"{d}/scores_retrained.csv", "--out", f"{d}/picker",
        "--split", "all", "--n-boot", "200")
    pr = json.load(open(f"{d}/picker/picker.json"))
    L = pr["lift_pct"]
    assert all(np.isfinite(v) for v in L.values())
    assert L["brace_picker"] > L["observed_ctr_raw"]          # the judge's prior adds to the clicks
    assert {"pick_changes_pct_judge_alone", "pick_changes_pct_brace_picker"} <= set(pr["stability"])
    assert set(pr["by_traffic"]) == {"low", "mid", "high"} and 0 <= pr["triggered"]["ads_share_pct"] <= 100


def test_verdict_and_retrospective(synth_adaptive):
    """03 reports the paper's 2-SE verdict; 07 builds Table E from past tests with known online outcomes."""
    d = synth_adaptive
    ev = json.load(open(f"{d}/eval.json")) if os.path.exists(f"{d}/eval.json") else None
    if ev is None:
        run("scripts/03_evaluate_judges.py", "--pairs", f"{d}/out/pairs.csv.gz", "--source-col", "source",
            "--judge", f"control={d}/scores_control.csv", "--judge", f"treatment={d}/scores_treatment.csv",
            "--out", f"{d}/eval.json", "--no-estimator")
        ev = json.load(open(f"{d}/eval.json"))
    cmp = ev["paired_vs_control"]["treatment"]
    assert cmp["verdict"].split(" (")[0] in ("gain", "tie", "loss", "insufficient data") and cmp["hc_acc"]["se_points"] > 0
    from brace.evaluate import verdict
    r = lambda d, se, n=1000: {"diff_points": d, "se_points": se, "pairs": n}
    assert verdict({"hc_acc": r(1.0, 0.4), "outcome_agree": r(0.3, 0.1)}) == "gain"
    assert verdict({"hc_acc": r(1.0, 0.4), "outcome_agree": r(0.1, 0.1)}) == "tie"
    assert verdict({"hc_acc": r(-1.0, 0.4), "outcome_agree": r(0.3, 0.1)}) == "loss"
    assert verdict({"hc_acc": r(0.0, 0.0), "outcome_agree": r(0.0, 0.0)}) == "tie"            # zero SE is no evidence
    assert verdict({"hc_acc": r(5.0, 1.0, 6), "outcome_agree": r(0.3, 0.1)}).startswith("insufficient data")
    sd = os.path.join(d, "past_scores")
    os.makedirs(sd, exist_ok=True)
    c = pd.read_csv(f"{d}/scores_control.csv", dtype={"creative": str})
    c.to_csv(f"{sd}/control.csv", index=False)
    pd.read_csv(f"{d}/scores_treatment.csv").to_csv(f"{sd}/treatment.csv", index=False)
    c.assign(score=np.random.default_rng(0).normal(size=len(c))).to_csv(f"{sd}/random.csv", index=False)
    pd.DataFrame({"candidate": ["treatment", "random"], "control": ["control", "control"],
                  "online_lift_pct": [1.2, -0.8], "online_ci_lo": [0.3, -1.6], "online_ci_hi": [2.1, -0.1]}
                 ).to_csv(f"{d}/past_tests.csv", index=False)
    run("scripts/07_retrospective.py", "--pairs", f"{d}/out/pairs.csv.gz", "--tests", f"{d}/past_tests.csv",
        "--scores-dir", sd, "--out", f"{d}/retro", "--n-boot", "300")
    r = json.load(open(f"{d}/retro/retro.json"))
    assert r["evaluated_on"] == "randomized slice" and len(r["tests"]) == 2
    rnd = next(x for x in r["tests"] if x["candidate"] == "random")
    assert rnd["label_acc_diff"] < 0 and rnd["brace_verdict"].split(" (")[0] in ("loss", "tie", "insufficient data")   # a random model never "gains"
    assert set(r["summary"]) == {"label_acc", "hc_acc", "outcome_agree", "brace_verdict"}
    assert r["summary"]["label_acc"]["decided_online_tests"] == 2
    assert os.path.exists(f"{d}/retro/retro.md")
