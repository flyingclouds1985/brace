"""Retrospective on past launch candidates (guide Part C step 1; the paper's Section 7 gate result, Table E).

Question: for ranking-model candidates that already went through an online A/B test, would noise-aware offline
evaluation have predicted the online result better than plain label accuracy, and would it have changed any
launch decision?

Input
  tests      one row per past online test: candidate, control (the model it was tested against), the online
             relative CTR lift in % and its 95% CI (online_lift_pct, online_ci_lo, online_ci_hi).
  scores     {model name: DataFrame[creative, score]} for every candidate and control, scored on the creatives
             of the current test pairs.
  P          test pairs from scripts/01_ceiling_report.py (slice columns swapped in by the caller if needed).

For each test, compare(P, control, candidate) gives the offline differences with SEs. The online result is
"win" if its CI is above 0, "loss" if below, else "neutral". Each offline metric then makes a call:
  label_acc        the usual rule: ship if the label-accuracy difference is above 0
  hc_acc, outcome_agree   ship if the difference is above 0 (point estimate)
  brace_verdict    the paper's rule: "gain" (better on both hc_acc and outcome_agree by 2 SE) = ship,
                   "loss" = do not ship, "tie" = no call
Agreement = share of decided online tests (win or loss) where a metric's call matches the online result; a "no
call" counts as neither right nor wrong and is reported separately. A decision "changes" when the BRACE verdict makes a
call (gain or loss) that contradicts the label-accuracy call; a tie or "insufficient data" changes nothing.

Caveat: scoring old models on today's test pairs assumes none of them was trained on these ads' label period.
Models trained before the log window satisfy this; drop any that do not.
"""
import numpy as np
import pandas as pd
from .evaluate import compare


def _online(r):
    if r.online_ci_lo > 0:
        return "win"
    if r.online_ci_hi < 0:
        return "loss"
    return "neutral"


def retrospective(P, tests, scores, n_boot=2000, min_pairs=200):
    rows = []
    for r in tests.itertuples(index=False):
        c = compare(P, scores[r.control], scores[r.candidate], n_boot=n_boot, min_pairs=min_pairs)
        row = {"candidate": r.candidate, "control": r.control, "online_lift_pct": float(r.online_lift_pct),
               "online_ci95_pct": [float(r.online_ci_lo), float(r.online_ci_hi)], "online": _online(r)}
        for k in ("label_acc", "hc_acc", "outcome_agree"):
            if k in c:
                row[f"{k}_diff"] = c[k]["diff_points"]
                row[f"{k}_se"] = c[k]["se_points"]
                row[f"{k}_pairs"] = c[k]["pairs"]
        row["brace_verdict"] = c["verdict"]
        calls = {k: ("ship" if row.get(f"{k}_diff", np.nan) > 0 else "no") for k in ("label_acc", "hc_acc", "outcome_agree")
                 if f"{k}_diff" in row}
        v = c["verdict"]
        calls["brace_verdict"] = "ship" if v == "gain" else ("no" if v == "loss" else "no call")
        row["calls"] = calls
        # changed = the verdict makes a call (gain or loss) that contradicts the label-accuracy call;
        # a tie or insufficient data makes no call, so it changes nothing
        row["decision_changed"] = calls["brace_verdict"] != "no call" and calls["brace_verdict"] != calls["label_acc"]
        rows.append(row)
    summary = {}
    decided = [x for x in rows if x["online"] in ("win", "loss")]
    for k in ("label_acc", "hc_acc", "outcome_agree", "brace_verdict"):
        made = [x for x in decided if x["calls"].get(k) in ("ship", "no")]
        right = sum((x["calls"][k] == "ship") == (x["online"] == "win") for x in made)
        summary[k] = {"decided_online_tests": len(decided), "calls_made": len(made),
                      "agree_with_online": right, "agreement": right / len(made) if made else None}
    # rank agreement over all tests: does a larger offline difference go with a larger online lift?
    ol = np.array([x["online_lift_pct"] for x in rows])
    for k in ("label_acc", "hc_acc", "outcome_agree"):
        d = np.array([x.get(f"{k}_diff", np.nan) for x in rows])
        ok = ~np.isnan(d)
        summary[k]["spearman_with_online_lift"] = (float(pd.Series(d[ok]).corr(pd.Series(ol[ok]), method="spearman"))
                                                   if ok.sum() >= 3 else None)
    return {"tests": rows, "summary": summary,
            "decisions_changed": [x["candidate"] for x in rows if x["decision_changed"]]}


def to_markdown(res):
    L = ["# Retrospective on past launch candidates (Table E)", "",
         "Offline differences are candidate minus its control, in points (± SE), on the same test pairs.", "",
         "| Candidate | Control | Online lift % (95% CI) | Online | Label acc | HC acc | Outcome agree | BRACE verdict | Decision changed |",
         "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, k: (f"{x[k + '_diff']:+.2f} ± {x[k + '_se']:.2f}" if k + "_diff" in x else "n/a")
    for x in res["tests"]:
        lo, hi = x["online_ci95_pct"]
        L.append(f"| {x['candidate']} | {x['control']} | {x['online_lift_pct']:+.2f} ({lo:+.2f}, {hi:+.2f}) | {x['online']} | "
                 f"{f(x, 'label_acc')} | {f(x, 'hc_acc')} | {f(x, 'outcome_agree')} | {x['brace_verdict']} | "
                 f"{'yes' if x['decision_changed'] else ''} |")
    L += ["", "| Metric | Calls on decided tests | Agree with online | Agreement | Spearman with online lift |", "|---|---|---|---|---|"]
    for k, s in res["summary"].items():
        ag = "n/a" if s["agreement"] is None else f"{100 * s['agreement']:.0f}%"
        sp = s.get("spearman_with_online_lift")
        L.append(f"| {k} | {s['calls_made']} of {s['decided_online_tests']} | {s['agree_with_online']} | {ag} | "
                 f"{'' if sp is None else f'{sp:.2f}'} |")
    L += ["", f"Decisions that noise-aware evaluation would have changed: {', '.join(res['decisions_changed']) or 'none'}."]
    return "\n".join(L) + "\n"
