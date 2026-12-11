"""Guide Part C, step 1: retrospective on past launch candidates (the paper's Section 7 gate result, Table E).

For ranking-model candidates that already had an online A/B test, compare what plain label accuracy and the
noise-aware metrics would have said offline with what happened online, and list the launch decisions the BRACE
rule would have changed. Needs no launch.

Inputs
  --pairs     out/pairs.csv.gz from 01 (run 01 with --source-col so evaluation uses the randomized slice)
  --tests     CSV, one row per past online test: candidate, control, online_lift_pct, online_ci_lo, online_ci_hi
              (relative CTR lift of candidate over control, in %, with its 95% CI from the experiment platform)
  --scores-dir  folder with <model name>.csv (columns creative, score) for every candidate and control,
              scored on all creatives of the test ads. Old models must not have been trained on these ads'
              label period (models trained before the log window are fine).

Outputs in --out: retro.json and retro.md (Table E: one row per test, plus how often each metric agreed with
the online result).

Example
  python scripts/07_retrospective.py --pairs out/pairs.csv.gz --tests past_tests.csv --scores-dir past_scores/ \
      --out out/retro/
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import evaluate as be, retro  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-on", choices=["auto", "slice", "all"], default="auto")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--min-pairs", type=int, default=200, help="fewest HC / outcome pairs for a verdict")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P, on_slice = be.load_test_pairs(a.pairs, a.split, a.eval_on)
    tests = pd.read_csv(a.tests, dtype={"candidate": str, "control": str})
    need = {"candidate", "control", "online_lift_pct", "online_ci_lo", "online_ci_hi"}
    if not need <= set(tests.columns):
        sys.exit(f"--tests needs columns {sorted(need)}")
    names = set(tests.candidate) | set(tests.control)
    scores = {n: pd.read_csv(os.path.join(a.scores_dir, f"{n}.csv"), dtype={"creative": str})[["creative", "score"]]
              for n in names}
    res = retro.retrospective(P, tests, scores, n_boot=a.n_boot, min_pairs=a.min_pairs)
    res["evaluated_on"] = "randomized slice" if on_slice else "all traffic"
    res["test_pairs"] = int(len(P))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "retro.json"), "w"), indent=1)
    md = retro.to_markdown(res)
    open(os.path.join(a.out, "retro.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
