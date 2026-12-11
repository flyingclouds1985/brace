"""Guide Part B, step 1: training labels for the treatment ranking model.

Writes train/val pair files with: ad, a, b, counts, tie, hard (0/1, the current recipe; drop ties and apply the
production filter yourself if that is what the control judge uses), soft (BRACE click-only soft label; keep all
pairs) and fold (0/1 by ad, for cross-fitting covariate-informed labels).

Optional covariate-informed labels: after training a judge on each fold's soft labels and scoring the OTHER
fold's creatives, pass the cross-fitted scores (CSV: creative, score) with --crossfit-scores to add soft_cov.
soft_cov is computed for TRAINING pairs only (paper Algorithm 2). Validation pairs keep the click-only label:
their soft_cov column is a copy of soft, so a run that trains on soft_cov is still selected and early-stopped
on click-only labels, and no model is graded by labels another model helped produce. Test pairs (script 03)
always use click-only labels.

Examples
  python scripts/02_export_training_labels.py --pairs out/pairs.csv.gz --out out/labels/
  python scripts/02_export_training_labels.py --pairs out/pairs.csv.gz --out out/labels/ --crossfit-scores out/crossfit_scores.csv
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brace import covariate as bc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crossfit-scores", default=None)
    ap.add_argument("--betas", default=None,
                    help="comma-separated beta grid for soft_cov (default 0,0.25,0.5,0.75,1,1.5,2,3); "
                         "extend it if the report says at_grid_top")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = pd.read_csv(a.pairs, dtype={"ad": str, "a": str, "b": str})
    P["fold"] = bc.cross_fit_folds(P)
    cols = ["ad", "a", "b", "n_a", "c_a", "n_b", "c_b", "tie", "hard", "soft", "fold"]
    info = {}
    if a.crossfit_scores:
        sc = pd.read_csv(a.crossfit_scores, dtype={"creative": str})
        tr = P[P.split == "train"].reset_index(drop=True)          # training pairs only (Algorithm 2)
        s = bc.score_difference(tr, sc)
        betas = [float(x) for x in a.betas.split(",")] if a.betas else bc.BETAS
        tr, info = bc.covariate_labels(tr, s, betas=betas)
        P = P.merge(tr[["ad", "a", "b", "soft_cov"]], on=["ad", "a", "b"], how="left")
        val = P.split == "val"
        P.loc[val, "soft_cov"] = P.loc[val, "soft"]                 # validation keeps the click-only label
        info["soft_cov_pairs"] = {"train": int((P.split == "train").sum()), "val": "copy of soft (click-only)"}
        cols.append("soft_cov")
        print(json.dumps(info, indent=1))
        if info["at_grid_top"]:
            print("note: beta is at the top of the grid; rerun with a wider --betas, e.g. 0,0.5,1,2,3,4,6")
    for split in ("train", "val"):
        P.loc[P.split == split, cols].to_csv(os.path.join(a.out, f"{split}_pairs.csv.gz"), index=False)
        print(split, int((P.split == split).sum()), "pairs")
    json.dump(info, open(os.path.join(a.out, "covariate_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
