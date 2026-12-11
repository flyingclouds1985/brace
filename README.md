# brace_prod: BRACE on production creative logs

Version 0.4.0 (Dec 10, 2026). Changes since 0.3: script 06 reports the lift by traffic tercile and on the ads
where the selector and the model alone disagree (the A/B's exposed impressions and target); 05 and 04 treat CTR on
exposed impressions as the primary metric; checkpoint selection by soft agreement (`losses.py`); `02 --betas`;
content-informed labels only on training pairs; docs follow the guide's new Parts B (December) and D (January).

Code for the production section (Section 7) of the BRACE paper (KDD 2027, Applied Data Science track). It does
five things on Meta ads creative logs:

1. **Measure label noise.** How often would a *perfect* ranking model disagree with our pairwise CTR labels? (the *noise ceiling*)
2. **Make better labels.** Replace 0/1 "A beat B" labels with *soft labels*: the probability that A truly has the higher CTR.
3. **Evaluate ranking models honestly.** Metrics that are not capped by label noise, and paired comparisons with
   confidence intervals and the paper's decision rule (better on both primary metrics by 2 SE).
4. **Replay and test the BRACE selector**, the ranking model's score as a prior that each creative's clicks
   update, offline and then, from January, in the online pretest, A/A and A/B test.
5. **Check past launches**: would noise-aware evaluation have predicted past A/B results better, and which
   launch decisions would it have changed?

**Naming.** The paper and the guide say *ranking model*, *creative*, *BRACE selector* and *selection lift*. The
code was written earlier and keeps *judge*, *image*, *picker* and *pick lift* in flags (`--judge`), file names
(`03_evaluate_judges.py`, `06_picker_replay.py`, `picker.md`) and output keys (`pick_lift_pct`). They mean the same.

The step-by-step experiment plan (what to run, in what order, what to send back) is in the shared guide doc.
This README explains the code: what it computes, why, and how to port it into our pipelines.

---

## 1. Background in five minutes

**Pairwise labels.** Our creative judge is trained on pairs of images of the same ad. The label says "A wins"
if A's observed CTR is higher than B's over some window. Pairing within an ad cancels most confounders
(audience, placement, budget), which is why the industry uses it.

**The problem.** Most creatives get few clicks. Two images with *identical* true CTR still produce a "winner"
half the time. On the public CreativeRanking data, a perfect judge would agree with only about 64% of the
labels. So a judge at 60% label accuracy may already be near-perfect, and "+0.5 points label accuracy" can be
noise. Common filters (at least 100 or 1,000 impressions per image) throw away most pairs and still leave
labels far from clean.

**The label model (BRACE).** For one pair with impressions `n_a, n_b` and clicks `k_a, k_b`, and `K = k_a + k_b`:

```
k_a | K  ~  Binomial(K, sigmoid(theta + log(n_a / n_b)))
```

where `theta = log CTR_a − log CTR_b` is the true difference. Conditioning on `K` removes the ad's overall CTR,
so it never needs estimating. `log(n_a/n_b)` is an offset: an image with 3x the impressions gets 3x the clicks
at equal CTR. The prior `G` of `theta` ("how different are two images of the same ad, typically?") is learned
from all pairs as a histogram on a grid, fitted by EM. This is the nonparametric MLE, with no Gaussian
assumption. It is fitted separately for 5 traffic levels (min impressions of the pair: <50, 50–99, 100–299,
300–999, ≥1000).

**The three tools.**

| tool | definition | use |
|---|---|---|
| soft label `sigma` | P(theta > 0 \| pair's clicks) + ½ P(theta = 0) | training target instead of 0/1 |
| noise ceiling `C` | mean over non-tied pairs of `sigma` if label = A, `1 − sigma` if label = B | best possible label accuracy; report judges as % of it |
| high-confidence (HC) set | pairs with `sigma > 0.95` or `< 0.05` | test set whose labels are almost surely right, so accuracy there ≈ true accuracy |

**The model check.** We cannot see the truth, but we can test the model. Build labels separately from even
and odd days of the same window. The fitted `G` predicts how often the two labels should agree; compare that
with how often they actually agree. On public data the gap is under 0.5 points. Always report this check: it is
what makes the ceiling credible.

**Label period vs outcome period.** Labels use the first 2/3 of each ad's days. The last 1/3 (the *outcome
period*) is "the future" that no label or judge has seen. A truly better judge agrees more often with
outcome-period winners and picks images with higher outcome-period CTR. This is our offline proxy for online
impact.

---

## 2. Install and test

```bash
pip install -r requirements.txt          # numpy, pandas, scipy (+ pyarrow for Parquet, pytest for tests)
python -m pytest tests -q                # 10 tests, ~3 min
```

The tests generate synthetic logs with a **known** true CTR for every image. They check that the estimated
ceiling matches the true one within 1.5 points (on the default synthetic data: 60.8% estimated vs 60.7% true),
that HC labels are ≥95% correct, that the split-half prediction matches observation, that the EM recovers a
known prior, that the A/B confidence intervals have ~95% coverage in A/A simulations, that matched-day counts
and the picker's limits (judge alone, raw CTR) behave as specified, and that the adaptive-delivery pipeline
(slice split-half, cross-source check, slice evaluation, picker replay) runs end to end, and that the 2-SE
verdict and the retrospective (script 07) produce their outputs.

Try the full pipeline on synthetic data first:

```bash
python scripts/make_synthetic_logs.py --out synth/
python scripts/01_ceiling_report.py --logs synth/creative_daily.csv --out synth/out/
python scripts/03_evaluate_judges.py --pairs synth/out/pairs.csv.gz --logs synth/creative_daily.csv \
    --judge control=synth/scores_control.csv --judge treatment=synth/scores_treatment.csv --out synth/out/eval.json
python scripts/04_ab_power.py --units synth/hist_units.csv --target-lift 1
python scripts/05_ab_analyze.py --results synth/ab_units.csv --value-col revenue
```

And the production setting (adaptive delivery with a randomized exploration slice, and the picker replay):

```bash
python scripts/make_synthetic_logs.py --out synth_a/ --ads 6000 --days 28 --adaptive
python scripts/01_ceiling_report.py --logs synth_a/creative_daily.csv --out synth_a/out/ --source-col source
python scripts/03_evaluate_judges.py --pairs synth_a/out/pairs.csv.gz --logs synth_a/creative_daily.csv --source-col source \
    --judge control=synth_a/scores_control.csv --judge treatment=synth_a/scores_treatment.csv --out synth_a/out/eval.json
python scripts/06_picker_replay.py --logs synth_a/creative_daily.csv --source-col source \
    --judge synth_a/scores_control.csv --judge2 synth_a/scores_retrained.csv --out synth_a/picker/
```

---

## 3. Inputs

**Daily creative logs** (`--logs`, CSV or Parquet): one row per ad × creative × day.

| column (default) | meaning | notes |
|---|---|---|
| `ad_id` | the unit within which creatives compete | use whatever the current labels pair within: ad, ad set, asset group |
| `creative_id` | the image / creative variant | |
| `date` | day | any parseable date |
| `impressions` | impressions of that creative that day | same impression definition as the label pipeline |
| `clicks` | clicks | same click definition and attribution window as the label pipeline |
| *(optional)* source | marks rows from the randomized exploration slice | pass `--source-col <name>` and, if needed, `--slice-value <value>`; one row per ad × creative × day × source |

Rename with `--ad-col --creative-col --day-col --impr-col --click-col`. Pull the population the current label
pipeline starts from, *before* its minimum-impressions filter (01 applies and reports that filter itself, via
`--prod-min-impr`). Use 14 days minimum, ideally 21–30.

**Judge scores** (03, and 02 with `--crossfit-scores`): CSV `creative,score`, one row per creative, higher =
more clicks expected. Any judge: production, retrained, or a baseline.

**Unit tables for the online test** (04, 05): one row per *randomization unit* (whatever the experiment
platform randomizes on) with summed `impressions`, `clicks`, optionally `revenue`; for 05 also `arm` with
values `control` / `treatment`. Make one table over exposed impressions (the ads where the two rules pick
different creatives, marked by the exposure tag in both arms; the primary analysis) and one over all impressions.

---

## 4. The scripts

| step | script | input → output | guide part |
|---|---|---|---|
| 1 | `01_ceiling_report.py` | daily logs → `report.md`, `report.json`, `pairs.csv.gz` | A steps 4–8: ceiling report |
| 2 | `02_export_training_labels.py` | pairs → `train_pairs.csv.gz`, `val_pairs.csv.gz` with `hard`, `soft`, `fold`; with `--crossfit-scores`, also `soft_cov` (training pairs only) | B step 1: training labels for S and S+I |
| 3 | `03_evaluate_judges.py` | pairs + ranking-model scores → `eval.json` (metrics, paired differences with SE and CI, `verdict`) | B step 2: offline comparison; C: review metrics |
| 4 | `04_ab_power.py` | A/A (or pretest) unit table of exposed impressions → MDE table, units needed | D step 4: size the A/B |
| 5 | `05_ab_analyze.py` | experiment unit table → lift, CI, SRM | D steps 3, 4 and 6: pretest and A/A checks, A/B result |
| 6 | `06_picker_replay.py` | daily logs + ranking-model scores → `picker.md`, `picker.json` (lift, β, m, by traffic tercile, disagreeing ads, stability) | D step 2: selector replay, GO/NO-GO, A/B target |
| 7 | `07_retrospective.py` | pairs + past tests (online lift and CI) + each model's scores → `retro.md`, `retro.json` (Table E) | C step 1: retrospective |
| – | `make_synthetic_logs.py` | → synthetic versions of all inputs | testing |

Every script has a docstring with an example command; run it with `--help` for all options.

### What `01_ceiling_report.py` does, step by step

1. Loads logs, splits ads into train/val/test (stable hash of ad ID: 70/10/20), and splits each ad's active
   days into label period (first 2/3) and outcome period (last 1/3).
2. Builds every within-ad pair from label-period totals, with random A/B orientation.
3. Attaches outcome-period counts (`out_*`) and even/odd-day label-period counts (`h0_*`, `h1_*`) to each pair.
4. Fits `G` per traffic level on up to 60k pairs each, then computes `soft` for all pairs.
5. Writes the report: data summary, ceiling (all and test pairs), ceiling by clicks, filter table (including
   the production recipe), split-half check, HC test set size and its ceiling `C_S`, and the sd of `G` per level.

With `--source-col` (adaptive delivery, paper Section 4) it also: counts each pair's clicks only over days on which
both images served (`--matched-days`), sets traffic levels by the ad's total impressions (`--level-by ad_total`),
fits `G` per impression-ratio bin as well (`--ratio-bins`), fits a second, standard BRACE on the slice counts alone
(the evaluation labels), and runs the **cross-source check**: labels from adaptive-only clicks vs labels from the
slice, observed vs predicted agreement. The report then has two label sections; the slice one is the paper's.

Runtime on one machine: about 15 s for 20k pairs, roughly 10–20 min for 1M pairs. Memory scales with pairs × 301
grid points. Posteriors are chunked.

### Output columns of `pairs.csv.gz`

| column | meaning |
|---|---|
| `ad, a, b` | ad and the two creative IDs (random orientation) |
| `n_a, c_a, n_b, c_b` | label-period impressions and clicks |
| `split` | train / val / test (by ad) |
| `out_n_a, out_c_a, out_n_b, out_c_b` | outcome-period counts (0 if the creative did not serve) |
| `h0_*`, `h1_*` | label-period counts on even / odd days (for the model check) |
| `tie` | observed CTRs exactly equal (incl. 0 vs 0 clicks) |
| `hard` | 1 if A's observed CTR is higher: the current label |
| `soft` | BRACE soft label |
| `level`, `group` | traffic level 0–4; fit group (level, or 10 × level + ratio bin) |
| `ad_impr` | the ad's total label-period impressions |
| `s_*`, `s_out_*`, `s_h0_*`, `s_h1_*` | adaptive mode: the same windows from randomized-slice traffic only |
| `x_*` | adaptive mode: label-period counts from adaptive traffic only (cross-source check) |
| `tie_slice, hard_slice, soft_slice, level_slice` | adaptive mode: labels from the slice (used by 03 for evaluation) |

### Reading the report

- **Ceiling well below 100%** (60–70% expected): this is the headline. It means label accuracy differences
  between judges are compressed, and unfiltered accuracy should be reported as % of ceiling.
- **Split-half: observed ≈ predicted** (within ~1 point): the model fits our data. A gap above ~2 points
  means stop and investigate: strong day-to-day drift, a mismatched click definition, or the wrong pairing unit.
- **Filter table:** the production filter keeps X% of pairs and its ceiling is still Y% < 100%. This is a
  concrete, Meta-specific motivation for the paper.
- **HC test set:** you want at least ~2,000 test pairs for useful CIs. If there are fewer, pull more days.
- **Adaptive mode: read the slice section first.** Its split-half check is the model check. The cross-source
  check (all pairs) should also match within ~2 points; a larger shortfall means adaptive clicks are biased, so
  train on slice labels. The all-traffic split-half check can miss by 1–3 points under adaptive delivery because
  the served image tends to be the better one; that alone is not a reason to stop.

### The 2-SE verdict (`03_evaluate_judges.py`)

Each paired comparison in `eval.json` (`paired_vs_<first model>`) gives, for `label_acc`, `hc_acc` and
`outcome_agree`, the difference in points, a 95% ad-bootstrap CI and the bootstrap standard error, plus a
`verdict`: `gain` if the model beats the reference on **both** `hc_acc` and `outcome_agree` by at least 2 SE (the
paper's rule for claiming a gain), `loss` if it is worse on either by 2 SE, else `tie`. Label accuracy is
reported but does not enter the verdict, because it is capped by label noise.

### The retrospective (`07_retrospective.py`, guide Part C step 1)

Input `--tests`: one row per past online test with `candidate`, `control`, `online_lift_pct`, `online_ci_lo`,
`online_ci_hi`; `--scores-dir`: `<model>.csv` (creative, score) for every candidate and control, scored on the
creatives of the test ads. For each test it computes the paired offline differences on the slice test pairs and
the verdict, and compares each metric's call (ship if the difference is above 0; for the verdict, ship on
`gain`, no call on `tie`) with the online result (win or loss if the online CI excludes 0). `retro.md` is Table E:
per-test rows, each metric's agreement with the online results, and the decisions the verdict would have
changed. Score only models that were not trained on these ads' label period (models trained before the log
window are fine).

### The picker replay (`06_picker_replay.py`, guide Part D step 2)

Per test ad, the picker's score for each image is `(clicks + m · ad CTR · w) / (impressions + m)`, with `w` set by
the judge's score and `β` (paper Section 3.4). β and m are chosen on one half of the ads and applied to the
other. Truth is each image's outcome-period CTR on the randomized slice. The report gives pick lift for the
judge alone (today's rule), observed CTR (raw and smoothed) and the picker, the differences with ad-bootstrap
CIs, a GO/NO-GO line (GO = picker minus judge alone has a CI above 0), the chosen β and m (β > 0 in both folds
= the judge still carries signal), the setting to deploy, the lift by traffic tercile, the share of ads where the
picker and the judge alone disagree with the relative CTR lift on them (the A/B's exposed impressions and its target
lift), and, with `--judge2`, how many picks flip across a judge retrain. Give the judge's scores on a log scale (its
logit, or log of a predicted CTR), and keep `--count-source all` so the replay uses the counts the online selector uses.

---

## 5. Porting into Meta's pipelines

The package is deliberately small and stateless, so each piece maps onto existing infrastructure.

| piece | local implementation | production equivalent |
|---|---|---|
| daily logs | CSV/Parquet | one Presto/Spark query over the ads delivery tables, grouped by ad, creative, day |
| pairs, splits, periods (`pairs.py`) | pandas group-by + self-join | SQL: a self-join on ad ID with `a < b`; split = hash(ad) mod 100 |
| fit G (`model.fit_npmle`) | numpy EM on ≤60k pairs per level | keep as is: a few minutes on one worker; output is 5 × 301 numbers |
| soft labels (`model.posterior_sign`) | numpy, chunked | row-wise UDF with the broadcast grid and weights; or keep in Python on a sample |
| training with soft labels (`losses.py`) | PyTorch BCE | usually a config change: point the label column to `soft`; BCE accepts soft targets |
| evaluation (`evaluate.py`) | pandas | offline eval job on the held-out test ads; or export scores and run the script |
| A/B (`abtest.py`) | delta method | the experimentation platform's own analysis; use this to plan and to cross-check |

Things that must stay the same when porting:

- **Pairs are within one ad, and both sides use the same time window.** The model relies on this.
- **Split by ad, never by pair.** Otherwise the same image is in train and test. If the production judge
  already has a train/test split, reuse it (overwrite the `split` column) so that test ads are unseen by both judges.
- **Random A/B orientation**, or at least orientation that does not depend on the outcome.
- **Fit G per traffic level** (or check that one pooled G gives the same ceiling ±0.5 point).
- **Same training recipe for every arm** except the label: same architecture, data window, steps, and checkpoint
  selection criterion (soft agreement on all validation pairs; see `losses.py`). The control is V0's recipe
  retrained on the same window with hard labels, not the deployed V0 checkpoint. Otherwise the comparison
  measures the recipe or the data, not the labels.
- **The treatment arm keeps all pairs** (soft labels down-weight noisy pairs automatically). The control keeps
  the production filter.

Things that are safe to change: the grid size (301 points is plenty), `fit_n` (30k–100k gives the same answer),
traffic-level cut points (adapt them to our traffic distribution, but report them), and the 2/3 label fraction.

---

## 6. Library reference (`brace/`)

| module | key functions |
|---|---|
| `pairs.py` | `load_logs`, `assign_split`, `time_split`, `aggregate`, `halves`, `build_pairs`, `attach_counts`, `window_counts`, `ad_impressions` |
| `model.py` | `loglik`, `fit_npmle`, `posterior_sign`, `label_probs`, `predicted_agreement`, `marginal_loglik` |
| `fit.py` | `fit_brace`, `fit_on`, `ceiling`, `hc_mask`, `ceiling_by_min_clicks`, `split_half_check`, `cross_source_check`, `filter_table`, `default_filters` |
| `evaluate.py` | `load_test_pairs`, `judge_metrics`, `compare`, `verdict`, `estimated_true_accuracy` |
| `abtest.py` | `power_mde`, `units_for_mde`, `analyze`, `srm_check`, `bootstrap_lift` |
| `covariate.py` | `cross_fit_folds`, `score_difference`, `select_beta`, `covariate_labels` (content-informed labels for S+I, paper §3.3) |
| `picker.py` | `creative_table`, `scores`, `replay`, `stability` (the BRACE selector, paper §3.4) |
| `retro.py` | `retrospective`, `to_markdown` (Table E: offline metrics vs past online results) |
| `losses.py` | `hard_label_loss`, `soft_label_loss`, `count_likelihood_loss` (PyTorch; import separately) |

Every module starts with a docstring explaining the idea and porting notes, and every function documents its
inputs, outputs and why it is done that way. Suggested reading order: `pairs.py` → `model.py` → `fit.py` →
`evaluate.py` → `abtest.py`.

---

## 7. Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| `clicks > impressions` error | click attribution window longer than the impression window, or a join fan-out | align definitions; check for duplicate rows |
| split-half observed ≪ predicted | strong drift across days, or pairs across different placements/audiences | narrow the pairing unit (e.g. ad × placement); use a shorter window |
| ceiling > 90% | data already heavily filtered, or a very high-traffic slice | pull the population *before* the production filter |
| very few HC test pairs | short window or low traffic | pull more days, or report HC on train+val+test with the judge trained on another split |
| `creatives have no score` | the judge did not score every test creative | score all creatives of test ads, or filter pairs to scored creatives in both arms |
| memory error in `fit_brace` | very many pairs | lower `fit_n`, or compute `soft` in chunks/partitions (posterior is per row) |
| `at_grid_top` true in `covariate_info.json` | judge very informative, or very few clicks | rerun 02 with a wider grid: `--betas 0,0.25,0.5,1,1.5,2,3,4,6` |
| cross-source check: observed ≪ predicted | adaptive clicks biased (serving reacts to clicks, time effects) | train on slice labels only (run 01 on slice rows), or narrow the window |
| picker β differs a lot between folds | few ads or a noisy truth (small slice) | pull more days; report both folds' values |

---

## 8. Data handling

- `report.md`, `report.json`, `eval.json`, `picker.md`, `picker.json` and `ab_result.json` hold **aggregates only** (rates, counts, CIs). These
  are what goes into the paper, after the usual internal review.
- `pairs.csv.gz` and the label files hold ad and creative IDs and click counts. Keep them in approved internal
  storage; do not copy them to personal machines or outside Meta.
- In the paper, report relative numbers (lifts, % of ceiling, accuracies). Absolute CTRs, revenue and traffic
  volumes need explicit approval.
