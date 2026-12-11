"""BRACE (Bayesian Reliability for Ad Click Evidence) for production creative logs.

Module map (read in this order if you are new to the code):
  pairs.py      daily logs -> within-ad pairs, train/val/test split by ad, label vs outcome period
  model.py      the statistics: binomial likelihood of the click split, prior G fitted by EM, soft label
  fit.py        fit G per traffic level; soft labels, noise ceiling, high-confidence set, split-half model check
  evaluate.py   noise-aware judge metrics and paired comparison of two judges
  abtest.py     power / MDE and analysis of the online test (ratio metrics, delta method, SRM)
  covariate.py  optional: covariate-informed soft labels from a cross-fitted judge score
  picker.py     the BRACE selector ("picker" in the code: the ranking model as the clicks' prior): replay, beta/m, stability
  retro.py      retrospective on past launch candidates: offline metrics vs their online A/B results
  losses.py     PyTorch losses for the judge trainer (hard vs soft); imported separately (needs torch)

Naming: the paper and guide say ranking model, creative, BRACE selector and selection lift; the code keeps the
older names judge, image, picker and pick lift (flags, file names, output keys).

The scripts/ folder chains these into the steps of the guide (01-07); start with scripts/01_ceiling_report.py.
"""
from . import model, pairs, fit, covariate, evaluate, abtest, picker, retro  # noqa: F401
__version__ = "0.4.0"
