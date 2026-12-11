"""Training losses for a pairwise creative judge (PyTorch). The judge scores each creative; a pair's logit is
score_a - score_b. Only the training target changes between the control and treatment judges.

  hard_label_loss(logit, hard)            current recipe: BCE on 0/1 labels (ties dropped upstream)
  soft_label_loss(logit, soft)            BRACE: BCE on soft labels sigma (keep all pairs, ties included)
  count_likelihood_loss(logit, ...)       baseline: binomial likelihood of the click split (Bradley-Terry on clicks)

Drop-in example (inside your training step):
    logit = model(x_a) - model(x_b)                       # shape [batch]
    loss = soft_label_loss(logit, batch["soft"])           # instead of hard_label_loss(logit, batch["hard"])
Everything else (architecture, optimizer, schedule, early stopping) should stay identical across arms.
Select checkpoints on the SAME criterion for all arms: soft agreement on all validation pairs (mean of soft when the
model picks A, 1 - soft when it picks B, with click-only validation labels), as in the paper's full-data runs; report
accuracy on high-confidence validation pairs as a second rule. Do not early-stop on each arm's own validation loss:
it stops content-informed labels early for being sharper than the click-only validation labels.

Porting notes
  - BCE with a soft target in [0, 1] is supported natively by most trainers (PyTorch's
    binary_cross_entropy_with_logits, TF's sigmoid_cross_entropy_with_logits): in Meta's trainer this is usually
    a config change of the label column, not new code.
  - Keep ALL pairs for the soft arm, including ties and 0-click pairs (their soft label is ~0.5 and they
    contribute little gradient). Dropping them is allowed but then do it in both arms.
  - The minimum of soft_label_loss is NOT 0 (it is the entropy of the soft labels), so loss curves of the two
    arms are not comparable; compare validation metrics instead.
"""
import torch
import torch.nn.functional as F


def hard_label_loss(logit, hard, weight=None):
    return F.binary_cross_entropy_with_logits(logit, hard.float(), weight=weight)


def soft_label_loss(logit, soft, weight=None):
    return F.binary_cross_entropy_with_logits(logit, soft.float(), weight=weight)


def count_likelihood_loss(logit, c_a, c_b, n_a, n_b):
    """Negative binomial log-likelihood of A's share of the pair's clicks, with the impression offset."""
    eta = logit + torch.log(n_a.float() / n_b.float())
    return -(c_a.float() * F.logsigmoid(eta) + c_b.float() * F.logsigmoid(-eta)).sum() / \
        torch.clamp((c_a + c_b).float().sum(), min=1.0)
