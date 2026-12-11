"""BRACE label model: exact count likelihood + nonparametric prior (NPMLE).

READ THIS FIRST (background for porting)
----------------------------------------
Problem. Our pairwise labels say "creative A beats creative B" when A's observed CTR is higher. With a few clicks
per creative, that comparison is mostly noise: two images with the same true CTR still produce a "winner".
BRACE replaces the 0/1 label with a probability (the soft label) that A *truly* has the higher CTR.

Model, one pair at a time.
  - n_a, n_b = impressions, k_a, k_b = clicks, K = k_a + k_b = the pair's total clicks.
  - Clicks are approximately Poisson: k_c ~ Poisson(n_c * p_c), p_c = true CTR.
  - Conditional on K, the split of the K clicks between A and B is binomial:

        k_a | K, theta  ~  Binomial(K, sigmoid(theta + log(n_a / n_b)))

    where theta = log p_a - log p_b is the true log CTR ratio. log(n_a/n_b) is an "offset": if A got 3x the
    impressions, it is expected to get 3x the clicks even at equal CTR. Conditioning on K removes the shared
    ad-level CTR, so we never need to estimate it.
  - theta is unknown, so we put a prior G on it: "how different are two creatives of the same ad, typically?".
    G is NOT assumed Gaussian. It is a histogram on a fixed grid of theta values (weights w), fitted from all
    pairs by EM. This is the nonparametric maximum likelihood estimator (NPMLE, Kiefer & Wolfowitz 1956).
    Intuition: we learn from millions of pairs how big true differences usually are, then use that to judge
    each individual pair.
  - Soft label = posterior probability that A is truly better:
        sigma = P(theta > 0 | counts) + 0.5 * P(theta = 0 | counts).

Everything below is vectorized: inputs are 1-D numpy arrays over pairs, and intermediate matrices have shape
(pairs x grid points). Memory is pairs * grid_size * 8 bytes, which is why the posterior is chunked.

Functions
  loglik(ka, K, logr, grid)                    log Binomial(ka; K, sigmoid(grid + logr)), pairs x grid
  fit_npmle(ka, K, logr, ...)                  -> grid, w        (symmetric by default)
  posterior_sign(ka, K, logr, grid, w)         -> sigma (the soft label)
  label_probs(K, na, nb, grid)                 -> P(label says A), P(tie), P(label says B) at each grid point
  predicted_agreement(...)                     -> P(two independent halves give the same non-tied label)

Porting notes
  - Pure numpy/scipy, no state. Fitting G needs one machine (it uses a sample of <= 60k pairs per traffic level,
    see fit.py); APPLYING it (posterior_sign) is embarrassingly parallel over pairs, so in Spark/Presto you can
    broadcast (grid, w) and compute sigma per row with a UDF.
  - All counts must be floats (gammaln and logs). Pairs with K = 0 are allowed in posterior_sign (they return
    the prior mass above 0, i.e. 0.5 for the symmetric prior).
"""
import numpy as np
from scipy.special import expit, gammaln
from scipy.stats import binom


def loglik(ka, K, logr, grid):
    """Binomial log-likelihood of every pair at every grid value of theta.

    ka, K, logr: arrays of length n_pairs (logr = log(n_a / n_b), the impression offset).
    grid: array of length G (candidate theta values).
    Returns an (n_pairs x G) matrix: log P(k_a | K, theta = grid[j]).
    """
    eta = grid[None, :] + logr[:, None]             # logit of P(a click goes to A), per pair and grid point
    log_pi = -np.logaddexp(0.0, -eta)               # log sigmoid(eta), numerically stable
    log_1mpi = -np.logaddexp(0.0, eta)              # log (1 - sigmoid(eta))
    comb = gammaln(K + 1) - gammaln(ka + 1) - gammaln(K - ka + 1)   # log binomial coefficient
    return comb[:, None] + ka[:, None] * log_pi + (K - ka)[:, None] * log_1mpi


def symmetric_grid(lim, grid_size=301):
    """Grid on [-lim, lim], exactly symmetric about 0 and containing 0 exactly.
    Containing 0 matters: G can put mass on "no difference at all", which drives the 0.5 term of sigma."""
    half = np.linspace(0.0, lim, grid_size // 2 + 1)
    return np.r_[-half[:0:-1], half]


def default_grid(ka, K, logr, grid_size=301, lim=None):
    """Pick the grid range from the data: slightly wider than the 99.9th percentile of the empirical
    (smoothed) log CTR ratios, clipped to [1, 6]. A too-narrow grid would truncate real large differences;
    a too-wide grid only wastes grid points (the EM puts ~0 weight there)."""
    if lim is None:
        m = K > 0
        d = np.log((ka[m] + 0.5) / (K[m] - ka[m] + 0.5)) - logr[m]   # +0.5: avoid log(0) for 0-click sides
        lim = 1.1 * np.quantile(np.abs(d), 0.999) if m.any() else 3.0
        lim = float(np.clip(lim, 1.0, 6.0))
    return symmetric_grid(lim, grid_size)


def fit_npmle(ka, K, logr, grid=None, grid_size=301, iters=500, tol=1e-8, symmetric=True):
    """Fit the prior G (weights w on a grid) by EM. This is the only "training" in BRACE.

    EM step, in words: for each pair compute the posterior over grid points under the current w
    (likelihood x prior, normalized), then set the new w to the average posterior over pairs.
    Each step increases the marginal likelihood; we stop when the relative improvement < tol.

    Pairs with K = 0 carry no information about theta and are dropped.
    symmetric=True enforces G(theta) = G(-theta), because which creative we call "A" is arbitrary.
    It is implemented by adding every pair a second time with A and B swapped, and symmetrizing w each step.
    Use symmetric=False only for covariate-informed BRACE (covariate.py), where a judge score breaks the symmetry.

    Returns (grid, w) with w summing to 1.
    """
    ka, K, logr = (np.asarray(x, float) for x in (ka, K, logr))
    keep = K > 0
    ka, K, logr = ka[keep], K[keep], logr[keep]
    if grid is None:
        grid = default_grid(ka, K, logr, grid_size)
    if symmetric:  # reflect each pair: swap the roles of a and b
        ka, K, logr = np.r_[ka, K - ka], np.r_[K, K], np.r_[logr, -logr]
    LL = loglik(ka, K, logr, grid)
    LL -= LL.max(1, keepdims=True)   # per-row rescaling for numerical stability; cancels in the posterior
    L = np.exp(LL)                   # (pairs x grid) likelihood matrix, computed once
    w = np.full(len(grid), 1.0 / len(grid))   # start from a uniform prior
    prev = -np.inf
    for _ in range(iters):
        mix = L @ w                               # marginal likelihood of each pair under current w
        ll = np.log(mix).sum()                    # (up to the row constants) total log-likelihood
        w = w * (L / mix[:, None]).mean(0)        # EM update: average posterior over pairs
        if symmetric:
            w = 0.5 * (w + w[::-1])               # grid is symmetric, so reversing = reflecting theta
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    return grid, w / w.sum()


def marginal_loglik(ka, K, logr, grid, w):
    """Total log P(data) under prior (grid, w). Used to compare models (e.g. choose beta in covariate.py)."""
    LL = loglik(np.asarray(ka, float), np.asarray(K, float), np.asarray(logr, float), grid)
    m = LL.max(1, keepdims=True)
    return float((m[:, 0] + np.log(np.exp(LL - m) @ w)).sum())


def posterior_sign(ka, K, logr, grid, w, shift=None, chunk=50000):
    """The soft label: sigma = P(theta > 0 | counts) + 0.5 * P(theta = 0 | counts).

    With shift (covariate-informed BRACE): theta = shift + e, e ~ (grid, w), where shift = beta * s is a
    per-pair prior centre from a judge's score difference s. shift = None gives the plain counts-only label.

    How it reads: a pair with 1 click vs 0 clicks gets sigma close to 0.5 (the prior says most pairs are close,
    one click cannot overturn that); a pair with 300 vs 200 clicks at equal impressions gets sigma close to 1.
    Processed in chunks to bound memory (chunk x grid_size floats).
    """
    ka, K, logr = (np.asarray(x, float) for x in (ka, K, logr))
    shift = np.zeros(len(ka)) if shift is None else np.asarray(shift, float)
    out = np.empty(len(ka))
    for i in range(0, len(ka), chunk):
        s = slice(i, i + chunk)
        LL = loglik(ka[s], K[s], logr[s] + shift[s], grid)   # likelihood of e = theta - shift at each grid point
        LL -= LL.max(1, keepdims=True)
        P = np.exp(LL) * w[None, :]                          # likelihood x prior
        P /= P.sum(1, keepdims=True)                         # posterior over grid points, per pair
        th = shift[s][:, None] + grid[None, :]               # the theta each grid point corresponds to
        out[s] = (P * ((th > 0) + 0.5 * (np.abs(th) < 1e-12))).sum(1)
    return out


def label_probs(K, na, nb, grid):
    """For the model check: at each grid theta, the probability that the HARD label (higher observed CTR)
    says A, is a tie, or says B, for a pair with K total clicks and impressions na, nb.

    A's observed CTR is higher iff k_a / na > k_b / nb, i.e. k_a > t with t = K * na / (na + nb).
    A tie needs k_a == t exactly, which is only possible when t is an integer.
    """
    K, na, nb = (np.asarray(x, float) for x in (K, na, nb))
    pi = expit(grid[None, :] + np.log(na / nb)[:, None])   # P(a given click goes to A)
    t = (K * na / (na + nb))[:, None]                      # click count for A at which CTRs are equal
    ft = np.floor(t)
    is_int = np.isclose(t, np.round(t))
    Kc = K[:, None]
    p_le = binom.cdf(ft, Kc, pi)                           # P(k_a <= floor(t))
    p_a = 1.0 - p_le                                       # P(k_a > t): label says A
    p_tie = np.where(is_int, binom.pmf(np.round(t), Kc, pi), 0.0)
    p_b = np.clip(p_le - p_tie, 0.0, 1.0)                  # P(k_a < t): label says B
    return p_a, p_tie, p_b


def predicted_agreement(K1, na1, nb1, K2, na2, nb2, grid, w, chunk=20000):
    """The model check (split-half test). Given counts from two disjoint halves of the data (even days and
    odd days), predict the probability that the two halves' hard labels agree, conditional on both being
    non-tied (that is how agreement is observed). Averaging over theta ~ G: agreement = P(both say A) +
    P(both say B), since the two halves are independent given theta.

    If the fitted G is right, the mean predicted agreement matches the observed agreement rate. A large gap
    means the model is wrong for this data (e.g. strong day-to-day drift) and the ceiling should not be trusted.
    """
    out = np.empty(len(K1))
    for i in range(0, len(K1), chunk):
        s = slice(i, i + chunk)
        a1, t1, b1 = label_probs(K1[s], na1[s], nb1[s], grid)
        a2, t2, b2 = label_probs(K2[s], na2[s], nb2[s], grid)
        out[s] = ((a1 * a2 + b1 * b2) @ w) / np.maximum(((1 - t1) * (1 - t2)) @ w, 1e-300)
    return out
