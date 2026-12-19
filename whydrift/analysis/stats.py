"""Bootstrap statistics for the hypothesis tests. Owner: Sami.

DECISIONS.md section 5: 95% percentile bootstrap over seeds, 10,000 resamples,
fixed RNG seed. Every function resamples SEEDS (axis 0 of each array), never
individual ICs or checkpoints: seeds are the independent replicates.

- independent arms: each arm's seeds are resampled on their own (different
  configurations are separate trainings).
- paired arms: one draw of seed indices is shared by all arms (used where the
  rule says "paired by seed").
- clustered correlation: rows are grouped by seed; a resample takes whole seeds,
  with every configuration's row for that seed.
"""

import numpy as np
from scipy.stats import rankdata

N_BOOT = 10_000
BOOT_SEED = 0
ALPHA = 0.05


def _ci(dist, alpha=ALPHA):
    dist = np.asarray(dist, dtype=float)
    lo, hi = np.nanpercentile(dist, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap(stat, arms, paired=False, n=N_BOOT, seed=BOOT_SEED, alpha=ALPHA):
    """stat(*arms) -> float, each arm an array with seeds on axis 0.

    Returns (estimate, lo, hi): the statistic on the data, and the percentile CI.
    """
    arms = [np.asarray(a, dtype=float) for a in arms]
    rng = np.random.default_rng(seed)
    est = float(stat(*arms))
    if paired:
        m = len(arms[0])
        if any(len(a) != m for a in arms):
            raise ValueError("paired arms need the same number of seeds")
        idx = rng.integers(0, m, size=(n, m))
        dist = [stat(*[a[i] for a in arms]) for i in idx]
    else:
        idxs = [rng.integers(0, len(a), size=(n, len(a))) for a in arms]
        dist = [stat(*[a[ix[k]] for a, ix in zip(arms, idxs)]) for k in range(n)]
    return (est, *_ci(dist, alpha))


def bootstrap_ci(values, stat=np.mean, **kw):
    """CI of one arm's statistic over seeds."""
    return bootstrap(lambda a: stat(a), [values], **kw)


def paired_bootstrap(a, b, stat=np.mean, **kw):
    """CI of stat(a - b), resampling seeds jointly."""
    return bootstrap(lambda x, y: stat(x - y), [a, b], paired=True, **kw)


def spearman(x, y) -> float:
    """Spearman rho with average ranks for ties; +inf counts as the largest value. NaN if undefined."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _seed_blocks(seed_of_row):
    """Row indices grouped by seed, in sorted seed order."""
    seeds = np.unique(seed_of_row)
    return [np.flatnonzero(seed_of_row == s) for s in seeds]


def clustered_bootstrap(stat, seed_of_row, columns, n=N_BOOT, seed=BOOT_SEED, alpha=ALPHA):
    """stat(*columns) on rows; resample whole seeds (all rows of a seed together)."""
    columns = [np.asarray(c, dtype=float) for c in columns]
    blocks = _seed_blocks(np.asarray(seed_of_row))
    rng = np.random.default_rng(seed)
    est = float(stat(*columns))
    dist = []
    for _ in range(n):
        rows = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), size=len(blocks))])
        dist.append(stat(*[c[rows] for c in columns]))
    return (est, *_ci(dist, alpha)), np.asarray(dist, dtype=float)


def spearman_with_ci(x, y, seed_of_row, **kw):
    """(rho, lo, hi) and the bootstrap distribution of rho (for |rho| bounds)."""
    return clustered_bootstrap(spearman, seed_of_row, [x, y], **kw)


def diff_of_spearman_ci(x1, x2, y, seed_of_row, **kw):
    """rho(x1, y) - rho(x2, y), paired: both correlations use the same resampled seeds."""
    (est, lo, hi), _ = clustered_bootstrap(lambda a, b, c: spearman(a, c) - spearman(b, c),
                                           seed_of_row, [x1, x2, y], **kw)
    return est, lo, hi
