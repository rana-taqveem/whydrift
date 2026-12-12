"""Bootstrap helpers shared by every hypothesis check (Module 6)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def bootstrap_ci(values, stat=np.mean, n_boot=10_000, alpha=0.05, seed=0):
    """Percentile CI over one level (e.g. 10 per-seed values)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return float(stat(v)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def hierarchical_ci(mat, n_boot=5_000, alpha=0.05, seed=0):
    """CI for the grand mean of mat [seeds, ICs]: resample seeds, then ICs within each seed."""
    m = np.asarray(mat, float)
    S, N = m.shape
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, S, S)
        i = rng.integers(0, N, (S, N))
        boots[b] = np.nanmean(m[s[:, None], i])
    return float(np.nanmean(m)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_diff_ci(a, b, **kw):
    """CI of mean(a - b) for paired per-seed values (e.g. |b|-chosen vs loss-chosen checkpoints)."""
    return bootstrap_ci(np.asarray(a) - np.asarray(b), **kw)


def spearman_ci(x, y, n_boot=5_000, alpha=0.05, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        boots.append(spearmanr(x[i], y[i])[0])
    return float(spearmanr(x, y)[0]), float(np.nanquantile(boots, alpha / 2)), float(np.nanquantile(boots, 1 - alpha / 2))
