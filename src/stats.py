import numpy as np

def bootstrap_ci(x, n_resamples=1000, seed=42):
    """Mean and percentile 95% CI of x, resampling items with replacement."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_resamples, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)

def paired_bootstrap_ci(a, b, n_resamples=1000, seed=42):
    """Bootstrap CI of the mean paired difference a - b over the same questions."""
    return bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), n_resamples, seed)
