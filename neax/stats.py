"""Paired statistics across seeds (numpy + scipy, no torch).

All comparisons in the suite are *paired by seed*: for seed ``s`` both methods see the same class
order / stream and the same initialisation seed, so the per-seed difference removes most of the
stream-to-stream variance. With few seeds a mean difference of about one standard deviation of the
*unpaired* spread is not evidence by itself; the quantities below say how much evidence there is.

``paired_summary`` returns, for the differences d_s = a_s - b_s:

``mean``, ``sd``, ``se``        mean, sample standard deviation, standard error of the differences
``dz``                          Cohen's d_z = mean / sd (effect size of the *paired* difference)
``t``, ``p_t``                  paired t statistic and two-sided p value
``p_wilcoxon``                  two-sided Wilcoxon signed-rank p value (exact for small n, no ties)
``p_perm``                      two-sided sign-flip permutation p value (exact for n <= 20)
``ci_lo``, ``ci_hi``            percentile bootstrap 95% CI of the mean difference
``wins``/``n``                  number of seeds with d_s > 0 / number of seeds
``n_needed``                    seeds needed for 80% power at alpha = 0.05 given the observed dz
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy import stats as sps


def cohens_dz(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    # a (numerically) constant difference has no meaningful standardised effect size
    return float(d.mean() / sd) if np.isfinite(sd) and sd > 1e-9 * max(1.0, abs(d.mean())) else float("nan")


def sign_flip_pvalue(d: np.ndarray, n_mc: int = 200000, seed: int = 0) -> float:
    """Two-sided p value of the mean difference under random sign flips (exact when n <= 20)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if obs == 0.0:
        return 1.0
    if n <= 20:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
        means = np.abs((signs * d).mean(axis=1))
        # tolerance: floating point sums of the same values in a different order
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    means = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(means >= obs - 1e-12)) / (n_mc + 1))


def bootstrap_ci(d: np.ndarray, n_boot: int = 20000, level: float = 0.95, seed: int = 0):
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def seeds_needed(dz: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Approximate number of paired observations for a two-sided paired t-test.

    Normal approximation with the usual +2 small-sample correction:
    n = ((z_{1-alpha/2} + z_{power}) / dz)^2 + 2. Returns inf if dz is 0/nan.
    """
    if not np.isfinite(dz) or abs(dz) < 1e-12:
        return float("inf")
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return float(math.ceil((z / abs(dz)) ** 2 + 2))


def paired_summary(a: Sequence[float], b: Sequence[float], n_boot: int = 20000, seed: int = 0) -> Dict[str, float]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same length (one entry per seed)")
    d = a - b
    n = len(d)
    out: Dict[str, float] = {"n": float(n), "mean": float(d.mean()) if n else float("nan")}
    if n < 2:
        out.update(sd=float("nan"), se=float("nan"), dz=float("nan"), t=float("nan"), p_t=float("nan"),
                   p_wilcoxon=float("nan"), p_perm=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"),
                   wins=float((d > 0).sum()), n_needed=float("inf"))
        return out
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if sd > 0:
        t = float(d.mean() / se)
        p_t = float(2 * sps.t.sf(abs(t), df=n - 1))
    else:
        t, p_t = (float("inf") if d.mean() != 0 else 0.0), (0.0 if d.mean() != 0 else 1.0)
    try:
        p_w = float(sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p_w = float("nan")
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    dz = cohens_dz(d)
    out.update(sd=sd, se=se, dz=dz, t=t, p_t=p_t, p_wilcoxon=p_w, p_perm=sign_flip_pvalue(d, seed=seed),
               ci_lo=lo, ci_hi=hi, wins=float((d > 0).sum()), n_needed=seeds_needed(dz))
    return out


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p values (same order as the input; NaNs stay NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out.tolist()


def mean_sd(x: Iterable[float]) -> Dict[str, float]:
    x = np.asarray(list(x), dtype=float)
    return {"mean": float(x.mean()) if len(x) else float("nan"),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
            "n": float(len(x))}
