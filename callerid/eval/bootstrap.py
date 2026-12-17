"""Stratified (by key) percentile-bootstrap confidence intervals over score sets.

A resample is represented by multiplicity counts over the original scores rather than a
new score array. Sorting happens once per system; each replicate is a weighted pass over
that fixed merged order, so 1,000 replicates of 680k scores take seconds. Metrics from
callerid.eval.metrics, and functools.partial of them, take this fast path; any other
callable falls back to materialising the resample with np.repeat.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np

from . import metrics as M

Metric = Callable[..., float | tuple]


class _System:
    def __init__(self, bona: np.ndarray, spoof: np.ndarray):
        self.bona = M._as_1d(bona)
        self.spoof = M._as_1d(spoof)
        scores = np.concatenate([self.bona, self.spoof])
        self.order = np.argsort(scores, kind="mergesort")
        self.is_bona = self.order < self.bona.size
        self._softplus: tuple[np.ndarray, np.ndarray] | None = None

    def cumulative(
        self, counts_bona: np.ndarray, counts_spoof: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(counts, rejected_bona, rejected_spoof) along the merged order; cumulative counts include their position."""
        counts = np.concatenate([counts_bona, counts_spoof])[self.order]
        bona_rejected = np.cumsum(np.where(self.is_bona, counts, 0.0))
        spoof_rejected = np.cumsum(np.where(self.is_bona, 0.0, counts))
        return counts, bona_rejected, spoof_rejected

    def softplus(self) -> tuple[np.ndarray, np.ndarray]:
        if self._softplus is None:
            self._softplus = (np.logaddexp(0.0, -self.bona), np.logaddexp(0.0, self.spoof))
        return self._softplus


def _eer(system: _System, cb: np.ndarray, cs: np.ndarray) -> float:
    """Identical to metrics.eer on the materialised resample.

    A score drawn c times is one weighted position here but c consecutive points on the
    official curve. P_miss - P_fa is non-decreasing along that curve, so its argmin of the
    absolute value sits at the sign crossing: locate the crossing block with a binary
    search, then pick the best of its c + 1 points in closed form.
    """
    counts, bona_rej, spoof_rej = system.cumulative(cb, cs)
    n_bona, n_spoof = cb.sum(), cs.sum()
    diff_end = bona_rej / n_bona - (n_spoof - spoof_rej) / n_spoof
    j = int(np.searchsorted(diff_end, 0.0, side="left"))  # first block whose end point has P_miss >= P_fa
    c = counts[j]
    bona_block = bool(system.is_bona[j])
    if bona_block:  # P_fa is fixed across the block, P_miss steps up by 1/n_bona per copy
        fixed = (n_spoof - spoof_rej[j]) / n_spoof
        base = bona_rej[j - 1] if j else 0.0
        ideal = fixed * n_bona - base
    else:  # P_miss is fixed, P_fa steps down by 1/n_spoof per copy
        fixed = bona_rej[j] / n_bona
        base = spoof_rej[j - 1] if j else 0.0
        ideal = n_spoof - fixed * n_spoof - base

    def stepped(k: float) -> float:
        return (base + k) / n_bona if bona_block else (n_spoof - (base + k)) / n_spoof

    k0 = min(max(np.ceil(ideal), 1.0), c)
    best, best_diff = 0.5, 1.0  # the leading (0, 1) point, which wins ties at |diff| = 1
    for k in (k0 - 1.0, k0, min(k0 + 1.0, c)):
        p_step = stepped(k)
        diff = abs(p_step - fixed)
        if diff < best_diff:
            best, best_diff = (p_step + fixed) / 2.0, diff
    return float(best)


def _min_dcf(system: _System, cb: np.ndarray, cs: np.ndarray, c_miss=1.0, c_fa=10.0, p_spoof=0.05) -> float:
    counts, bona_rej, spoof_rej = system.cumulative(cb, cs)
    w_miss, w_fa = M.dcf_weights(c_miss, c_fa, p_spoof)
    dcf = w_miss * (bona_rej / cb.sum()) + w_fa * ((cs.sum() - spoof_rej) / cs.sum())
    return float(min(w_fa, np.min(dcf)))


def _act_dcf(system: _System, cb: np.ndarray, cs: np.ndarray, c_miss=1.0, c_fa=10.0, p_spoof=0.05) -> float:
    w_miss, w_fa = M.dcf_weights(c_miss, c_fa, p_spoof)
    threshold = -np.log(w_miss / w_fa)
    p_miss = cb[system.bona < threshold].sum() / cb.sum()
    p_fa = cs[system.spoof >= threshold].sum() / cs.sum()
    return float(w_miss * p_miss + w_fa * p_fa)


def _cllr(system: _System, cb: np.ndarray, cs: np.ndarray) -> float:
    sp_bona, sp_spoof = system.softplus()
    return float(0.5 * (np.dot(cb, sp_bona) / cb.sum() + np.dot(cs, sp_spoof) / cs.sum()) / np.log(2.0))


_FAST = {M.eer: _eer, M.min_dcf: _min_dcf, M.act_dcf: _act_dcf, M.cllr: _cllr}


def _resolve(metric: Metric) -> tuple[Callable | None, dict]:
    if isinstance(metric, functools.partial) and not metric.args:
        return _FAST.get(metric.func), dict(metric.keywords or {})
    return _FAST.get(metric), {}


def _evaluate(system: _System, cb: np.ndarray, cs: np.ndarray, metric: Metric, fast, kwargs: dict) -> float:
    if fast is not None:
        return fast(system, cb, cs, **kwargs)
    return M.as_scalar(metric(np.repeat(system.bona, cb.astype(np.intp)), np.repeat(system.spoof, cs.astype(np.intp))))


def _draw_counts(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def bootstrap_replicates(
    bona: np.ndarray, spoof: np.ndarray, metric: Metric, n: int = 1000, seed: int = 0
) -> np.ndarray:
    system = _System(bona, spoof)
    fast, kwargs = _resolve(metric)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        cb, cs = _draw_counts(rng, system.bona.size), _draw_counts(rng, system.spoof.size)
        out[i] = _evaluate(system, cb, cs, metric, fast, kwargs)
    return out


def bootstrap_ci(
    bona: np.ndarray, spoof: np.ndarray, metric: Metric, n: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile interval (alpha/2, 1 - alpha/2) of the metric over n stratified resamples."""
    values = bootstrap_replicates(bona, spoof, metric, n=n, seed=seed)
    lo, hi = np.percentile(values, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def paired_bootstrap_diff(
    bona_a: np.ndarray,
    spoof_a: np.ndarray,
    bona_b: np.ndarray,
    spoof_b: np.ndarray,
    metric: Metric,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(metric(A) - metric(B), ci_low, ci_high) with both systems resampled on the same utterances.

    Scores must be aligned: bona_a[i] and bona_b[i] are the same utterance, likewise for spoof.
    Metrics are error costs, so a positive difference means system B is better.
    """
    sys_a, sys_b = _System(bona_a, spoof_a), _System(bona_b, spoof_b)
    if sys_a.bona.size != sys_b.bona.size or sys_a.spoof.size != sys_b.spoof.size:
        raise ValueError("paired bootstrap needs the same utterances for both systems")
    fast, kwargs = _resolve(metric)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        cb, cs = _draw_counts(rng, sys_a.bona.size), _draw_counts(rng, sys_a.spoof.size)
        diffs[i] = _evaluate(sys_a, cb, cs, metric, fast, kwargs) - _evaluate(sys_b, cb, cs, metric, fast, kwargs)
    point = M.as_scalar(metric(sys_a.bona, sys_a.spoof)) - M.as_scalar(metric(sys_b.bona, sys_b.spoof))
    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(point), float(lo), float(hi)
