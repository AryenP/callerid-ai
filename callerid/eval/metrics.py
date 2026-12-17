"""Countermeasure metrics. Scores follow the ASVspoof convention: higher = more bona fide.

The DET curve is built exactly as in the official ASVspoof 5 evaluation package so that
EER and minDCF agree with it to floating-point precision, not just to a few decimals.
"""

from __future__ import annotations

import numpy as np


def _as_1d(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("empty score array")
    return a


def as_scalar(value: float | tuple) -> float:
    """Metrics return either a float or (value, threshold); this picks the value."""
    return float(value[0]) if isinstance(value, tuple) else float(value)


def dcf_weights(c_miss: float, c_fa: float, p_spoof: float) -> tuple[float, float]:
    """(w_miss, w_fa) of the normalised DCF = w_miss * P_miss + w_fa * P_fa.

    Normalisation divides by min(c_miss * (1 - p_spoof), c_fa * p_spoof), as the official
    package does, so the better trivial system scores exactly 1. With the ASVspoof 5 costs
    (1, 10, 0.05) this gives (1.9, 1.0), i.e. DCF = beta * P_miss + P_fa with beta = 1.9.
    """
    cost_miss = c_miss * (1.0 - p_spoof)
    cost_fa = c_fa * p_spoof
    norm = min(cost_miss, cost_fa)
    return cost_miss / norm, cost_fa / norm


def det_curve(bona: np.ndarray, spoof: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p_miss, p_fa, thresholds), each of length n_bona + n_spoof + 1.

    Point i is the operating point that rejects the i lowest scores (stable sort, bona fide
    first among ties), and thresholds[i] is the i-th lowest score, so the point corresponds to
    rejecting score <= thresholds[i]. Point 0 accepts everything at threshold min - 0.001.
    """
    bona, spoof = _as_1d(bona), _as_1d(spoof)
    scores = np.concatenate([bona, spoof])
    order = np.argsort(scores, kind="mergesort")
    is_bona = order < bona.size
    p_miss = np.concatenate([[0.0], np.cumsum(is_bona) / bona.size])
    p_fa = np.concatenate([[1.0], (spoof.size - np.cumsum(~is_bona)) / spoof.size])
    thresholds = np.concatenate([[scores[order[0]] - 0.001], scores[order]])
    return p_miss, p_fa, thresholds


def eer(bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold, taken at the DET point where |P_miss - P_fa| is smallest."""
    p_miss, p_fa, thresholds = det_curve(bona, spoof)
    i = int(np.argmin(np.abs(p_miss - p_fa)))
    return float((p_miss[i] + p_fa[i]) / 2.0), float(thresholds[i])


def min_dcf(
    bona: np.ndarray,
    spoof: np.ndarray,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    p_spoof: float = 0.05,
) -> tuple[float, float]:
    p_miss, p_fa, thresholds = det_curve(bona, spoof)
    w_miss, w_fa = dcf_weights(c_miss, c_fa, p_spoof)
    dcf = w_miss * p_miss + w_fa * p_fa
    i = int(np.argmin(dcf))
    return float(dcf[i]), float(thresholds[i])


def act_dcf(
    bona_llr: np.ndarray,
    spoof_llr: np.ndarray,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    p_spoof: float = 0.05,
) -> float:
    """Normalised DCF at the Bayes threshold -log(beta) of calibrated LLR scores."""
    w_miss, w_fa = dcf_weights(c_miss, c_fa, p_spoof)
    threshold = -np.log(w_miss / w_fa)
    p_miss, p_fa = rates_at(threshold, bona_llr, spoof_llr)
    return float(w_miss * p_miss + w_fa * p_fa)


def cllr(bona_llr: np.ndarray, spoof_llr: np.ndarray) -> float:
    """Log-likelihood-ratio cost in bits; 1.0 for an uninformative system (all LLRs zero)."""
    bona, spoof = _as_1d(bona_llr), _as_1d(spoof_llr)
    bona_cost = np.mean(np.logaddexp(0.0, -bona))
    spoof_cost = np.mean(np.logaddexp(0.0, spoof))
    return float(0.5 * (bona_cost + spoof_cost) / np.log(2.0))


def rates_at(threshold: float, bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """(bona_far, spoof_miss) for the decision "bona fide iff score >= threshold".

    Named from the product's point of view, where an alarm means "synthetic": bona_far is the
    fraction of bona fide calls flagged (P_miss in ASVspoof terms) and spoof_miss the fraction
    of spoofs let through (P_fa).
    """
    bona, spoof = _as_1d(bona), _as_1d(spoof)
    return float(np.mean(bona < threshold)), float(np.mean(spoof >= threshold))


def threshold_at_bona_far(bona: np.ndarray, far: float = 0.01) -> float:
    """Largest threshold that flags at most a fraction `far` of the bona fide scores."""
    if not 0.0 <= far < 1.0:
        raise ValueError("far must be in [0, 1)")
    ordered = np.sort(_as_1d(bona))
    k = int(np.floor(far * ordered.size + 1e-9))
    return float(ordered[min(k, ordered.size - 1)])
