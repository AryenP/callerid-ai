"""Affine score-to-LLR calibration, llr = a * score + b, fitted on dev scores.

The fit minimises Cllr: weighted logistic regression in which each class carries total
weight 1/2 (equal effective priors), so the fitted logit is the log-likelihood ratio
itself. It is solved with damped Newton steps on the two parameters, no scikit-learn.
A small ridge on the slope keeps the solution finite when the dev scores are separable.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def fit_llr_calibration(
    bona_dev: np.ndarray,
    spoof_dev: np.ndarray,
    ridge: float = 1e-4,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[float, float]:
    bona = np.asarray(bona_dev, dtype=np.float64).ravel()
    spoof = np.asarray(spoof_dev, dtype=np.float64).ravel()
    if bona.size == 0 or spoof.size == 0:
        raise ValueError("both classes need dev scores")

    x = np.concatenate([bona, spoof])
    y = np.concatenate([np.ones(bona.size), np.zeros(spoof.size)])
    sign = 2.0 * y - 1.0
    w = np.concatenate([np.full(bona.size, 0.5 / bona.size), np.full(spoof.size, 0.5 / spoof.size)])

    mu = float(x.mean())
    sd = float(x.std()) or 1.0
    design = np.stack([(x - mu) / sd, np.ones_like(x)], axis=1)
    penalty = np.diag([ridge, 0.0])

    def loss(theta: np.ndarray) -> float:
        return float(np.sum(w * np.logaddexp(0.0, -sign * (design @ theta))) + 0.5 * ridge * theta[0] ** 2)

    theta = np.zeros(2)
    current = loss(theta)
    for _ in range(max_iter):
        p = expit(design @ theta)
        grad = design.T @ (w * (p - y)) + penalty @ theta
        hess = design.T @ (design * (w * p * (1.0 - p))[:, None]) + penalty
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while scale > 1e-8:
            candidate = theta - scale * step
            new = loss(candidate)
            if new <= current:
                break
            scale /= 2.0
        theta, converged = candidate, abs(current - new) < tol
        current = new
        if converged:
            break

    a = theta[0] / sd
    b = theta[1] - theta[0] * mu / sd
    return float(a), float(b)


def apply(a: float, b: float, scores: np.ndarray) -> np.ndarray:
    return a * np.asarray(scores, dtype=np.float64) + b


def p_synthetic(llr: np.ndarray, prior_spoof: float = 0.5) -> np.ndarray:
    """Posterior probability of spoof from a bona-fide-vs-spoof LLR under the given spoof prior."""
    if not 0.0 < prior_spoof < 1.0:
        raise ValueError("prior_spoof must be in (0, 1)")
    log_prior_odds = np.log((1.0 - prior_spoof) / prior_spoof)
    return expit(-(np.asarray(llr, dtype=np.float64) + log_prior_odds))
