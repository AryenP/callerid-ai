"""ASVspoof 2019 LA minimum normalised t-DCF (the 2019 evaluation-plan formulation).

The ASV operating point is fixed at the EER threshold of the organisers' ASV scores shipped in
LA.zip: ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt (space separated:
attack, key in {target, nontarget, spoof}, score). Numerically identical to the AASIST repo's
evaluation.py, which no longer runs on current NumPy (it uses the removed np.float alias).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import metrics as M

COST_2019 = {
    "p_spoof": 0.05,
    "p_tar": 0.95 * 0.99,
    "p_non": 0.95 * 0.01,
    "c_miss_asv": 1.0,
    "c_fa_asv": 10.0,
    "c_miss_cm": 1.0,
    "c_fa_cm": 10.0,
}


def load_asv_scores(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(target, nontarget, spoof) ASV scores from the organisers' file."""
    data = np.genfromtxt(path, dtype=str)
    keys, scores = data[:, 1], data[:, 2].astype(np.float64)
    return scores[keys == "target"], scores[keys == "nontarget"], scores[keys == "spoof"]


def asv_error_rates(tar: np.ndarray, non: np.ndarray, spoof: np.ndarray) -> tuple[float, float, float]:
    """(p_fa_asv, p_miss_asv, p_miss_spoof_asv) at the ASV EER threshold."""
    threshold = M.eer(tar, non)[1]
    return float(np.mean(non >= threshold)), float(np.mean(tar < threshold)), float(np.mean(spoof < threshold))


def min_tdcf(
    bona_cm: np.ndarray,
    spoof_cm: np.ndarray,
    asv_rates: tuple[float, float, float],
    cost: dict = COST_2019,
) -> tuple[float, float]:
    """(min normalised t-DCF, CM threshold). asv_rates is the output of asv_error_rates."""
    p_fa_asv, p_miss_asv, p_miss_spoof_asv = asv_rates
    c1 = (
        cost["p_tar"] * (cost["c_miss_cm"] - cost["c_miss_asv"] * p_miss_asv)
        - cost["p_non"] * cost["c_fa_asv"] * p_fa_asv
    )
    c2 = cost["c_fa_cm"] * cost["p_spoof"] * (1.0 - p_miss_spoof_asv)
    if c1 <= 0 or c2 <= 0:
        raise ValueError("t-DCF weights must be positive; check the ASV error rates")
    p_miss, p_fa, thresholds = M.det_curve(bona_cm, spoof_cm)
    tdcf = (c1 * p_miss + c2 * p_fa) / min(c1, c2)
    i = int(np.argmin(tdcf))
    return float(tdcf[i]), float(thresholds[i])
