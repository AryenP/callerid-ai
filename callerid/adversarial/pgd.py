"""L-inf projected gradient descent on the raw 16 kHz waveform.

The threat model is the strongest one the detector can face: an attacker with the weights who adds a
bounded perturbation to a synthetic call so that it scores as bona fide. The bound is in amplitude units
on audio in [-1, 1], so eps = 0.001 is a -60 dBFS peak perturbation.
How far the spoof scores move across the dev operating threshold for a given eps is the robustness number;
``pgd_augment`` turns the same attack into a training-time augmentation for adversarial fine-tuning.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from callerid.models.ssl_cm import score_from_logits

Target = Literal["bonafide", "spoof"]


@contextlib.contextmanager
def _attack_mode(model: nn.Module) -> Iterator[None]:
    """Eval mode with frozen parameters for the duration of the attack, then the caller's state back.

    Eval mode makes the attacked function the deployed one (no dropout, batch-norm running statistics).
    Freezing the parameters means autograd keeps only what the input gradient needs, which roughly halves
    activation memory on the SSL front end, and leaves every ``param.grad`` untouched, so the attack can run
    inside a training step between ``zero_grad`` and ``backward`` without leaking into the update.
    """
    was_training = model.training
    params = [p for p in model.parameters() if p.requires_grad]
    model.eval()
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in params:
            p.requires_grad_(True)
        model.train(was_training)


def bona_score(model: nn.Module, wave: Tensor) -> Tensor:
    """Per-utterance bona fide score in fp32, under bf16 autocast on CUDA exactly as in scoring."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=wave.device.type == "cuda"):
        logits = model(wave)
    return score_from_logits(logits.float())


def pgd_attack(
    model: nn.Module,
    wave: Tensor,
    eps: float,
    steps: int = 10,
    alpha: float | None = None,
    target: Target = "bonafide",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return ``wave`` (B, T) plus a perturbation with ``|delta| <= eps`` that pushes the score towards ``target``.

    Madry et al. PGD: a uniform random start in the eps-ball, then ``steps`` signed-gradient steps of size
    ``alpha`` (default 2.5 * eps / steps, so the walk can cross the ball and still has room to settle), each
    followed by projection onto the ball and onto the valid amplitude range [-1, 1]. ``target="bonafide"``
    maximises score = logit[1] - logit[0] (a spoof trying to pass); ``"spoof"`` minimises it. ``generator``
    (CPU) seeds the random start. The returned tensor is detached, fp32, on the input's device.
    """
    if eps < 0:
        raise ValueError("eps must be non-negative")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if target not in ("bonafide", "spoof"):
        raise ValueError(f"target must be 'bonafide' or 'spoof', got {target!r}")
    clean = wave.detach().float()
    if eps == 0:
        return clean.clone()
    alpha = 2.5 * eps / steps if alpha is None else alpha
    sign = 1.0 if target == "bonafide" else -1.0
    lo, hi = (clean - eps).clamp(min=-1.0), (clean + eps).clamp(max=1.0)

    start = torch.rand(clean.shape, generator=generator, dtype=torch.float32).mul_(2.0).sub_(1.0).mul_(eps)
    adv = torch.minimum(torch.maximum(clean + start.to(clean.device), lo), hi)
    with _attack_mode(model), torch.enable_grad():
        for _ in range(steps):
            adv.requires_grad_(True)
            objective = sign * bona_score(model, adv).sum()
            (grad,) = torch.autograd.grad(objective, adv)
            adv = torch.minimum(torch.maximum(adv.detach() + alpha * grad.sign(), lo), hi)
    return adv.detach()


def pgd_augment(
    model: nn.Module,
    wave: Tensor,
    labels: Tensor,
    eps: float,
    steps: int,
    alpha: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Copy of the batch with every spoof row (label 0) replaced by its PGD-towards-bona-fide version.

    Bona fide rows are returned unchanged: attacking them towards "spoof" is not a threat anyone has, and it
    would teach the model that small noise on real speech is suspicious, which telephony noise makes costly.
    The attack runs in eval mode with frozen weights (see ``_attack_mode``), so it is safe inside a training step.
    """
    out = wave.detach().float().clone()
    spoof = labels.to(wave.device) == 0
    if eps > 0 and bool(spoof.any()):
        out[spoof] = pgd_attack(model, out[spoof], eps, steps, alpha, "bonafide", generator)
    return out


def snr_db(clean: Tensor, perturbed: Tensor) -> np.ndarray:
    """Per-utterance signal-to-perturbation ratio in dB, computed in fp64; inf where nothing changed."""
    x = clean.detach().double().cpu()
    d = perturbed.detach().double().cpu() - x
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(x.pow(2).sum(dim=1).numpy() / d.pow(2).sum(dim=1).numpy())


def attack_summary(clean: np.ndarray, adv: np.ndarray, threshold: float, snr: np.ndarray | None = None) -> dict:
    """Spoof-side robustness numbers at a fixed operating threshold ("bona fide iff score >= threshold").

    ``clean_miss`` and ``adv_miss`` are the spoof miss rates of ``metrics.rates_at`` before and after the
    attack; ``flipped`` is the fraction caught clean but missed after it, the attack's own contribution.
    SNR statistics skip infinite values (eps = 0 or rows the clamp left unchanged) and are None when none remain.
    """
    clean = np.asarray(clean, dtype=np.float64)
    adv = np.asarray(adv, dtype=np.float64)
    if clean.shape != adv.shape or clean.size == 0:
        raise ValueError("clean and adv must be non-empty and the same shape")
    shift = adv - clean
    caught = clean < threshold
    out = {
        "n": int(clean.size),
        "clean_miss": float(np.mean(~caught)),
        "adv_miss": float(np.mean(adv >= threshold)),
        "flipped": float(np.mean(caught & (adv >= threshold))),
        "shift_mean": float(shift.mean()),
        "shift_median": float(np.median(shift)),
        "snr_db_mean": None,
        "snr_db_median": None,
    }
    if snr is not None:
        finite = np.asarray(snr, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            out["snr_db_mean"], out["snr_db_median"] = float(finite.mean()), float(np.median(finite))
    return out
