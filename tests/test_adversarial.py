import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import tiny_model

from callerid.adversarial import attack_summary, bona_score, pgd_attack, pgd_augment, snr_db

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pgd_eval import pick_spoofs  # noqa: E402

T = 8000


@pytest.fixture(scope="module")
def model():
    return tiny_model().eval()


def _waves(n: int = 4, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, T, generator=g) * 0.3).clamp(-1.0, 1.0)


@pytest.mark.parametrize("eps", [0.001, 0.01, 0.2])
def test_perturbation_stays_in_the_eps_ball_and_the_amplitude_range(model, eps):
    wave = _waves()
    wave[0, :100] = 0.999  # near the rails, where the [-1, 1] clamp has to bite
    adv = pgd_attack(model, wave, eps, steps=3, generator=torch.Generator().manual_seed(0))
    assert adv.shape == wave.shape and adv.dtype == torch.float32 and not adv.requires_grad
    assert (adv - wave).abs().max() <= eps + 1e-6
    assert adv.min() >= -1.0 and adv.max() <= 1.0
    assert not torch.equal(adv, wave)


def test_attack_raises_the_bona_fide_score_and_the_reverse_target_lowers_it(model):
    wave = _waves(6)
    with torch.no_grad():
        clean = bona_score(model, wave)
        up = bona_score(model, pgd_attack(model, wave, 0.05, steps=5, generator=torch.Generator().manual_seed(0)))
        down = bona_score(
            model, pgd_attack(model, wave, 0.05, steps=5, target="spoof", generator=torch.Generator().manual_seed(0))
        )
    assert (up - clean).mean() > 0
    assert (down - clean).mean() < 0


def test_attack_is_reproducible_for_a_seed(model):
    wave = _waves(2)
    a = pgd_attack(model, wave, 0.01, steps=2, generator=torch.Generator().manual_seed(7))
    b = pgd_attack(model, wave, 0.01, steps=2, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_eps_zero_is_a_no_op(model):
    wave = _waves(2)
    assert torch.equal(pgd_attack(model, wave, 0.0), wave)
    assert torch.equal(pgd_augment(model, wave, torch.tensor([0, 0]), 0.0, steps=3), wave)


def test_attack_leaves_model_state_and_parameter_grads_alone():
    m = tiny_model()
    m.train()
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    pgd_attack(m, _waves(2), 0.01, steps=2)
    assert m.training
    assert {n for n, p in m.named_parameters() if p.requires_grad} == trainable
    assert all(p.grad is None for p in m.parameters())


def test_pgd_augment_changes_only_spoof_rows(model):
    wave = _waves(4)
    labels = torch.tensor([1, 0, 1, 0])
    out = pgd_augment(model, wave, labels, 0.01, steps=2, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out[labels == 1], wave[labels == 1])
    assert not torch.equal(out[1], wave[1]) and not torch.equal(out[3], wave[3])
    assert (out - wave).abs().max() <= 0.01 + 1e-6
    all_bona = pgd_augment(model, wave, torch.ones(4, dtype=torch.long), 0.01, steps=2)
    assert torch.equal(all_bona, wave)


def test_invalid_arguments_raise(model):
    with pytest.raises(ValueError):
        pgd_attack(model, _waves(1), -0.1)
    with pytest.raises(ValueError):
        pgd_attack(model, _waves(1), 0.1, steps=0)
    with pytest.raises(ValueError):
        pgd_attack(model, _waves(1), 0.1, target="real")


def test_snr_of_a_known_perturbation():
    clean = torch.ones(2, 100)
    snr = snr_db(clean, torch.stack([clean[0] + 0.1, clean[1]]))
    assert snr[0] == pytest.approx(20.0)  # 10 log10(1 / 0.01)
    assert np.isinf(snr[1])


def test_attack_summary_on_synthetic_scores():
    clean = np.array([-3.0, -1.0, 0.5, 2.0])
    adv = np.array([-2.0, 1.0, 1.0, 3.0])
    s = attack_summary(clean, adv, threshold=0.0, snr=np.array([40.0, 50.0, np.inf, 60.0]))
    assert s == {
        "n": 4,
        "clean_miss": 0.5,
        "adv_miss": 0.75,
        "flipped": 0.25,
        "shift_mean": 1.125,
        "shift_median": 1.0,
        "snr_db_mean": 50.0,
        "snr_db_median": 50.0,
    }
    # a score exactly at the threshold is accepted as bona fide, as in metrics.rates_at
    assert attack_summary(np.array([0.0]), np.array([0.0]), 0.0)["clean_miss"] == 1.0
    assert attack_summary(clean, clean, 0.0, snr=np.full(4, np.inf))["snr_db_mean"] is None
    with pytest.raises(ValueError):
        attack_summary(clean, adv[:2], 0.0)


def test_pick_spoofs_is_seeded_and_spoof_only():
    df = pd.DataFrame({"utt_id": [f"u{i}" for i in range(50)], "label": [i % 2 for i in range(50)]})
    a, b = pick_spoofs(df, 10, seed=3), pick_spoofs(df, 10, seed=3)
    assert a.equals(b) and len(a) == 10 and (a["label"] == 0).all()
    assert not a.equals(pick_spoofs(df, 10, seed=4))
    assert len(pick_spoofs(df, 1000, seed=0)) == 25


def test_run_attack_collects_scores_snr_and_time_per_eps(model):
    from pgd_eval import run_attack

    loader = [{"wave": _waves(3, seed=1)}, {"wave": _waves(2, seed=2)}]
    out = run_attack(model, loader, [0.0, 0.01], steps=2, seed=0, device=torch.device("cpu"))
    assert set(out) == {0.0, 0.01}
    for r in out.values():
        assert r["clean"].shape == r["adv"].shape == r["snr"].shape == (5,)
        assert r["seconds"] >= 0.0
    np.testing.assert_array_equal(out[0.0]["adv"], out[0.0]["clean"])
    assert np.isinf(out[0.0]["snr"]).all() and np.isfinite(out[0.01]["snr"]).all()
