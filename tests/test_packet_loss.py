import numpy as np
import pytest

from callerid.aug.packet_loss import CROSSFADE_8K, FRAME_8K, apply_packet_loss, gilbert_elliott_mask


def burst_lengths(mask: np.ndarray) -> np.ndarray:
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.diff(padded)
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


@pytest.mark.parametrize("loss_rate, mean_burst", [(0.05, 2.0), (0.10, 3.0), (0.01, 1.0)])
def test_mask_statistics_match_targets(loss_rate, mean_burst):
    mask = gilbert_elliott_mask(10_000, loss_rate, mean_burst, np.random.default_rng(0))
    assert mask.dtype == bool and mask.shape == (10_000,)
    assert abs(mask.mean() - loss_rate) <= 0.01
    bursts = burst_lengths(mask)
    assert abs(bursts.mean() - mean_burst) <= 0.2 * mean_burst


def test_mask_is_deterministic_and_handles_edges():
    a = gilbert_elliott_mask(500, 0.1, 2.0, np.random.default_rng(7))
    b = gilbert_elliott_mask(500, 0.1, 2.0, np.random.default_rng(7))
    assert np.array_equal(a, b)
    rng = np.random.default_rng(0)
    assert not gilbert_elliott_mask(100, 0.0, 2.0, rng).any()
    assert gilbert_elliott_mask(100, 1.0, 2.0, rng).all()
    assert gilbert_elliott_mask(0, 0.5, 2.0, rng).shape == (0,)
    with pytest.raises(ValueError):
        gilbert_elliott_mask(10, 0.5, 0.5, rng)
    with pytest.raises(ValueError):
        gilbert_elliott_mask(10, 1.5, 2.0, rng)


@pytest.fixture
def signal_8k() -> np.ndarray:
    t = np.arange(8000) / 8000.0
    return (0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 1333 * t)).astype(np.float32)


def test_zero_concealment(signal_8k):
    n_frames = len(signal_8k) // FRAME_8K
    mask = np.zeros(n_frames, dtype=bool)
    mask[[3, 4, 10]] = True
    y = apply_packet_loss(signal_8k, mask, "zero")
    assert y.shape == signal_8k.shape and y.dtype == np.float32
    for k in range(n_frames):
        frame = y[k * FRAME_8K : (k + 1) * FRAME_8K]
        if mask[k]:
            assert not frame.any()
        else:
            assert np.array_equal(frame, signal_8k[k * FRAME_8K : (k + 1) * FRAME_8K])


def test_repeat_concealment_copies_previous_good_frame(signal_8k):
    n_frames = len(signal_8k) // FRAME_8K
    mask = np.zeros(n_frames, dtype=bool)
    mask[[5, 6]] = True
    y = apply_packet_loss(signal_8k, mask, "repeat")
    good = signal_8k[4 * FRAME_8K : 5 * FRAME_8K]
    for k in (5, 6):
        frame = y[k * FRAME_8K : (k + 1) * FRAME_8K]
        assert np.array_equal(frame[CROSSFADE_8K:], good[CROSSFADE_8K:])
    untouched = np.ones(len(signal_8k), dtype=bool)
    untouched[5 * FRAME_8K : 7 * FRAME_8K + CROSSFADE_8K] = False
    assert np.array_equal(y[untouched], signal_8k[untouched])


def test_repeat_concealment_is_continuous_at_boundaries(signal_8k):
    n_frames = len(signal_8k) // FRAME_8K
    mask = np.zeros(n_frames, dtype=bool)
    mask[[5, 6, 20]] = True
    y = apply_packet_loss(signal_8k, mask, "repeat")
    step = np.max(np.abs(np.diff(signal_8k)))
    for k in (5, 7, 20, 21):
        lo = k * FRAME_8K
        assert abs(y[lo] - y[lo - 1]) <= 2 * step


def test_repeat_before_any_good_frame_is_silence_and_partial_tail_ok():
    x = np.random.default_rng(0).standard_normal(FRAME_8K * 3 + 37).astype(np.float32)
    mask = np.array([True, False, True, True])
    y = apply_packet_loss(x, mask, "repeat")
    assert y.shape == x.shape
    assert not y[:FRAME_8K].any()
    assert abs(y[FRAME_8K]) < abs(x[FRAME_8K])
    assert np.array_equal(y[FRAME_8K + CROSSFADE_8K : 2 * FRAME_8K], x[FRAME_8K + CROSSFADE_8K : 2 * FRAME_8K])
    assert np.array_equal(y[2 * FRAME_8K + CROSSFADE_8K : 3 * FRAME_8K], x[FRAME_8K + CROSSFADE_8K : 2 * FRAME_8K])
    assert np.array_equal(y[3 * FRAME_8K :], x[FRAME_8K : FRAME_8K + 37])


def test_apply_rejects_short_mask_and_unknown_concealment(signal_8k):
    with pytest.raises(ValueError):
        apply_packet_loss(signal_8k, np.zeros(3, dtype=bool), "zero")
    with pytest.raises(ValueError):
        apply_packet_loss(signal_8k, np.zeros(50, dtype=bool), "magic")
