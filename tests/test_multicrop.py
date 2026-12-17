import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

import callerid.score as score_mod
from callerid.data.dataset import repeat_pad
from callerid.score import batch_scores, crop_starts, multi_crop, score_path, score_split

N = 400  # window length used throughout; small so the tests need no real audio


class MeanModel(torch.nn.Module):
    """Stub detector: the bona fide logit is the window mean, so a window's score is exactly its mean."""

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.zeros(len(wave)), wave.mean(dim=1)], dim=1)


def test_crop_starts_long_utterance_first_middle_last():
    assert crop_starts(1000, N, 3) == [0, 300, 600]
    assert crop_starts(1001, N, 3) == [0, 300, 601]  # 300.5 rounds to even
    assert crop_starts(1000, N, 1) == [0]
    assert crop_starts(1000, N, 5) == [0, 150, 300, 450, 600]


def test_crop_starts_exact_and_short_utterances_have_one_crop():
    assert crop_starts(N, N, 3) == [0, 0, 0]
    assert crop_starts(10, N, 3) == [0, 0, 0]
    with pytest.raises(ValueError):
        crop_starts(1000, N, 0)


def test_multi_crop_slices_and_pads_like_the_single_crop_loader():
    wave = np.arange(1000, dtype=np.float32)
    crops = multi_crop(wave, N, 3)
    assert crops.shape == (3, N)
    assert [int(c[0]) for c in crops] == [0, 300, 600] and crops[-1, -1] == 999
    np.testing.assert_array_equal(crops[0], repeat_pad(wave, N))  # the first crop is the single-crop window
    for length in (N, 37):
        short = np.arange(length, dtype=np.float32)
        out = multi_crop(short, N, 3)
        assert out.shape == (3, N)
        for c in out:
            np.testing.assert_array_equal(c, repeat_pad(short, N))
    np.testing.assert_array_equal(multi_crop(wave, N, 1)[0], repeat_pad(wave, N))


def test_batch_scores_averages_crop_scores():
    model = MeanModel()
    single = torch.tensor([[1.0, 3.0], [2.0, 2.0]])
    assert batch_scores(model, single, torch.device("cpu")) == pytest.approx([2.0, 2.0])
    multi = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [6.0, 6.0]], [[0.0, 0.0], [0.0, 0.0], [-3.0, -3.0]]])
    assert batch_scores(model, multi, torch.device("cpu")) == pytest.approx([3.0, -1.0])


def test_score_path_suffix_only_for_multi_crop(tmp_path, monkeypatch):
    monkeypatch.setattr(score_mod, "run_dirs", lambda cfg: {"scores": tmp_path})
    cfg = {"score_samples": 64600}
    assert score_path(cfg, "la19", "eval", 64600, None) == tmp_path / "la19_eval.tsv"
    assert score_path(cfg, "la19", "eval", 64600, None, 1) == tmp_path / "la19_eval.tsv"
    assert score_path(cfg, "la19", "eval", 64600, None, 3) == tmp_path / "la19_eval_mc3.tsv"
    assert score_path(cfg, "asv5", "dev", 32000, "dev_sel", 3) == tmp_path / "asv5_dev_n32000_dev_sel_mc3.tsv"


@pytest.fixture
def tiny_split(tmp_path, monkeypatch):
    """Three utterances (long, exactly one window, short) behind a stubbed protocol and score directory."""
    rng = np.random.default_rng(0)
    waves = {"long": rng.uniform(-0.5, 0.5, 1000), "exact": rng.uniform(-0.5, 0.5, N), "short": rng.uniform(0, 0.5, 90)}
    rows = []
    for utt, w in waves.items():
        path = tmp_path / f"{utt}.wav"
        sf.write(path, w.astype(np.float32), 16000, subtype="FLOAT")
        rows.append({"utt_id": utt, "path": str(path), "label": 1})
    monkeypatch.setattr(score_mod, "load_protocol", lambda dataset, split: pd.DataFrame(rows))
    monkeypatch.setattr(score_mod, "run_dirs", lambda cfg: {"scores": tmp_path / "scores"})
    return {u: w.astype(np.float32) for u, w in waves.items()}


def _run(crops: int):
    cfg = {"score_samples": N}
    return score_split(MeanModel(), cfg, "la19", "eval", N, None, 2, 0, torch.device("cpu"), crops)


def test_single_crop_file_is_the_first_window(tiny_split):
    out = _run(1)
    assert out.name == "la19_eval.tsv"
    expected = "utt_id\tscore\n" + "".join(
        f"{u}\t{float(torch.from_numpy(repeat_pad(w, N)).mean()):.6f}\n" for u, w in tiny_split.items()
    )
    assert out.read_text() == expected


def test_multi_crop_file_averages_three_crops(tiny_split):
    single = pd.read_csv(_run(1), sep="\t").set_index("utt_id").score
    out = _run(3)
    assert out.name == "la19_eval_mc3.tsv"
    multi = pd.read_csv(out, sep="\t").set_index("utt_id").score
    long = tiny_split["long"]
    assert multi["long"] == pytest.approx(np.mean([long[s : s + N].mean() for s in (0, 300, 600)]), abs=1e-6)
    # One window's worth or less: every crop is the padded utterance, so the score cannot move.
    assert multi["exact"] == pytest.approx(single["exact"], abs=1e-6)
    assert multi["short"] == pytest.approx(single["short"], abs=1e-6)
    assert multi["long"] != pytest.approx(single["long"], abs=1e-4)
    assert (out.parent / "la19_eval.tsv").read_text().count("\n") == 4  # the single-crop file is untouched
