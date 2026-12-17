from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from callerid.config import CONFIG_DIR, load_config
from callerid.data import protocols
from callerid.data.dataset import BalancedEpochSampler
from callerid.data.mix import (
    DatasetMixSampler,
    TrainSet,
    draw,
    load_train_sets,
    set_weights,
    shares,
    train_set_label,
    train_set_specs,
)
from callerid.data.protocols import LAYOUT, load_protocol
from callerid.train import build_train_df, make_train_loader

SR = 16000
# Both corpora number attacks from A01, which is exactly the collision the union has to survive.
LA19_ATTACKS = {"A01": 3, "A02": 3, "A03": 3}
ASV5_ATTACKS = {"A01": 8, "A02": 8}


def write_flac(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.random.default_rng(seed).uniform(-0.5, 0.5, SR // 2).astype(np.float32), SR, subtype="PCM_16")


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """la19 train (4 bona fide, 9 spoof) and asv5 train (10 bona fide, 16 spoof), real layout, 16 kHz FLAC."""
    root = tmp_path_factory.mktemp("asvspoof")
    la, a5 = LAYOUT["la19"], LAYOUT["asv5"]
    rows = [f"LA_0001 LA_T_{i:07d} - - bonafide" for i in range(4)]
    rows += [
        f"LA_0002 LA_T_{100 + 10 * k + j:07d} - {a} spoof"
        for k, (a, n) in enumerate(LA19_ATTACKS.items())
        for j in range(n)
    ]
    (root / la.protocol_dirs[0]).mkdir(parents=True)
    (root / la.protocol_dirs[0] / la.protocol_files["train"]).write_text("\n".join(rows) + "\n")
    for i, row in enumerate(rows):
        write_flac(root / la.audio_dirs["train"] / f"{row.split()[1]}.flac", seed=i)

    rows = [f"T_0001\tT_{i:010d}\tF\t-\t0\t-\t-\tbonafide\tbonafide\t-" for i in range(10)]
    rows += [
        f"T_0002\tT_{100 + 10 * k + j:010d}\tM\t-\t0\t-\tAC1\t{a}\tspoof\t-"
        for k, (a, n) in enumerate(ASV5_ATTACKS.items())
        for j in range(n)
    ]
    (root / a5.protocol_dirs[0]).mkdir(parents=True)
    header = "\t".join(protocols.ASV5_FIELDS)
    (root / a5.protocol_dirs[0] / a5.protocol_files["train"]).write_text(header + "\n" + "\n".join(rows) + "\n")
    for i, row in enumerate(rows):
        write_flac(root / a5.audio_dirs["train"] / f"{row.split()[1]}.flac", seed=100 + i)
    return root


def run_cfg(n_per_epoch: int = 1000, balanced: bool = True, **train) -> dict:
    return {
        **train,
        "optim": {"n_per_epoch": n_per_epoch, "balanced": balanced, "batch_size": 2},
        "loader": {"num_workers": 0, "prefetch_factor": 4},
        "crop_samples": SR // 4,
        "aug": None,
        "seed": 0,
    }


UNION = [{"dataset": "asv5", "split": "train"}, {"dataset": "la19", "split": "train"}]
WEIGHTED = [{"dataset": "asv5", "weight": 3}, {"dataset": "la19", "split": "train", "weight": 1.0}]


def test_legacy_train_block_is_unchanged(root, monkeypatch):
    """A one-set config must build the same frame and the same epoch order as before train_sets existed."""
    monkeypatch.setenv("CALLERID_DATA", str(root))
    cfg = run_cfg(train={"dataset": "asv5", "extra": []})
    assert train_set_specs(cfg) == [TrainSet("asv5")] and set_weights(train_set_specs(cfg)) is None
    df = build_train_df(cfg)
    pd.testing.assert_frame_equal(df, pd.concat([load_protocol("asv5", "train")], ignore_index=True))
    _, sampler = make_train_loader(cfg, df)
    assert type(sampler) is BalancedEpochSampler
    assert list(sampler) == list(BalancedEpochSampler(df, 1000, 0))
    assert train_set_label(cfg) == "asv5"
    unbalanced = run_cfg(balanced=False, train={"dataset": "la19", "extra": []})
    assert make_train_loader(unbalanced, build_train_df(unbalanced))[1] is None


def test_union_namespaces_attacks_and_loads_both_corpora(root, monkeypatch):
    monkeypatch.setenv("CALLERID_DATA", str(root))
    cfg = run_cfg(train_sets=UNION)
    df = build_train_df(cfg)
    assert len(df) == 26 + 13 and df.utt_id.is_unique
    assert df.groupby("dataset").label.sum().to_dict() == {"asv5": 10, "la19": 4}
    assert df.loc[df.label == 1, "attack"].eq("-").all()
    spoof_attacks = set(df.loc[df.label == 0, "attack"])
    assert spoof_attacks == {f"asv5/train:{a}" for a in ASV5_ATTACKS} | {f"la19/train:{a}" for a in LA19_ATTACKS}
    assert train_set_label(cfg) == "asv5+la19"

    loader, sampler = make_train_loader(cfg, df)
    assert type(sampler) is BalancedEpochSampler
    idx = list(sampler)
    # Plain union: every bona fide row once, spoof spread evenly over all five (namespaced) attacks.
    assert sorted(np.array(idx)[df.label.to_numpy()[idx] == 1]) == sorted(np.flatnonzero(df.label == 1))
    counts = pd.Series(df.attack.to_numpy()[idx][df.label.to_numpy()[idx] == 0]).value_counts()
    assert len(counts) == 5 and counts.max() - counts.min() <= 1
    batch = next(iter(loader))
    assert batch["wave"].shape == (2, SR // 4)

    every = load_train_sets([TrainSet("asv5"), TrainSet("la19")], root)
    assert {Path(p).suffix for p in every.path} == {".flac"}
    assert all(sf.info(p).samplerate == SR for p in every.path)


def test_weighted_mix_balanced(root, monkeypatch):
    monkeypatch.setenv("CALLERID_DATA", str(root))
    cfg = run_cfg(n_per_epoch=400, train_sets=WEIGHTED)
    assert set_weights(train_set_specs(cfg)) == {"asv5/train": 3.0, "la19/train": 1.0}
    df = build_train_df(cfg)
    loader, sampler = make_train_loader(cfg, df)
    assert isinstance(sampler, DatasetMixSampler)
    idx = np.array(list(sampler))
    assert len(idx) == len(sampler) == 400 and len(loader) == 200
    picked = df.iloc[idx]
    per_set = picked.groupby(["dataset", "label"]).size().to_dict()
    assert per_set == {("asv5", 0): 150, ("asv5", 1): 150, ("la19", 0): 50, ("la19", 1): 50}
    la_spoof = picked[(picked.dataset == "la19") & (picked.label == 0)].attack.value_counts()
    assert len(la_spoof) == 3 and la_spoof.max() - la_spoof.min() <= 1
    # Upsampling repeats whole sets before drawing a remainder, so no row is skipped.
    assert set(idx) == set(range(len(df)))
    assert list(sampler) == idx.tolist()
    sampler.set_epoch(1)
    assert list(sampler) != idx.tolist()


def test_weighted_mix_unbalanced_and_partial_weights(root, monkeypatch):
    monkeypatch.setenv("CALLERID_DATA", str(root))
    cfg = run_cfg(n_per_epoch=101, balanced=False, train_sets=[{"dataset": "asv5", "weight": 4}, {"dataset": "la19"}])
    specs = train_set_specs(cfg)
    assert [s.weight for s in specs] == [4.0, 1.0]
    df = build_train_df(cfg)
    _, sampler = make_train_loader(cfg, df)
    idx = list(sampler)
    assert len(idx) == 101
    assert df.iloc[idx].dataset.value_counts().to_dict() == {"asv5": 81, "la19": 20}


def test_draw_and_shares():
    rng = np.random.default_rng(0)
    idx = np.arange(10, 15)
    small = draw(rng, idx, 3)
    assert len(set(small)) == 3 and set(small) <= set(idx)
    big = draw(rng, idx, 12)
    assert sorted(np.bincount(big - 10)) == [2, 2, 2, 3, 3]
    assert shares(np.array([0.8, 0.2]), 40000).tolist() == [32000, 8000]
    assert shares(np.array([1.0, 1.0, 1.0]), 10).sum() == 10


@pytest.mark.parametrize(
    ("train_sets", "match"),
    [
        ([], "non-empty"),
        ({"dataset": "asv5"}, "non-empty"),
        ([{"split": "train"}], "dataset"),
        ([{"dataset": "asv5", "weigth": 1}], "dataset"),
        ([{"dataset": "asv5", "weight": 0}], "positive"),
        ([{"dataset": "asv5", "weight": "big"}], "positive"),
        ([{"dataset": "asv5", "weight": True}], "positive"),
        ([{"dataset": "asv5"}, {"dataset": "asv5", "split": "train"}], "twice"),
    ],
)
def test_train_sets_validation(train_sets, match):
    with pytest.raises(ValueError, match=match):
        train_set_specs({"train_sets": train_sets})


def test_mix_sampler_rejects_mismatched_weights_and_one_class_sets(root):
    df = load_train_sets([TrainSet("asv5"), TrainSet("la19")], root)
    with pytest.raises(ValueError, match="weights cover"):
        DatasetMixSampler(df, {"asv5/train": 1.0}, 100)
    bona_only = df[(df.dataset == "asv5") | (df.label == 1)]
    with pytest.raises(ValueError, match="la19/train"):
        DatasetMixSampler(bona_only, {"asv5/train": 1.0, "la19/train": 1.0}, 100)


def test_r4d_config_is_r4_plus_la19():
    r4 = load_config(CONFIG_DIR / "r4_wavlm_asv5_tel.yaml")
    r4d = load_config(CONFIG_DIR / "r4d_wavlm_asv5la19_tel.yaml")
    assert [(s.dataset, s.split) for s in train_set_specs(r4d)] == [("asv5", "train"), ("la19", "train")]
    assert set_weights(train_set_specs(r4d)) is not None
    differing = {k for k in r4.keys() | r4d.keys() if r4.get(k) != r4d.get(k)}
    assert differing == {"run", "train", "train_sets"}
