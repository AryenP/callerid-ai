import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from callerid.data import check, protocols, splits
from callerid.data.dataset import BalancedEpochSampler, CMDataset, random_crop, repeat_pad
from callerid.data.protocols import COLUMNS, LAYOUT, load_protocol, load_split_list
from callerid.data.splits import allocate_proportional, make_dev_sel

SR = 16000


def write_flac(path: Path, n_samples: int, seed: int) -> np.ndarray:
    wave = np.random.default_rng(seed).uniform(-0.5, 0.5, n_samples).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, SR, subtype="PCM_16")
    return wave


def la19_rows(split: str, n_bona: int, attacks: list[str], per_attack: int) -> list[str]:
    tag = {"train": "T", "dev": "D", "eval": "E"}[split]
    rows = [f"LA_00{i:02d} LA_{tag}_{i:07d} - - bonafide" for i in range(n_bona)]
    k = n_bona
    for a in attacks:
        for _ in range(per_attack):
            rows.append(f"LA_00{k % 7:02d} LA_{tag}_{k:07d} - {a} spoof")
            k += 1
    return rows


def asv5_rows(
    split: str, n_bona: int, attacks: list[str], per_attack: int, codecs: list[str], trailing: bool
) -> list[str]:
    tag = {"train": "T", "dev": "D", "eval": "E"}[split]
    tmp = " -" if trailing else ""
    rows = [
        f"{tag}_{i:04d}\t{tag}_{i:010d}\t{'M' if i % 2 else 'F'}\t-\t0\t-\t-\tbonafide\tbonafide{tmp}"
        for i in range(n_bona)
    ]
    k = n_bona
    for a in attacks:
        for j in range(per_attack):
            codec = codecs[j % len(codecs)]
            q = "-" if codec == "-" else str(j % 3)
            rows.append(
                f"{tag}_{k % 5:04d}\t{tag}_{k:010d}\tF\t{codec}\t{q}\t{tag}_0000000000\tAC{1 + j % 3}\t{a}\tspoof{tmp}"
            )
            k += 1
    return rows


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Both datasets in the real on-disk layout, with FLACs of mixed length for la19 and asv5 train."""
    root = tmp_path_factory.mktemp("asvspoof")
    la = LAYOUT["la19"]
    pdir = root / la.protocol_dirs[0]
    pdir.mkdir(parents=True)
    spec = {
        "train": (4, ["A01", "A02", "A03", "A04"], 3),
        "dev": (3, ["A05", "A06"], 2),
        "eval": (2, ["A07", "A19"], 2),
    }
    for split, (nb, attacks, per) in spec.items():
        rows = la19_rows(split, nb, attacks, per)
        (pdir / la.protocol_files[split]).write_text("\n".join(rows) + "\n")
        for i, row in enumerate(rows):
            utt = row.split()[1]
            n = [SR // 10, SR * 2, SR * 5, 1000][i % 4]
            write_flac(root / la.audio_dirs[split] / f"{utt}.flac", n, seed=i)

    a5 = LAYOUT["asv5"]
    pdir = root / a5.protocol_dirs[0]
    pdir.mkdir(parents=True)
    header = "\t".join(protocols.ASV5_FIELDS)
    train = asv5_rows("train", 6, ["A01", "A02", "A03"], 4, ["-"], trailing=True)
    dev = asv5_rows("dev", 5, ["A09", "A10"], 3, ["-"], trailing=False)
    ev = asv5_rows("eval", 4, ["A17", "A18"], 6, ["C00", "C01", "C11"], trailing=True)
    (pdir / a5.protocol_files["train"]).write_text(header + "\n" + "\n".join(train) + "\n")
    (pdir / a5.protocol_files["dev"]).write_text("\n".join(dev) + "\n")
    (pdir / a5.protocol_files["eval"]).write_text("\n".join(ev) + "\n")
    for i, row in enumerate(train):
        write_flac(root / a5.audio_dirs["train"] / f"{row.split()[1]}.flac", SR * 3, seed=100 + i)
    return root


def test_la19_protocol(root):
    df = load_protocol("la19", "train", root)
    assert list(df.columns) == COLUMNS
    assert len(df) == 4 + 4 * 3
    assert df["key"].value_counts().to_dict() == {"spoof": 12, "bonafide": 4}
    assert (df["label"] == (df["key"] == "bonafide").astype(int)).all()
    assert df.loc[df.label == 1, "attack"].eq("-").all()
    assert sorted(df.loc[df.label == 0, "attack"].unique()) == ["A01", "A02", "A03", "A04"]
    assert (df["codec"] == "C00").all() and (df["codec_q"] == "-").all() and (df["gender"] == "-").all()
    assert (df["dataset"] == "la19").all() and (df["split"] == "train").all()
    assert all(Path(p).is_absolute() and Path(p).is_file() for p in df["path"])
    assert df["path"].iloc[0].endswith("ASVspoof2019_LA_train/flac/LA_T_0000000.flac")
    assert load_protocol("la19", "eval", root)["attack"].isin(["-", "A07", "A19"]).all()


def test_asv5_protocol_train_dev_eval(root):
    train = load_protocol("asv5", "train", root)
    assert list(train.columns) == COLUMNS
    assert len(train) == 6 + 3 * 4
    assert (train["codec"] == "C00").all()
    assert set(train["gender"]) == {"M", "F"}
    assert train.loc[train.label == 1, "attack"].eq("-").all()
    assert sorted(train.loc[train.label == 0, "attack"].unique()) == ["A01", "A02", "A03"]
    assert train["path"].iloc[0].endswith("5/flac_T/T_0000000000.flac")

    dev = load_protocol("asv5", "dev", root)
    assert len(dev) == 5 + 2 * 3
    assert dev["path"].iloc[0].endswith("5/flac_D/D_0000000000.flac")
    assert (dev["codec"] == "C00").all()

    ev = load_protocol("asv5", "eval", root)
    assert len(ev) == 4 + 2 * 6
    assert ev["path"].iloc[0].endswith("5/flac_E_eval/E_0000000000.flac")
    assert set(ev.loc[ev.label == 0, "codec"]) == {"C00", "C01", "C11"}
    assert set(ev.loc[ev.label == 1, "codec"]) == {"C00"}
    assert set(ev.loc[ev.codec == "C01", "codec_q"]) <= {"0", "1", "2"}


def test_asv5_protocol_found_in_flat_layout(root, tmp_path):
    flat = tmp_path / "flat"
    src = root / LAYOUT["asv5"].protocol_dirs[0] / LAYOUT["asv5"].protocol_files["dev"]
    dst = flat / "5" / LAYOUT["asv5"].protocol_files["dev"]
    dst.parent.mkdir(parents=True)
    dst.write_bytes(src.read_bytes())
    assert len(load_protocol("asv5", "dev", flat)) == 11


def test_protocol_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="la19/train"):
        load_protocol("la19", "train", tmp_path)
    with pytest.raises(ValueError, match="unknown dataset"):
        load_protocol("asv2021", "train", tmp_path)
    bad = tmp_path / LAYOUT["la19"].protocol_dirs[0]
    bad.mkdir(parents=True)
    (bad / LAYOUT["la19"].protocol_files["dev"]).write_text("LA_0001 LA_D_1 - - genuine\n")
    with pytest.raises(ValueError, match="genuine"):
        load_protocol("la19", "dev", tmp_path)


def test_root_from_env(root, monkeypatch):
    monkeypatch.setenv("CALLERID_DATA", str(root))
    assert len(load_protocol("la19", "dev", None)) == 3 + 2 * 2
    assert protocols.data_root().is_absolute()


def test_load_split_list(tmp_path):
    (tmp_path / "dev_sel.txt").write_text("D_01\n\nD_02 \nD_03\n")
    assert load_split_list("dev_sel", tmp_path) == ["D_01", "D_02", "D_03"]


def test_repeat_pad_and_random_crop():
    short = np.arange(5, dtype=np.float32)
    assert repeat_pad(short, 12).tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
    long = np.arange(100, dtype=np.float32)
    assert repeat_pad(long, 10).tolist() == list(range(10))
    rng = np.random.default_rng(0)
    crop = random_crop(long, 10, rng)
    assert crop.shape == (10,) and np.all(np.diff(crop) == 1)
    assert random_crop(short, 12, rng).shape == (12,)
    assert random_crop(long, 100, rng).tolist() == long.tolist()


def test_dataset_score_mode(root):
    df = load_protocol("la19", "train", root)
    ds = CMDataset(df, "score", n_samples=SR)
    assert len(ds) == len(df)
    for i in range(len(ds)):
        item = ds[i]
        assert item["wave"].shape == (SR,) and item["wave"].dtype == torch.float32
        assert item["label"] == df["label"].iloc[i] and item["utt_id"] == df["utt_id"].iloc[i]
    raw, _ = sf.read(df["path"].iloc[1], dtype="float32")
    assert np.array_equal(ds[1]["wave"].numpy(), raw[:SR])
    short, _ = sf.read(df["path"].iloc[3], dtype="float32")
    assert np.array_equal(ds[3]["wave"].numpy(), np.tile(short, SR // len(short) + 1)[:SR])
    assert np.array_equal(ds[0]["wave"].numpy(), ds[0]["wave"].numpy())


def test_dataset_train_mode_is_deterministic_and_varies(root):
    df = load_protocol("la19", "train", root)
    calls = []

    def augment(wave, rng):
        calls.append(rng)
        return wave * rng.uniform(0.5, 1.0)

    a = CMDataset(df, "train", n_samples=SR, augment=augment, seed=1)
    b = CMDataset(df, "train", n_samples=SR, augment=augment, seed=1)
    assert torch.equal(a[2]["wave"], b[2]["wave"])
    assert a[2]["wave"].shape == (SR,)
    assert all(isinstance(r, np.random.Generator) for r in calls)
    assert not torch.equal(a[2]["wave"], a[6]["wave"])
    before = a[2]["wave"].clone()
    a.set_epoch(1)
    assert not torch.equal(before, a[2]["wave"])
    c = CMDataset(df, "train", n_samples=SR, augment=augment, seed=2)
    assert not torch.equal(before, c[2]["wave"])
    plain = CMDataset(df, "train", n_samples=SR, seed=1)
    assert plain[2]["wave"].abs().max() <= 0.5
    assert plain[0]["wave"].shape == (SR,)


def test_dataset_workers_match_single_process(root):
    df = load_protocol("la19", "train", root)
    ds = CMDataset(
        df, "train", n_samples=SR // 2, augment=lambda w, rng: w + rng.normal(0, 0.01, w.shape).astype(np.float32)
    )
    single = torch.cat([b["wave"] for b in DataLoader(ds, batch_size=4, num_workers=0)])
    multi = torch.cat([b["wave"] for b in DataLoader(ds, batch_size=4, num_workers=2)])
    assert torch.equal(single, multi)


def protocol_frame(n_bona: int, spoof_per_attack: dict[str, int]) -> pd.DataFrame:
    rows = [(f"B{i:04d}", "bonafide", 1, "-") for i in range(n_bona)]
    for a, n in spoof_per_attack.items():
        rows += [(f"S{a}_{i:04d}", "spoof", 0, a) for i in range(n)]
    df = pd.DataFrame(rows, columns=["utt_id", "key", "label", "attack"])
    df["path"] = df["utt_id"] + ".flac"
    df["codec"] = "C00"
    return df


def test_balanced_sampler_balance_and_spread():
    df = protocol_frame(300, {"A01": 1000, "A02": 1000, "A03": 1000, "A04": 80})
    sampler = BalancedEpochSampler(df, n_per_epoch=40000, seed=0)
    idx = list(sampler)
    assert len(idx) == len(sampler) == 600
    labels = df["label"].to_numpy()[idx]
    assert labels.sum() == 300 and len(set(np.flatnonzero(labels == 1))) == 300
    assert set(np.array(idx)[labels == 1]) == set(range(300))
    attacks = df["attack"].to_numpy()[idx][labels == 0]
    counts = pd.Series(attacks).value_counts()
    assert set(counts.index) == {"A01", "A02", "A03", "A04"}
    assert counts.max() - counts.min() <= 1 and counts.sum() == 300
    spoof_idx = np.array(idx)[labels == 0]
    assert len(set(spoof_idx)) == len(spoof_idx)
    assert idx != sorted(idx)


def test_balanced_sampler_epochs_and_cap():
    df = protocol_frame(300, {"A01": 400, "A02": 400})
    sampler = BalancedEpochSampler(df, n_per_epoch=40000, seed=0)
    e0 = list(sampler)
    assert list(sampler) == e0
    sampler.set_epoch(1)
    e1 = list(sampler)
    assert e1 != e0
    assert set(np.array(e0)[df["label"].to_numpy()[e0] == 0]) != set(np.array(e1)[df["label"].to_numpy()[e1] == 0])
    assert list(BalancedEpochSampler(df, n_per_epoch=40000, seed=1)) != e0

    capped = BalancedEpochSampler(df, n_per_epoch=100, seed=0)
    idx = list(capped)
    assert len(idx) == 100 and df["label"].to_numpy()[idx].sum() == 50

    tiny = BalancedEpochSampler(protocol_frame(50, {"A01": 10, "A02": 100}), n_per_epoch=1000)
    idx = list(tiny)
    assert len(idx) == 100 and all(0 <= i < 160 for i in idx)


def test_allocate_proportional():
    assert allocate_proportional(np.array([50, 30, 20]), 10).tolist() == [5, 3, 2]
    assert allocate_proportional(np.array([1, 1, 1]), 10).tolist() == [1, 1, 1]
    alloc = allocate_proportional(np.array([1000, 1000, 10, 7]), 500)
    assert alloc.sum() == 500 and alloc[2] <= 10 and alloc[3] <= 7
    alloc = allocate_proportional(np.array([3, 3, 3]), 7)
    assert alloc.tolist() == [3, 2, 2]


def test_make_dev_sel_stratified_and_deterministic():
    df = protocol_frame(2000, {"A09": 3000, "A10": 1500, "A11": 500, "A12": 20})
    sel = make_dev_sel(df, n=1400, seed=0)
    assert len(sel) == 1400 and sel == sorted(sel) and len(set(sel)) == 1400
    chosen = df.set_index("utt_id").loc[sel]
    counts = chosen.groupby(["attack", "key"]).size()
    expected = df.groupby(["attack", "key"]).size() * 1400 / len(df)
    assert ((counts - expected).abs() <= 1).all()
    assert make_dev_sel(df.sample(frac=1, random_state=3), n=1400, seed=0) == sel
    assert make_dev_sel(df, n=1400, seed=1) != sel
    assert make_dev_sel(df, n=10**6) == sorted(df["utt_id"])


def test_check_reports_counts_and_missing(root, tmp_path, capsys):
    report = check.main(["--root", str(root), "--out", str(tmp_path / "data.json"), "--files", "5"])
    la = report["datasets"]["la19"]["train"]
    assert la["status"] == "ok" and la["n"] == 16 and la["by_key"] == {"bonafide": 4, "spoof": 12}
    assert la["by_attack"] == {"-": 4, "A01": 3, "A02": 3, "A03": 3, "A04": 3}
    assert la["files_checked"] == 5 and la["files_found"] == 5
    ev = report["datasets"]["asv5"]["eval"]
    assert ev["by_codec"] == {"C00": 8, "C01": 4, "C11": 4} and ev["files_found"] == 0
    assert json.loads((tmp_path / "data.json").read_text()) == report
    out = capsys.readouterr().out
    assert "la19/train" in out and "A01:3" in out

    empty = check.main(["--root", str(tmp_path / "nothing"), "--out", str(tmp_path / "empty.json")])
    assert all(r["status"] == "missing" for d in empty["datasets"].values() for r in d.values())
    assert "missing" in capsys.readouterr().out


def test_splits_cli_writes_sorted_list(root, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CALLERID_DATA", str(root))
    out = tmp_path / "dev_sel.txt"
    splits.main(["--n", "6", "--out", str(out)])
    ids = out.read_text().split()
    assert len(ids) == 6 and ids == sorted(ids)
    assert load_split_list("dev_sel", tmp_path) == ids
    assert "bonafide" in capsys.readouterr().out
