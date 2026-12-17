import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from callerid.data.protocols import COLUMNS as REPO_COLUMNS
from callerid.freshtts import build_set as bs
from callerid.freshtts import protocol
from callerid.freshtts.backends import BACKENDS, SineBackend, get_backend
from callerid.freshtts.texts import NEUTRAL_SENTENCES

SR = 16000
UTT_S = 2.5
REAL_BACKENDS = {"chatterbox_turbo": "chatterbox", "f5tts_v1": "f5_tts", "qwen3tts_17b": "qwen_tts"}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A miniature ASVspoof 2019 LA eval split: 3 speakers x 3 bona fide utterances plus 2 spoofed ones."""
    root = tmp_path / "asvspoof"
    proto = root / "2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
    flac = root / "2019/LA/ASVspoof2019_LA_eval/flac"
    proto.parent.mkdir(parents=True)
    flac.mkdir(parents=True)
    rng = np.random.default_rng(0)
    lines = []
    for s in range(3):
        for u in range(3):
            utt = f"LA_E_{s}{u:06d}"
            lines.append(f"LA_00{s}0 {utt} - - bonafide")
            sf.write(flac / f"{utt}.flac", 0.1 * rng.standard_normal(int(UTT_S * SR)), SR, subtype="PCM_16")
    for k in range(2):
        utt = f"LA_E_9{k:06d}"
        lines.append(f"LA_0000 {utt} - A07 spoof")
        sf.write(flac / f"{utt}.flac", 0.1 * rng.standard_normal(SR), SR, subtype="PCM_16")
    proto.write_text("\n".join(lines) + "\n")
    return root


def synthetic_pool(n_speakers: int = 5, max_utts: int = 4) -> pd.DataFrame:
    rows = [(f"U{s}_{u}", f"/x/U{s}_{u}.flac", f"S{s}") for s in range(n_speakers) for u in range(1 + s % max_utts)]
    return pd.DataFrame(rows, columns=["utt_id", "path", "speaker"])


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    err = test.astype(np.float64) - ref.astype(np.float64)
    return 10 * np.log10(np.sum(ref.astype(np.float64) ** 2) / max(np.sum(err**2), 1e-20))


def test_adapters_import_without_their_dependencies():
    code = (
        "import sys; from callerid.freshtts import backends as b; [b.get_backend(n) for n in b.BACKENDS]; "
        "print(sorted(m for m in ('chatterbox', 'f5_tts', 'qwen_tts', 'torch', 'transformers') if m in sys.modules))"
    )
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
    assert set(REAL_BACKENDS) | {"sine"} == set(BACKENDS)


@pytest.mark.parametrize("name", sorted(REAL_BACKENDS))
def test_load_without_the_package_points_to_its_venv(name):
    if importlib.util.find_spec(REAL_BACKENDS[name]) is not None:
        pytest.skip(f"{REAL_BACKENDS[name]} is installed here")
    backend = get_backend(name)
    assert backend.version() == "not-installed"
    with pytest.raises(ImportError, match="SYSTEMS.md"):
        backend.load("cpu")


def test_unknown_system_is_rejected():
    with pytest.raises(ValueError, match="unknown system"):
        get_backend("nope")


def test_pair_selection_is_deterministic_and_ignores_row_order():
    pool = synthetic_pool()
    a = bs.select_pairs(pool, NEUTRAL_SENTENCES, 20, seed=3)
    assert a == bs.select_pairs(pool.sample(frac=1.0, random_state=1), NEUTRAL_SENTENCES, 20, seed=3)
    assert a != bs.select_pairs(pool, NEUTRAL_SENTENCES, 20, seed=4)


def test_pair_selection_round_robins_speakers_and_keeps_chains_within_a_speaker():
    pool = synthetic_pool(n_speakers=5)
    speaker_of = dict(zip(pool.utt_id, pool.speaker, strict=True))
    pairs = bs.select_pairs(pool, NEUTRAL_SENTENCES, 12, seed=0)
    counts = pd.Series([p.speaker for p in pairs]).value_counts()
    assert set(counts.index) == set(pool.speaker) and set(counts) <= {2, 3}
    for p in pairs:
        assert {speaker_of[u] for u in p.chain} == {p.speaker}
        assert len(p.chain) == len(set(p.chain)) == (pool.speaker == p.speaker).sum()
    first = {}
    for p in pairs:  # consecutive items of one speaker start from different references while it has enough
        first.setdefault(p.speaker, []).append(p.chain[0])
    for spk, starts in first.items():
        n_utts = (pool.speaker == spk).sum()
        assert len(set(starts)) == min(len(starts), n_utts)
    assert [p.index for p in pairs] == list(range(12))
    assert len({p.text_id for p in pairs}) == 12 and all(p.text == NEUTRAL_SENTENCES[p.text_id] for p in pairs)
    assert len({p.seed for p in pairs}) == 12


def test_item_seed_is_stable_and_31_bit():
    assert bs.item_seed(0, 5) == bs.item_seed(0, 5)
    assert len({bs.item_seed(s, i) for s in range(3) for i in range(50)}) == 150
    assert all(0 <= bs.item_seed(7, i) < 2**31 for i in range(100))


@pytest.mark.parametrize("sr", [24000, 22050, 44100, 16000])
def test_backend_output_is_resampled_to_16k(sr):
    t = np.arange(sr) / sr
    y = bs.to_16k((0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr)
    assert y.dtype == np.float32 and abs(len(y) - SR) <= 1
    spectrum = np.abs(np.fft.rfft(y))
    assert abs(np.fft.rfftfreq(len(y), 1 / SR)[np.argmax(spectrum)] - 440.0) < 2.0


def test_backend_output_is_validated_and_never_clips():
    with pytest.raises(ValueError, match="empty"):
        bs.to_16k(np.zeros(0, np.float32), 24000)
    with pytest.raises(ValueError, match="non-finite"):
        bs.to_16k(np.array([0.1, np.nan], np.float32), SR)
    loud = bs.to_16k(np.full(SR, 2.0, np.float32), SR)
    assert np.max(np.abs(loud)) == pytest.approx(1.0)


def test_reference_reaches_min_length_and_is_cut_at_max(corpus):
    pool = bs.bonafide_pool("la19", "eval", corpus)
    paths = dict(zip(pool.utt_id, pool.path, strict=True))
    chain = tuple(pool[pool.speaker == "LA_0010"].utt_id)
    ref, used = bs.build_reference(chain, paths, min_s=6.0, max_s=10.0)
    assert used == list(chain)  # 2.5 + 0.2 + 2.5 < 6 s, the third utterance is needed
    assert len(ref) == round((3 * UTT_S + 2 * bs.REF_GAP_S) * SR)
    ref, used = bs.build_reference(chain, paths, min_s=4.0, max_s=4.5)
    assert used == list(chain[:2]) and len(ref) == 4.5 * SR
    ref, used = bs.build_reference(chain[:1], paths, min_s=6.0, max_s=10.0)  # too little audio: looped
    assert used == list(chain[:1]) and len(ref) >= 6.0 * SR


def run_cli(corpus: Path, out: Path, n: int) -> int:
    return bs.main(["--system", "sine", "--corpus", "la19", "--split", "eval", "--n", str(n), "--device", "cpu",
                    "--data-root", str(corpus), "--out", str(out)])  # fmt: skip


def test_cli_writes_audio_protocol_and_manifest(corpus, tmp_path):
    out = tmp_path / "out"
    assert run_cli(corpus, out, n=7) == 0
    sys_dir = out / "sine"
    df = pd.read_csv(sys_dir / "protocol.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert tuple(df.columns) == protocol.COLUMNS

    spoof, bona = df[df.label == "0"], df[df.label == "1"]
    assert len(spoof) == 2 * 7 and set(spoof.attack) == {"sine"}
    assert set(spoof.codec) == {protocol.CLEAN, protocol.G711U} and set(bona.codec) == set(spoof.codec)
    bona_ids = set(bs.bonafide_pool("la19", "eval", corpus).utt_id)
    assert set(bona[bona.codec == protocol.CLEAN].utt_id) <= bona_ids  # references only, never corpus spoofs
    assert set(bona.attack) == {"-"} and df.utt_id.is_unique
    for path in df.path:
        assert Path(path).is_absolute() and sf.info(path).samplerate == SR

    manifest = [json.loads(line) for line in (sys_dir / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 7
    for m in manifest:
        for key in ("system", "model_id", "version", "seed", "ref_utt_ids", "ref_speaker", "text", "native_sr"):
            assert key in m
        assert m["system"] == "sine" and m["native_sr"] == 24000 and m["corpus"] == "la19"
        assert set(m["ref_utt_ids"]) <= bona_ids
        native = round(len(m["text"]) * 0.02 * 24000)
        expected = -(-native * 2 // 3)  # resample_poly(up=2, down=3) keeps ceil(n * 2 / 3) samples
        assert sf.info(sys_dir / "flac" / f"{m['utt_id']}.flac").frames == expected
    assert (sys_dir / "run.json").exists()

    utt = manifest[0]["utt_id"]
    clean, _ = sf.read(sys_dir / "flac" / f"{utt}.flac", dtype="float32")
    phone, _ = sf.read(sys_dir / "flac_g711u" / f"{utt}.flac", dtype="float32")
    assert len(phone) == len(clean) and 20.0 < snr_db(clean[800:-800], phone[800:-800]) < 60.0

    loaded = protocol.load_protocol(out)
    assert list(loaded.columns) == REPO_COLUMNS and set(loaded.dataset) == {"freshtts"}
    assert (loaded.key == loaded.label.map({1: "bonafide", 0: "spoof"})).all()
    assert len(protocol.load_protocol(out, codec=protocol.G711U)) == len(df) // 2


class CountingSine(SineBackend):
    def __init__(self, fail_index: int | None = None):
        super().__init__()
        self.calls = 0
        self.fail_seed = None if fail_index is None else bs.item_seed(0, fail_index)

    def synthesize(self, ref_wav, ref_text, text, seed):
        self.calls += 1
        if seed == self.fail_seed:
            raise RuntimeError("simulated CUDA out of memory")
        return super().synthesize(ref_wav, ref_text, text, seed)


def build(corpus: Path, out: Path, backend: SineBackend, n: int = 6) -> bs.Summary:
    pool = bs.bonafide_pool("la19", "eval", corpus)
    pairs = bs.select_pairs(pool, NEUTRAL_SENTENCES, n, seed=0)
    paths = dict(zip(pool.utt_id, pool.path, strict=True))
    return bs.build_set(backend, pairs, paths, out, corpus="la19", split="eval")


def test_rerun_resumes_instead_of_regenerating(corpus, tmp_path):
    out = tmp_path / "out"
    first = CountingSine()
    assert build(corpus, out, first).generated == 6 and first.calls == 6
    proto = (out / "sine" / "protocol.tsv").read_text()

    again = CountingSine()
    summary = build(corpus, out, again)
    assert (summary.generated, summary.resumed, again.calls) == (0, 6, 0)
    assert (out / "sine" / "protocol.tsv").read_text() == proto

    (out / "sine" / "flac" / "FT_sine_0002.flac").unlink()
    third = CountingSine()
    assert build(corpus, out, third).generated == 1 and third.calls == 1
    assert (out / "sine" / "protocol.tsv").read_text() == proto


def test_failed_item_is_logged_left_out_and_retried(corpus, tmp_path):
    out = tmp_path / "out"
    summary = build(corpus, out, CountingSine(fail_index=3))
    assert summary.failed == ["FT_sine_0003"] and summary.generated == 5
    failure = json.loads((out / "sine" / "failures.jsonl").read_text().splitlines()[0])
    assert failure["utt_id"] == "FT_sine_0003" and "out of memory" in failure["error"]
    assert "FT_sine_0003" not in (out / "sine" / "protocol.tsv").read_text()

    retry = CountingSine()
    summary = build(corpus, out, retry)
    assert (summary.generated, summary.resumed, retry.calls, summary.failed) == (1, 5, 1, [])
    assert "FT_sine_0003" in (out / "sine" / "protocol.tsv").read_text()


def test_resume_refuses_an_output_dir_built_for_different_pairs(corpus, tmp_path):
    out = tmp_path / "out"
    build(corpus, out, CountingSine())
    pool = bs.bonafide_pool("la19", "eval", corpus)
    other = bs.select_pairs(pool, NEUTRAL_SENTENCES, 6, seed=1)
    with pytest.raises(ValueError, match="different set"):
        bs.build_set(
            CountingSine(), other, dict(zip(pool.utt_id, pool.path, strict=True)), out, corpus="la19", split="eval"
        )


def test_repo_loader_reads_generated_protocols(tmp_path):
    from callerid.data.protocols import COLUMNS
    from callerid.data.protocols import load_protocol as repo_load
    from callerid.freshtts.protocol import PROTOCOL_NAME

    d = tmp_path / "freshtts" / "sine"
    d.mkdir(parents=True)
    (d / PROTOCOL_NAME).write_text(
        "utt_id\tpath\tlabel\tattack\tspeaker\tcodec\n"
        "sine_0000\t/x/sine_0000.flac\t0\tsine\tspk1\tC00\n"
        "ref_0000\t/x/ref_0000.flac\t1\t-\tspk1\tC00\n"
    )
    df = repo_load("freshtts", "eval", root=tmp_path)
    assert list(df.columns) == COLUMNS
    assert df.label.tolist() == [0, 1] and set(df.dataset) == {"freshtts"}

