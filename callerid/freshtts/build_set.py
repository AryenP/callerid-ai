"""Build the fresh-TTS attack set for one system: spoofed speech from a zero-shot TTS the detector never saw.

    python -m callerid.freshtts.build_set --system f5tts_v1 [--corpus asv5] [--split eval] [--n 500] [--seed 0]

Run it from that system's venv (SYSTEMS.md); one invocation drives one backend. For each of ``n`` (reference speaker,
text) pairs it clones the speaker from bona fide corpus audio, resamples to 16 kHz and writes

    <out>/<system>/flac/<utt>.flac          clean, 16 kHz, PCM_16
    <out>/<system>/flac_g711u/<utt>.flac    the same through the G.711 mu-law phone channel
    <out>/<system>/protocol.tsv             utt_id, path, label, attack, speaker, codec (see protocol.py)
    <out>/<system>/manifest.jsonl           one line per utterance: system, version, seed, reference utterances, ...
    <out>/<system>/run.json                 the arguments and backend metadata of the last run
    <out>/refs/min<a>_max<b>/<ref>.wav      references, shared by all systems
    <out>/bonafide_g711u/<utt>.flac         phone-channel copies of the bona fide references

Reference voices come only from the bona fide rows of ASVspoof 2019 LA (VCTK speakers) or ASVspoof 5 (MLS speakers);
there is deliberately no option to pass an arbitrary reference file. Pair selection depends on the corpus, split,
``n`` and ``seed`` but not on the system, so every system clones the same speakers saying the same texts and the
systems can be compared item by item. Generated audio stays under the data root and is never committed.

The run is resumable: utterances already in the manifest with both FLACs on disk are skipped, and failures are
logged to failures.jsonl and retried on the next run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from callerid.aug.telephony import TelephonyAugment
from callerid.data.protocols import data_root
from callerid.data.protocols import load_protocol as load_corpus_protocol

from .backends import BACKENDS, Backend, get_backend
from .protocol import CLEAN, G711U, PROTOCOL_NAME, write_protocol
from .texts import NEUTRAL_SENTENCES

SR = 16000
MAX_CHAIN = 8  # reference utterances a pair may concatenate; enough to pass any min_ref_seconds we would use
REF_GAP_S = 0.2
G711_CHANNEL = {"p": 1.0, "bandpass_p": 0.0, "codec_weights": {"mulaw": 1.0}, "loss_p": 0.0}


@dataclass(frozen=True)
class Pair:
    """One item of the set. ``chain`` is the reference speaker's utterances in the order they are concatenated."""

    index: int
    speaker: str
    chain: tuple[str, ...]
    text_id: int
    text: str
    seed: int


@dataclass
class Summary:
    generated: int = 0
    resumed: int = 0
    failed: list[str] = field(default_factory=list)


def item_seed(seed: int, index: int) -> int:
    """Per-item 31-bit seed that is stable across processes and independent of iteration order."""
    return int(np.random.SeedSequence([seed, index]).generate_state(1)[0] >> 1)


def spoof_utt_id(system: str, index: int) -> str:
    return f"FT_{system}_{index:04d}"


def bonafide_pool(corpus: str, split: str, root: Path | str | None = None) -> pd.DataFrame:
    """Bona fide utterances of one corpus split: the only audio a reference may come from."""
    df = load_corpus_protocol(corpus, split, root)  # type: ignore[arg-type]
    return df.loc[df.key == "bonafide", ["utt_id", "path", "speaker"]].reset_index(drop=True)


def load_texts(path: Path | str | None) -> tuple[str, ...]:
    if path is None:
        return NEUTRAL_SENTENCES
    texts = tuple(line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())
    if not texts:
        raise ValueError(f"{path}: no texts")
    return texts


def select_pairs(pool: pd.DataFrame, texts: tuple[str, ...], n: int, seed: int) -> list[Pair]:
    """Deterministic (speaker, reference chain, text) pairs, round-robin over speakers.

    Speakers are visited in a seeded random order, one item each per round, so ``n`` >= the number of speakers
    covers all of them and no speaker gets more than one item above its share. Within a speaker the utterances are
    walked in a seeded order, each item starting one step further along. Texts are a seeded permutation, cycled.
    Everything is sorted before shuffling, so the row order of ``pool`` does not matter.
    """
    if pool.empty:
        raise ValueError("empty bona fide pool")
    if not texts:
        raise ValueError("no texts")
    rng = np.random.default_rng(seed)
    speakers = sorted(pool.speaker.unique())
    order = [speakers[i] for i in rng.permutation(len(speakers))]
    by_speaker = {s: sorted(g) for s, g in pool.groupby("speaker").utt_id}
    walk = {s: [by_speaker[s][i] for i in rng.permutation(len(by_speaker[s]))] for s in speakers}
    text_order = rng.permutation(len(texts))
    pairs = []
    for i in range(n):
        spk = order[i % len(order)]
        utts = walk[spk]
        start = (i // len(order)) % len(utts)
        chain = tuple(utts[(start + j) % len(utts)] for j in range(min(len(utts), MAX_CHAIN)))
        text_id = int(text_order[i % len(texts)])
        pairs.append(Pair(i, spk, chain, text_id, texts[text_id], item_seed(seed, i)))
    return pairs


def read_mono(path: str) -> np.ndarray:
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    return wave if sr == SR else resample(wave, sr, SR)


def resample(wave: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(wave, dtype=np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(wave, sr_out // g, sr_in // g).astype(np.float32)


def build_reference(
    chain: tuple[str, ...], paths: dict[str, str], min_s: float, max_s: float
) -> tuple[np.ndarray, list[str]]:
    """Concatenate the speaker's utterances (with short gaps) until ``min_s``, then cut at ``max_s``.

    VCTK utterances are often shorter than the 5 s Chatterbox insists on, and F5-TTS cuts references beyond 12 s, so
    every system gets a reference inside [min_s, max_s]. A speaker with too little audio is looped. Returns the wave
    and the utterance ids it actually used.
    """
    gap = np.zeros(round(REF_GAP_S * SR), dtype=np.float32)
    pieces: list[np.ndarray] = []
    used: list[str] = []
    total = 0
    for utt in chain:
        w = read_mono(paths[utt])
        pieces += [w, gap]
        used.append(utt)
        total += len(w) + len(gap)
        if total >= min_s * SR:
            break
    ref = np.concatenate(pieces[:-1])
    if len(ref) < min_s * SR:
        reps = int(np.ceil(min_s * SR / (len(ref) + len(gap))))
        ref = np.concatenate([np.concatenate([ref, gap])] * reps)
    return ref[: int(max_s * SR)], used


def to_16k(wave: np.ndarray, sr: int) -> np.ndarray:
    """Backend output -> 16 kHz float32, rejecting empty or non-finite audio and scaling down only if it clips."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or wave.size == 0:
        raise ValueError(f"backend returned an empty or non-mono waveform, shape {wave.shape}")
    if not np.all(np.isfinite(wave)):
        raise ValueError("backend returned non-finite samples")
    y = resample(wave, int(sr), SR)
    peak = float(np.max(np.abs(y)))
    return y / np.float32(peak) if peak > 1.0 else y


_channel: TelephonyAugment | None = None


def g711_channel(wave16: np.ndarray) -> np.ndarray:
    """Deterministic phone channel: 16k -> 8k, G.711 mu-law encode/decode, 8k -> 16k (callerid.aug, no band-pass)."""
    global _channel
    if _channel is None:
        _channel = TelephonyAugment(G711_CHANNEL)
    return _channel(wave16, np.random.default_rng(0))


def write_flac(path: Path, wave16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.flac")
    sf.write(tmp, wave16, SR, subtype="PCM_16")
    tmp.replace(path)  # a killed run never leaves a truncated file that resume would trust


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    entries = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {e["utt_id"]: e for e in entries}  # the last line per utterance wins


def build_set(
    backend: Backend,
    pairs: list[Pair],
    paths: dict[str, str],
    out: Path,
    *,
    corpus: str,
    split: str,
    min_ref_s: float = 6.0,
    max_ref_s: float = 10.0,
    ref_texts: dict[str, str] | None = None,
    with_bonafide: bool = True,
) -> Summary:
    """Synthesise every pair with an already loaded backend and (re)write the system's protocol."""
    system = backend.name
    sys_dir = out / system
    refs_dir = out / "refs" / f"min{min_ref_s:g}_max{max_ref_s:g}"
    manifest_path = sys_dir / "manifest.jsonl"
    sys_dir.mkdir(parents=True, exist_ok=True)
    done = read_manifest(manifest_path)
    summary = Summary()
    rows_spoof: list[dict] = []
    rows_bona: dict[str, list[dict]] = {}

    for pair in pairs:
        utt = spoof_utt_id(system, pair.index)
        clean, phone = sys_dir / "flac" / f"{utt}.flac", sys_dir / "flac_g711u" / f"{utt}.flac"
        entry = done.get(utt)
        if entry is not None and (entry["seed"], entry["ref_speaker"], entry["text_id"]) != (
            pair.seed,
            pair.speaker,
            pair.text_id,
        ):
            raise ValueError(f"{manifest_path} describes a different set ({utt}); use another --out")
        if entry is not None and clean.exists() and phone.exists():
            summary.resumed += 1
        else:
            try:
                entry = _synthesize_one(backend, pair, utt, paths, refs_dir, min_ref_s, max_ref_s, ref_texts)
                wave16 = entry.pop("_wave16")
                write_flac(clean, wave16)
                write_flac(phone, g711_channel(wave16))
            except Exception as e:  # one bad item must not lose a multi-hour run; it is retried on resume
                _log_failure(sys_dir / "failures.jsonl", utt, e)
                summary.failed.append(utt)
                continue
            entry.update(corpus=corpus, split=split, min_ref_s=min_ref_s, max_ref_s=max_ref_s)
            with open(manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            summary.generated += 1
        rows_spoof += [
            _row(utt, clean, 0, system, pair.speaker, CLEAN),
            _row(f"{utt}-g711u", phone, 0, system, pair.speaker, G711U),
        ]
        if with_bonafide:
            bona = entry["ref_utt_ids"][0]
            if bona not in rows_bona:
                rows_bona[bona] = _bonafide_rows(bona, pair.speaker, paths[bona], out)

    write_protocol(rows_spoof + [r for rows in rows_bona.values() for r in rows], sys_dir / PROTOCOL_NAME)
    return summary


def _synthesize_one(
    backend: Backend,
    pair: Pair,
    utt: str,
    paths: dict[str, str],
    refs_dir: Path,
    min_s: float,
    max_s: float,
    ref_texts: dict[str, str] | None,
) -> dict:
    ref_path, used = _reference_file(pair, paths, refs_dir, min_s, max_s)
    ref_text = (ref_texts or {}).get(ref_path.stem)
    backend.last_info = {}
    t0 = time.perf_counter()
    wave, sr = backend.synthesize(str(ref_path), ref_text, pair.text, pair.seed)
    seconds = time.perf_counter() - t0
    wave16 = to_16k(wave, sr)
    return {
        "utt_id": utt,
        "system": backend.name,
        "model_id": backend.model_id,
        "version": backend.version(),
        "seed": pair.seed,
        "index": pair.index,
        "ref_speaker": pair.speaker,
        "ref_utt_ids": used,
        "ref_file": ref_path.name,
        "text_id": pair.text_id,
        "text": pair.text,
        "native_sr": int(sr),
        "duration_s": round(len(wave16) / SR, 3),
        "synth_s": round(seconds, 3),
        **backend.last_info,
        "_wave16": wave16,
    }


def _reference_file(
    pair: Pair, paths: dict[str, str], refs_dir: Path, min_s: float, max_s: float
) -> tuple[Path, list[str]]:
    wave, used = build_reference(pair.chain, paths, min_s, max_s)
    path = refs_dir / ("__".join(used) + ".wav")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.wav")
        sf.write(tmp, wave, SR, subtype="PCM_16")  # WAV: every backend's loader reads it without ffmpeg quirks
        tmp.replace(path)
    return path, used


def _bonafide_rows(utt: str, speaker: str, src: str, out: Path) -> list[dict]:
    phone = out / "bonafide_g711u" / f"{utt}.flac"
    if not phone.exists():
        write_flac(phone, g711_channel(read_mono(src)))
    return [_row(utt, Path(src), 1, "-", speaker, CLEAN), _row(f"{utt}-g711u", phone, 1, "-", speaker, G711U)]


def _row(utt: str, path: Path, label: int, attack: str, speaker: str, codec: str) -> dict:
    return {
        "utt_id": utt,
        "path": str(Path(path).absolute()),
        "label": label,
        "attack": attack,
        "speaker": speaker,
        "codec": codec,
    }


def _log_failure(path: Path, utt: str, e: Exception) -> None:
    print(f"FAILED {utt}: {type(e).__name__}: {e}", file=sys.stderr)
    with open(path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "utt_id": utt,
                    "error": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc(),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            + "\n"
        )


def _read_ref_texts(path: Path | str | None) -> dict[str, str] | None:
    """Optional TSV ``ref_file_stem<TAB>transcript``; without it, systems that need a transcript run ASR."""
    if path is None:
        return None
    df = pd.read_csv(path, sep="\t", header=None, names=["ref", "text"], dtype=str, keep_default_na=False)
    return dict(zip(df.ref, df.text, strict=True))


def _git_sha() -> str:
    try:
        cwd = Path(__file__).resolve().parent
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--corpus", default="asv5", choices=["asv5", "la19"], help="bona fide reference corpus")
    ap.add_argument("--split", default="eval", choices=["train", "dev", "eval"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=None, help="ASVspoof root (default: $CALLERID_DATA or /data/asvspoof)")
    ap.add_argument("--out", default=None, help="output root (default: <data-root>/freshtts)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--texts", default=None, help="one target sentence per line (default: texts.NEUTRAL_SENTENCES)")
    ap.add_argument("--ref-texts", default=None, help="TSV ref_file_stem<TAB>transcript; default: ASR when needed")
    ap.add_argument("--min-ref-seconds", type=float, default=6.0)
    ap.add_argument("--max-ref-seconds", type=float, default=10.0)
    ap.add_argument("--no-bonafide", action="store_true", help="omit the bona fide reference rows")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0 < args.min_ref_seconds <= args.max_ref_seconds:
        raise SystemExit("need 0 < --min-ref-seconds <= --max-ref-seconds")
    out = Path(args.out) if args.out else data_root(args.data_root) / "freshtts"
    pool = bonafide_pool(args.corpus, args.split, args.data_root)
    pairs = select_pairs(pool, load_texts(args.texts), args.n, args.seed)
    paths = dict(zip(pool.utt_id, pool.path, strict=True))
    missing = sorted({paths[u] for p in pairs for u in p.chain if not Path(paths[u]).is_file()})
    if missing:  # fail before loading a model, and never re-draw pairs around holes (that would break determinism)
        raise SystemExit(
            f"{len(missing)} reference files missing, e.g. {missing[0]}; "
            f"is the {args.corpus}/{args.split} audio fully extracted?"
        )
    backend = get_backend(args.system)
    print(
        f"{args.system}: {len(pairs)} pairs from {pool.speaker.nunique()} {args.corpus}/{args.split} speakers "
        f"-> {out / args.system}"
    )
    backend.load(args.device)
    run = {
        **vars(args),
        "out": str(out),
        "model_id": backend.model_id,
        "version": backend.version(),
        "licence": backend.licence,
        "harness_git": _git_sha(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / args.system).mkdir(parents=True, exist_ok=True)
    (out / args.system / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    summary = build_set(
        backend,
        pairs,
        paths,
        out,
        corpus=args.corpus,
        split=args.split,
        min_ref_s=args.min_ref_seconds,
        max_ref_s=args.max_ref_seconds,
        ref_texts=_read_ref_texts(args.ref_texts),
        with_bonafide=not args.no_bonafide,
    )
    print(f"{args.system}: generated {summary.generated}, resumed {summary.resumed}, failed {len(summary.failed)}")
    return 1 if summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
