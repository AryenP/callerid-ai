"""Write audio examples and a spectrogram grid for the telephony augmentation.

    python scripts/aug_demo.py                      # 6 bona fide LA19 train files if present, else synthetic
    python scripts/aug_demo.py --in a.flac b.wav    # your own files (up to 6)
    python scripts/aug_demo.py --synthetic

Outputs results/audio_examples/{clean,mulaw,gsm_loss5,rawboost,full_chain}_<k>.wav
and results/plots/aug_examples.png.  Every variant is forced on (p = 1) so the
plot shows the effect of each stage; the training config draws them randomly.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from callerid.aug import ffmpeg_codecs  # noqa: E402
from callerid.aug.rawboost import RawBoostAugment  # noqa: E402
from callerid.aug.telephony import DEFAULT_AUG, TelephonyAugment, build_augment  # noqa: E402

SR = 16000
MAX_SECONDS = 4.0
MAX_INPUTS = 6


def data_root() -> Path:
    return Path(os.environ.get("CALLERID_DATA", Path.home() / "data" / "asvspoof"))


def default_inputs() -> list[Path]:
    la = data_root() / "2019" / "LA"
    protocol = la / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"
    flac_dir = la / "ASVspoof2019_LA_train" / "flac"
    if not (protocol.is_file() and flac_dir.is_dir()):
        return []
    bona = sorted(line.split()[1] for line in protocol.read_text().splitlines() if line.split()[-1] == "bonafide")
    if not bona:
        return []
    picks = [bona[(i * len(bona)) // MAX_INPUTS] for i in range(MAX_INPUTS)]
    return [flac_dir / f"{utt}.flac" for utt in picks]


def synthetic_inputs(n: int, seed: int = 0) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * MAX_SECONDS)) / SR
    out = []
    for k in range(n):
        f0 = rng.uniform(95, 230) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * t))
        phase = 2 * np.pi * np.cumsum(f0) / SR
        harmonics = sum(np.sin(h * phase) / h for h in range(1, 40))
        formant = np.exp(-0.5 * ((np.fft.rfftfreq(t.size, 1 / SR) - rng.uniform(500, 2500)) / 400) ** 2)
        harmonics = np.fft.irfft(np.fft.rfft(harmonics) * (0.3 + formant), n=t.size)
        syllables = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2.5, 4.5) * t + rng.uniform(0, 6.28)) ** 2
        x = harmonics * syllables + 0.01 * rng.standard_normal(t.size)
        out.append((f"synthetic_{k}", (0.6 * x / np.max(np.abs(x))).astype(np.float32)))
    return out


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x[: int(SR * MAX_SECONDS)]


def variants() -> dict[str, callable]:
    gsm_ok = ffmpeg_codecs.codec_available("gsm")
    lossy_codec = "gsm" if gsm_ok else "alaw"
    if not gsm_ok:
        print("ffmpeg libgsm encoder not found; the loss example uses A-law instead", file=sys.stderr)
    full_cfg = {
        **DEFAULT_AUG,
        "telephony": {**DEFAULT_AUG["telephony"], "p": 1.0},
        "rawboost": {**DEFAULT_AUG["rawboost"], "p": 1.0},
    }
    return {
        "clean": lambda x, rng: x,
        "mulaw": TelephonyAugment({"p": 1.0, "bandpass_p": 0.0, "codec_weights": {"mulaw": 1.0}, "loss_p": 0.0}),
        f"{lossy_codec}_loss5": TelephonyAugment({
            "p": 1.0, "bandpass_p": 1.0, "codec_weights": {lossy_codec: 1.0}, "loss_p": 1.0,
            "loss_rate": [0.05, 0.05], "burst": [2.0, 2.0], "conceal_repeat_p": 1.0,
        }),
        "rawboost": RawBoostAugment({"algo": 5}),
        "full_chain": build_augment(full_cfg),
    }


def log_spectrogram(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.signal import stft

    f, t, z = stft(x, fs=SR, nperseg=512, noverlap=384, window="hann")
    db = 20 * np.log10(np.abs(z) + 1e-6)
    return f, t, db


def plot_grid(examples: list[tuple[str, dict[str, np.ndarray]]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(examples[0][1])
    fig, axes = plt.subplots(len(examples), len(names), figsize=(3.2 * len(names), 2.3 * len(examples)), squeeze=False)
    for r, (label, outs) in enumerate(examples):
        ref_max = 20 * np.log10(np.abs(np.fft.rfft(outs["clean"])).max() / 256 + 1e-6)
        for c, name in enumerate(names):
            f, t, db = log_spectrogram(outs[name])
            ax = axes[r, c]
            ax.imshow(db, origin="lower", aspect="auto", extent=(t[0], t[-1], f[0] / 1000, f[-1] / 1000),
                      vmin=ref_max - 90, vmax=ref_max, cmap="magma", interpolation="nearest")
            if r == 0:
                ax.set_title(name.replace("_", " "))
            if c == 0:
                ax.set_ylabel(f"{label}\nkHz", fontsize=8)
            else:
                ax.set_yticklabels([])
            if r == len(examples) - 1:
                ax.set_xlabel("s")
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=7)
    fig.suptitle("Telephony augmentation: log-magnitude STFT (512-point Hann, 8 ms hop)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inputs", nargs="*", type=Path, default=None, help="wav/flac files (<= 6)")
    ap.add_argument("--synthetic", action="store_true", help="use generated voice-like signals")
    ap.add_argument("--out", type=Path, default=ROOT / "results", help="results directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import soundfile as sf

    if args.inputs:
        paths = args.inputs[:MAX_INPUTS]
        inputs = [(p.stem, load_audio(p)) for p in paths]
    elif not args.synthetic and (paths := default_inputs()):
        inputs = [(p.stem, load_audio(p)) for p in paths]
    else:
        if not args.synthetic:
            print(f"no ASVspoof 2019 LA data under {data_root()}; using synthetic audio", file=sys.stderr)
        inputs = synthetic_inputs(MAX_INPUTS, args.seed)

    audio_dir = args.out / "audio_examples"
    audio_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    for k, (label, x) in enumerate(inputs):
        outs = {}
        for name, fn in variants().items():
            y = fn(x, np.random.default_rng(args.seed * 1000 + k))
            sf.write(audio_dir / f"{name}_{k}.wav", y, SR, subtype="PCM_16")
            outs[name] = y
        examples.append((label, outs))
        print(f"[{k}] {label}: {len(x) / SR:.2f} s -> {', '.join(outs)}")

    png = args.out / "plots" / "aug_examples.png"
    plot_grid(examples, png)
    print(f"wrote {len(examples) * len(examples[0][1])} wavs to {audio_dir} and {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
