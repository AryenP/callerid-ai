"""Parity check against the official ASVspoof 5 evaluation package (track 1 metrics).

The package is not vendored. Point ASVSPOOF5_PKG at a clone's evaluation-package/ directory
(https://github.com/asvspoof-challenge/asvspoof5). Its CLI is

    python evaluation.py --m t1 --cm <scores.tsv> --cm_keys <keys.tsv>

with tab-separated, headered files: scores `filename<TAB>cm-score`, keys `filename<TAB>cm-label`
(bonafide|spoof). It writes track1_result.txt into the working directory and prints the four
metrics; this module runs it in a temporary directory and parses that file.

Usage:
    python -m callerid.eval.official_check --scores scores/<run>/eval.tsv --key <protocol.tsv>
    python -m callerid.eval.official_check --synthetic 20000
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

DEFAULT_PKG = Path.home() / "src/asvspoof5/evaluation-package"
METRIC_NAMES = ("min_dcf", "eer", "cllr", "act_dcf")
_RESULT_PATTERNS = {
    "min_dcf": re.compile(r"min DCF\s*=\s*([-+0-9.eE]+)"),
    "eer": re.compile(r"EER\s*=\s*([-+0-9.eE]+)\s*%"),
    "cllr": re.compile(r"CLLR\s*=\s*([-+0-9.eE]+)\s*bits"),
    "act_dcf": re.compile(r"actDCF\s*=\s*([-+0-9.eE]+)"),
}


def package_dir(pkg: Path | str | None = None) -> Path:
    path = Path(pkg or os.environ.get("ASVSPOOF5_PKG") or DEFAULT_PKG)
    if not (path / "evaluation.py").is_file():
        raise FileNotFoundError(
            f"official evaluation package not found at {path}; clone "
            "https://github.com/asvspoof-challenge/asvspoof5 and set ASVSPOOF5_PKG to its evaluation-package/ directory"
        )
    return path


def read_scores(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(
        path, sep="\t", header=0, usecols=["utt_id", "score"], dtype={"utt_id": str, "score": np.float64}
    )


def read_keys(path: Path | str) -> pd.DataFrame:
    """utt_id/key table from either our protocol TSV or the official key format (filename/cm-label)."""
    df = pd.read_csv(path, sep="\t", header=0, dtype=str)
    df = df.rename(columns={"filename": "utt_id", "cm-label": "key", "cm_label": "key"})
    return df[["utt_id", "key"]]


def write_official_files(scores: pd.DataFrame, keys: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    """Writes the score and key files the official CLI expects; the key file is restricted to scored utterances."""
    keys = keys[keys["utt_id"].isin(scores["utt_id"])]
    missing = set(scores["utt_id"]) - set(keys["utt_id"])
    if missing:
        raise ValueError(f"{len(missing)} scored utt_ids have no key, e.g. {sorted(missing)[0]!r}")
    score_file, key_file = out_dir / "cm_scores.tsv", out_dir / "cm_keys.tsv"
    scores.rename(columns={"utt_id": "filename", "score": "cm-score"}).to_csv(score_file, sep="\t", index=False)
    keys.rename(columns={"utt_id": "filename", "key": "cm-label"}).to_csv(key_file, sep="\t", index=False)
    return score_file, key_file


def run_official(score_file: Path, key_file: Path, pkg: Path | str | None = None) -> dict[str, float]:
    """Runs the official CLI and returns {min_dcf, eer, cllr, act_dcf}; eer as a fraction, not percent."""
    script = package_dir(pkg) / "evaluation.py"
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.run(
            [sys.executable, str(script), "--m", "t1", "--cm", str(score_file), "--cm_keys", str(key_file)],
            cwd=cwd,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"official evaluation failed ({proc.returncode}):\n{proc.stderr}")
        result = Path(cwd) / "track1_result.txt"
        text = result.read_text() if result.is_file() else proc.stdout
    out = {}
    for name, pattern in _RESULT_PATTERNS.items():
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"could not find {name} in official output:\n{text}")
        out[name] = float(match.group(1))
    out["eer"] /= 100.0
    return out


def our_metrics(bona: np.ndarray, spoof: np.ndarray) -> dict[str, float]:
    return {
        "min_dcf": M.min_dcf(bona, spoof)[0],
        "eer": M.eer(bona, spoof)[0],
        "cllr": M.cllr(bona, spoof),
        "act_dcf": M.act_dcf(bona, spoof),
    }


def compare(
    scores: pd.DataFrame, keys: pd.DataFrame, pkg: Path | str | None = None, decimals: int = 3
) -> tuple[list[dict], bool]:
    """Rows {metric, ours, official, abs_diff, ok}; ok means agreement within half a unit of the last decimal."""
    with tempfile.TemporaryDirectory() as tmp:
        score_file, key_file = write_official_files(scores, keys, Path(tmp))
        official = run_official(score_file, key_file, pkg)
    joined = scores.merge(keys, on="utt_id")
    bona = joined.loc[joined["key"] == "bonafide", "score"].to_numpy()
    spoof = joined.loc[joined["key"] == "spoof", "score"].to_numpy()
    ours = our_metrics(bona, spoof)
    tol = 0.5 * 10.0**-decimals
    rows = []
    for name in METRIC_NAMES:
        diff = abs(ours[name] - official[name])
        rows.append(
            {"metric": name, "ours": ours[name], "official": official[name], "abs_diff": diff, "ok": diff <= tol}
        )
    return rows, all(r["ok"] for r in rows)


def format_table(rows: list[dict], decimals: int = 3) -> str:
    width = decimals + 6
    lines = [f"{'metric':<8} {'ours':>{width}} {'official':>{width}} {'abs diff':>10}  parity"]
    for r in rows:
        lines.append(
            f"{r['metric']:<8} {r['ours']:>{width}.{decimals + 3}f} {r['official']:>{width}.{decimals + 3}f} "
            f"{r['abs_diff']:>10.2e}  {'ok' if r['ok'] else 'MISMATCH'}"
        )
    return "\n".join(lines)


def synthetic_pair(
    n: int, seed: int = 0, separation: float = 2.5, p_bona: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gaussian scores with a few exact ties, in our score/protocol table shapes."""
    rng = np.random.default_rng(seed)
    is_bona = rng.random(n) < p_bona
    score = np.where(is_bona, rng.normal(separation / 2, 1.0, n), rng.normal(-separation / 2, 1.0, n))
    score[: n // 100] = np.round(score[: n // 100], 1)
    utt = np.array([f"E_{i:010d}" for i in range(n)])
    scores = pd.DataFrame({"utt_id": utt, "score": score})
    keys = pd.DataFrame({"utt_id": utt, "key": np.where(is_bona, "bonafide", "spoof")})
    return scores, keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, help="our score file: utt_id<TAB>score with header")
    parser.add_argument("--key", type=Path, help="protocol TSV with utt_id and key columns, or an official key file")
    parser.add_argument(
        "--synthetic", type=int, metavar="N", help="instead of files, check on N synthetic Gaussian scores"
    )
    parser.add_argument("--pkg", type=Path, default=None, help="evaluation-package directory (default: $ASVSPOOF5_PKG)")
    parser.add_argument("--decimals", type=int, default=3)
    args = parser.parse_args(argv)
    if args.synthetic:
        scores, keys = synthetic_pair(args.synthetic)
    elif args.scores and args.key:
        scores, keys = read_scores(args.scores), read_keys(args.key)
    else:
        parser.error("give --scores and --key, or --synthetic N")
    rows, ok = compare(scores, keys, args.pkg, args.decimals)
    print(f"official package: {package_dir(args.pkg)}")
    print(f"trials: {len(scores)} ({(keys.merge(scores, on='utt_id')['key'] == 'bonafide').sum()} bona fide)")
    print(format_table(rows, args.decimals))
    print("parity: " + ("all metrics agree" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
