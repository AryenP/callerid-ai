"""ONNX Runtime runner: the ``ModelRunner`` protocol over a file from ``callerid.export`` (fp32 or int8), CPU by
default, no torch import. Name, window length, calibration and thresholds come from the ``<path>.json`` sidecar
(``callerid.serve.sidecar``); without one the runner still works, with the file stem as the run name, identity
calibration and default thresholds.

An int8 file uses the sidecar's ``calibration_int8`` and ``thresholds_int8`` when they are there and otherwise falls
back to the fp32 pair with a warning. Run as a module, this file fits that pair on the int8 graph's own dev scores:

    python -m callerid.serve.onnx_runner export/r4_wavlm_asv5_tel.int8.onnx --dev asv5:dev --threads 8

It scores the first window of every dev utterance through ``OnnxRunner`` (resumable, into
``<file>.<dataset>_<split>.tsv``), fits ``llr = a * score + b`` and the 1 % / 5 % bona fide FAR thresholds as
``callerid.evaluate`` does for a checkpoint, and writes both into the file's sidecar. The command imports the data
package, and with it torch; serving does not.

It scores one window per ORT run because dynamic quantisation picks its activation scales per input tensor: an int8
window's score moves with whatever else shares its batch, so only batch 1 gives each dev utterance a score of its own.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .model_runner import WINDOW_SAMPLES, calibrated_llr, p_synthetic
from .sidecar import calibration_for, export_variant, read_sidecar, with_calibration, write_sidecar

log = logging.getLogger(__name__)

FAR_SYNTHETIC, FAR_UNCERTAIN = 0.01, 0.05  # bona fide flag rates of the two thresholds, as in callerid.evaluate


class OnnxRunner:
    """``name`` is ``<run>@<sha8>+onnx`` or ``+onnx-int8``; int8 is read from the sidecar or an ``.int8.`` in the
    filename. The calibration is picked by the file's suffix (``calibration_key`` says which sidecar key it came
    from, ``None`` for the identity). ``threads`` bounds ORT intra-op parallelism; inputs longer than ``max_batch``
    are scored in chunks."""

    def __init__(self, onnx_path: str | Path, providers: tuple[str, ...] = ("CPUExecutionProvider",),
                 threads: int = 4, max_batch: int = 16, warmup_batches: int = 2):
        import onnxruntime as ort

        path = Path(onnx_path)
        meta = read_sidecar(path)
        if meta is None:
            log.warning("%s: no sidecar JSON; using identity calibration and default thresholds", path)
            meta = {}
        self.int8 = bool(meta.get("int8", ".int8." in path.name))
        run = meta.get("run", path.stem.removesuffix(".int8"))
        self.name = f"{run}@{str(meta.get('git_sha', 'unknown'))[:8]}+onnx" + ("-int8" if self.int8 else "")
        self.variant = export_variant(path)
        self.calibration, self.thresholds, self.calibration_key = calibration_for(meta, self.variant)
        if self.variant is not None and self.calibration_key == "calibration":
            log.warning("%s: sidecar has no calibration_%s; using the fp32 calibration, which misplaces %s scores "
                        "(fit it with python -m callerid.serve.onnx_runner)", path, self.variant, self.variant)
        self.max_batch = max_batch
        # Dynamic quantisation picks activation scales per input tensor, so in a batch one window's int8 score
        # moves with the other windows in it; the service batches across calls, which would let one caller's audio
        # shift another's score. int8 therefore runs one window per session call.
        self.chunk = 1 if self.int8 else max_batch

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), opts, providers=list(providers))
        (wave,) = self.session.get_inputs()
        self.input_name = wave.name
        self.time_fixed = isinstance(wave.shape[1], int)
        self.window_samples = int(meta.get("window_samples", wave.shape[1] if self.time_fixed else WINDOW_SAMPLES))

        rng = np.random.default_rng(0)
        for i in range(warmup_batches):
            self.score(rng.standard_normal((max_batch if i % 2 else 1, self.window_samples), dtype=np.float32) * 0.1)

    def score(self, waves: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(np.atleast_2d(waves), dtype=np.float32)
        if self.time_fixed and x.shape[1] != self.window_samples:
            raise ValueError(f"{self.name} expects windows of {self.window_samples} samples, got {x.shape[1]}")
        logits = np.concatenate([self.session.run(None, {self.input_name: x[i:i + self.chunk]})[0]
                                 for i in range(0, len(x), self.chunk)])
        return (logits[:, 1] - logits[:, 0]).astype(np.float32)


# --- offline: fit an export variant's calibration on dev ------------------------------------------------------------

def score_protocol(runner: OnnxRunner, df: Any, out: Path, batch: int = 1) -> Any:
    """Score every protocol row (``utt_id``, ``path``) on its first ``runner.window_samples`` samples, repeat-padded
    as ``callerid.score`` does, appending ``utt_id<TAB>score`` lines to ``out``. Rows already in ``out`` are skipped,
    so an interrupted pass resumes. Returns the whole table as a DataFrame."""
    import pandas as pd

    from callerid.data.dataset import read_wave, repeat_pad

    new = not out.exists()
    done = set() if new else set(pd.read_csv(out, sep="\t", usecols=["utt_id"]).utt_id)
    todo = df[~df.utt_id.isin(done)]
    print(f"{len(df)} utts, {len(done)} already scored, {len(todo)} to go -> {out}", flush=True)
    t0 = time.perf_counter()
    with open(out, "a") as f:
        if new:
            f.write("utt_id\tscore\n")
        for i in range(0, len(todo), batch):
            rows = todo.iloc[i:i + batch]
            waves = np.stack([repeat_pad(read_wave(p), runner.window_samples) for p in rows.path])
            f.writelines(f"{u}\t{s:.6f}\n" for u, s in zip(rows.utt_id, runner.score(waves), strict=True))
            f.flush()
            if (i // batch) % 100 == 99:
                n = i + len(rows)
                print(f"  {n}/{len(todo)}  {n / (time.perf_counter() - t0):.1f} utt/s", flush=True)
    return pd.read_csv(out, sep="\t", dtype={"utt_id": str})


def fit_calibration(bona: np.ndarray, spoof: np.ndarray
                    ) -> tuple[tuple[float, float], dict[str, float], dict[str, Any]]:
    """``callerid.evaluate``'s dev fit for one set of scores: the Cllr-optimal ``(a, b)``, the raw thresholds that
    flag 1 % and 5 % of bona fide mapped onto P(synthetic), and counts, EER and raw thresholds for the record."""
    from callerid.eval import calibrate, metrics

    a, b = calibrate.fit_llr_calibration(bona, spoof)
    raw = {"synthetic": metrics.threshold_at_bona_far(bona, FAR_SYNTHETIC),
           "uncertain": metrics.threshold_at_bona_far(bona, FAR_UNCERTAIN)}
    thresholds = {k: float(p_synthetic(calibrated_llr(v, (a, b)))) for k, v in raw.items()}
    info = {"n_bona": int(len(bona)), "n_spoof": int(len(spoof)), "eer": float(metrics.eer(bona, spoof)[0]),
            "raw_thresholds": raw}
    return (a, b), thresholds, info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit an export variant's calibration_<variant> and thresholds_<variant> "
                                            "on dev scores of that file, and write them into its sidecar.")
    p.add_argument("onnx", type=Path, help="variant export, e.g. export/<run>.int8.onnx; its sidecar is updated")
    p.add_argument("--dev", default="asv5:dev", metavar="DATASET:SPLIT", help="labelled dev protocol (asv5:dev)")
    p.add_argument("--scores", type=Path, help="score table; default <onnx>.<dataset>_<split>.tsv, resumed if present")
    p.add_argument("--subset", help="list in data/splits/ (e.g. dev_sel, the 20,000-utterance per-epoch subset)")
    p.add_argument("--threads", type=int, default=4, help="ORT intra-op threads")
    p.add_argument("--batch", type=int, default=1, help="windows per ORT run; above 1, int8 scores depend on "
                                                         "their batch-mates (module docstring)")
    args = p.parse_args(argv)

    variant = export_variant(args.onnx)
    if variant is None:
        p.error(f"{args.onnx} is an fp32 export; its calibration comes from the checkpoint (callerid.evaluate)")
    meta = read_sidecar(args.onnx)
    if meta is None:
        p.error(f"{args.onnx} has no sidecar; write the export with scripts/export_onnx.py --int8")
    dataset, _, split = args.dev.partition(":")
    from callerid.data.protocols import load_protocol

    df = load_protocol(dataset, split)
    if args.subset:
        from callerid.data.protocols import load_split_list

        df = df[df.utt_id.isin(set(load_split_list(args.subset)))].reset_index(drop=True)
    runner = OnnxRunner(args.onnx, threads=args.threads, max_batch=args.batch)
    tag = f"{dataset}_{split}" + (f"_{args.subset}" if args.subset else "")
    scores = score_protocol(runner, df, args.scores or Path(f"{args.onnx}.{tag}.tsv"), args.batch)
    merged = df[["utt_id", "label"]].merge(scores, on="utt_id", how="inner")
    if len(merged) != len(df):
        raise SystemExit(f"{len(df) - len(merged)} of {len(df)} {dataset}/{split} utterances have no score")
    s, y = merged.score.to_numpy(np.float64), merged.label.to_numpy()
    calibration, thresholds, info = fit_calibration(s[y == 1], s[y == 0])
    write_sidecar(args.onnx, with_calibration(meta, variant, calibration, thresholds, dev_set=tag,
                                              window_samples=runner.window_samples, **info))
    print(json.dumps({"onnx": str(args.onnx), "variant": variant, "calibration": list(calibration),
                      "thresholds": thresholds, **info}, indent=2))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
