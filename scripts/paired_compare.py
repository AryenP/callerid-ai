"""Paired bootstrap differences between runs on the same eval trials (results.csv subset ``paired``).

Both runs are resampled on the same utterances (``callerid.eval.bootstrap.paired_bootstrap_diff``), so the CI is on
the difference itself, which is what "did augmentation help" asks; two separately bootstrapped CIs that happen not to
overlap say less. Pairs are given as ``A:B``; a positive difference means B is better (metrics are error costs).
Conditions: the whole eval set and the narrowband phone group C08-C11.

    python scripts/paired_compare.py r3_wavlm_asv5_clean:r4_wavlm_asv5_tel r4_wavlm_asv5_tel:r5_wavlm_asv5_tel_norb
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from callerid.bench.to_results import git_sha  # noqa: E402
from callerid.config import load_config  # noqa: E402
from callerid.eval import metrics  # noqa: E402
from callerid.eval.bootstrap import paired_bootstrap_diff  # noqa: E402
from callerid.eval.breakdown import PHONE_CODECS  # noqa: E402
from callerid.evaluate import load_scores  # noqa: E402
from callerid.report.results import append_rows  # noqa: E402

METRICS = {"eer": metrics.eer, "min_dcf": metrics.min_dcf}


def aligned(a, b):
    """Inner-join two runs' scored protocols on utt_id so trial i is the same utterance in both."""
    m = a[["utt_id", "label", "codec", "score"]].merge(b[["utt_id", "score"]], on="utt_id", suffixes=("_a", "_b"))
    return m.sort_values("utt_id").reset_index(drop=True)


def compare(m, n_boot: int, seed: int = 0) -> list[dict]:
    rows = []
    groups = {"overall": m, f"{PHONE_CODECS[0]}-{PHONE_CODECS[-1]}": m[m.codec.isin(PHONE_CODECS)]}
    for cond, g in groups.items():
        bona, spoof = g[g.label == 1], g[g.label == 0]
        for name, fn in METRICS.items():
            d, lo, hi = paired_bootstrap_diff(
                bona.score_a.to_numpy(np.float64),
                spoof.score_a.to_numpy(np.float64),
                bona.score_b.to_numpy(np.float64),
                spoof.score_b.to_numpy(np.float64),
                fn,
                n=n_boot,
                seed=seed,
            )
            rows.append(
                {
                    "condition": cond,
                    "metric": f"{name}_diff",
                    "value": d,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_bona": len(bona),
                    "n_spoof": len(spoof),
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="RUN_A:RUN_B")
    ap.add_argument("--dataset", default="asv5")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--results", default=str(ROOT / "results" / "results.csv"))
    args = ap.parse_args(argv)
    commit, stamp = git_sha(), datetime.now().astimezone().isoformat(timespec="seconds")
    out = []
    for pair in args.pairs:
        a, b = pair.split(":")
        sa = load_scores(load_config(ROOT / "configs" / f"{a}.yaml"), args.dataset, "eval")
        sb = load_scores(load_config(ROOT / "configs" / f"{b}.yaml"), args.dataset, "eval")
        for r in compare(aligned(sa, sb), args.n_boot):
            row = {
                "run": f"{a} - {b}",
                "eval_set": f"{args.dataset}_eval",
                "subset": "paired",
                "attack": "",
                "commit": commit,
                "timestamp": stamp,
                "notes": f"paired bootstrap, {args.n_boot} draws; positive = {b} better",
                **r,
            }
            out.append(row)
            ci = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
            print(f"{a} - {b} {r['condition']:>8} {r['metric']:12} {r['value']:+.4f} {ci}")
    append_rows(args.results, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
