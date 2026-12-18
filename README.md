# CallerID-AI

Is this caller's voice synthetic? A telephony-robust anti-spoofing countermeasure: a **WavLM-base** front end with an
**AASIST** graph-attention back end, trained with **phone-channel augmentation** (8 kHz G.711 μ/A-law, G.726, GSM,
bursty packet loss, RawBoost), evaluated with the **official ASVspoof 5 metrics** on 16 unseen attacks and 12 codec
conditions it never saw, and served as a **WebSocket service that speaks Twilio's media-stream format** with measured
per-window latency.

## What it found

All numbers are from `results/results.csv`; Table 2 and the plots below are generated from it.

1. **Phone-channel augmentation transfers to codecs it never simulated.** Training simulates G.711, G.726, GSM and
   packet loss; the eval phone group is Opus-NB, AMR-NB, Speex-NB and PSTN. Phone-group EER falls from 13.01% (no
   augmentation, R3) to 7.12% (R5), a paired-bootstrap difference of 5.88 points (95% CI 5.72–6.05), with no loss on
   clean audio ([per-codec plot](results/plots/codec_eer.png)).
2. **It does not transfer to a different corpus.** On ASVspoof 2021 LA, audio sent over real telephone channels but
   from 2019 LA's speakers and attack systems, the ASVspoof 5 models score 23–33% EER, and the ones that fit ASVspoof 5
   best transfer worst.
   Adding 2019 LA to training (R4d) brings it to 3.83%, with real channels it never simulated no harder than simulated
   ones. Corpus diversity matters more than channel simulation.
3. **The operating point is the product problem.** The threshold fixed on dev to flag 1% of real speech flags 1.53% of
   uncompressed eval speech but 7.93% overall, because dev has no codecs. Through the service's alert rule that is an
   alert on 42.5% of genuine 40-second calls simulated through G.711, while every spoofed call is caught within a median
   3 s. A phone
   product must calibrate on carrier audio ([docs/WRITEUP.md](docs/WRITEUP.md), section 6).
4. **The dev-selected headline is not the best eval model.** R4d was chosen on dev by a rule committed before any eval
   score existed; R5 is better on eval (6.51% vs 7.24% EER). The headline is not switched, and R4's three seeds span
   6.76–8.92%, as wide as most gaps between recipes.
5. **Serving.** TensorRT FP16 holds end-to-end p95 17.7 ms per window at 64 concurrent Twilio-format calls on one
   RTX 4070 (PyTorch bf16: 108 ms), zero dropped windows; int8 on CPU runs 122 ms per window with its own calibration.
   On a live carrier call, 68 s of a real voice raised no alert.
6. **Undefended against white-box attacks.** PGD on the waveform takes spoof miss to 100% at 26–45 dB SNR; one epoch
   of PGD fine-tuning made clean accuracy much worse (7.24% to 18.32% EER) without fixing it.

![DET curves on ASVspoof 5 eval, all codecs and the phone group](results/plots/det_curves.png)

## Results on ASVspoof 5 eval

<!-- BEGIN:table2 -->
| System | Condition | minDCF | EER % | actDCF (raw → calibrated) | Cllr | Spoof miss @ dev 1% bona fide FAR |
|---|---|---|---|---|---|---|
| Official baseline B02, AASIST | closed (published) | 0.7106 | 29.12 | 0.9298 | 4.0014 | — |
| Official baseline B01, RawNet2 | closed (published) | 0.8266 | 36.04 | 0.9922 | 4.0935 | — |
| Best closed submission | closed (published) | 0.2436 | 8.61 | — | — | — |
| Best open submission (fused) | open (published) | 0.0750 | 2.59 | — | — | — |
| R3 WavLM-base + AASIST, no aug | open (ours) | 0.2446 (0.2422–0.2470) | 9.78 (9.71–9.87) | 0.4680 → 0.2481 | 0.5360 | 11.31 |
| R4 + telephony aug + RawBoost | open (ours) | 0.1887 (0.1865–0.1908) | 7.57 (7.49–7.64) | 0.5611 → 0.1960 | 0.2791 | 16.29 |
| R5 telephony aug, no RawBoost | open (ours) | 0.1679 (0.1659–0.1699) | 6.51 (6.44–6.58) | 0.4854 → 0.1772 | 0.2785 | 9.94 |
| **R4d = R4 + 2019 LA train (headline)** | open (ours) | 0.2010 (0.1984–0.2032) | 7.24 (7.17–7.32) | 0.3403 → 0.2041 | 0.3662 | 6.54 |
| R4d = R4 + 2019 LA train, 3-crop test-time average | open (ours) | 0.1708 (0.1683–0.1729) | 5.99 (5.91–6.06) | 0.3272 → 0.1731 | 0.3229 | 3.73 |
| R4d + 1 epoch PGD fine-tune | open (ours) | 0.4803 (0.4770–0.4831) | 18.32 (18.22–18.44) | 0.7735 → 0.5610 | 0.7475 | 86.94 |

Ours: 138,688 bona fide / 542,086 spoof eval trials. Published rows from the ASVspoof 5 paper; the baselines are closed-condition and are not the comparison. R4 over seeds 0-2: EER 6.76-8.92%.
<!-- END:table2 -->

<!-- BEGIN:table3_phone -->
| Codec | R3 WavLM-base + AASIST, no aug EER % / minDCF | R4 + telephony aug + RawBoost EER % / minDCF | R5 telephony aug, no RawBoost EER % / minDCF | R4d = R4 + 2019 LA train EER % / minDCF |
|---|---|---|---|---|
| **Phone group C08–C11 pooled** | 13.01 (12.83–13.19) / 0.3105 | 8.16 (8.02–8.31) / 0.2031 | 7.12 (6.99–7.26) / 0.1805 | 8.31 (8.16–8.49) / 0.2220 |
<!-- END:table3_phone -->

**Reproduce:** `make build && make data-check && make test && make train RUN=r4_wavlm_asv5_tel && make score RUN=r4_wavlm_asv5_tel SET=all && make eval RUN=r4_wavlm_asv5_tel && make report`

Method, gates and conventions: [docs/METHOD.md](docs/METHOD.md). What a phone line does to a deepfake detector:
[docs/WRITEUP.md](docs/WRITEUP.md). Product integration: [docs/INTEGRATION.md](docs/INTEGRATION.md).
Interfaces: [docs/DESIGN.md](docs/DESIGN.md).

## Serving (headline R4d, one RTX 4070, synthetic Twilio-format calls)

<!-- BEGIN:table5 -->
| Backend | Concurrent calls | L1 inference p50 / p95 ms | L2 server p50 / p95 ms | L3 end-to-end p50 / p95 ms | Windows dropped | GPU util % | Peak GPU MB |
|---|---|---|---|---|---|---|---|
| PyTorch bf16 | 1 | 117.6 / 143.0 | 118.7 / 144.0 | 119.3 / 144.5 | 0 | — | — |
| PyTorch bf16 | 4 | 51.7 / 53.9 | 52.7 / 55.0 | 53.2 / 55.5 | 0 | — | — |
| PyTorch bf16 | 16 | 37.1 / 55.1 | 51.7 / 90.0 | 52.3 / 90.6 | 0 | — | — |
| PyTorch bf16 | 64 | 42.8 / 64.8 | 68.0 / 107.2 | 68.6 / 108.0 | 0 | — | — |
| TensorRT FP16 | 1 | 71.5 / 79.1 | 72.5 / 80.2 | 73.1 / 80.7 | 0 | 7 | 1598 |
| TensorRT FP16 | 4 | 57.6 / 72.4 | 58.5 / 73.5 | 58.9 / 73.9 | 0 | 5 | 1598 |
| TensorRT FP16 | 16 | 19.3 / 21.8 | 20.2 / 22.7 | 20.6 / 23.1 | 0 | 2 | 1598 |
| TensorRT FP16 | 64 | 5.8 / 12.1 | 8.7 / 17.3 | 9.4 / 17.7 | 0 | 16 | 1598 |
<!-- END:table5 -->

## What is in the repository

| Piece | Where | Run it |
|---|---|---|
| WavLM-base + AASIST countermeasure, telephony augmentation (G.711, G.726, GSM, packet loss, RawBoost) | `callerid/models`, `callerid/aug` | `make train RUN=r4_wavlm_asv5_tel` |
| Official-metric evaluation: EER, minDCF, actDCF, Cllr, bootstrap CIs, per-codec and per-attack breakdowns, dev-only calibration | `callerid/eval`, `callerid/evaluate.py` | `make eval RUN=...` |
| Streaming service: Twilio media-stream and raw-PCM WebSockets, micro-batching, EMA alert rule, results side channel and webhook | `callerid/serve` | `make serve RUN=...` |
| Live call monitor (per-window score timeline, alerts) | `callerid/serve/static/dashboard.html` | open `/dashboard` on the service |
| Load and latency benchmark (L1 inference, L2 server, L3 end to end, GPU utilisation) | `callerid/bench`, `scripts/bench_serve.sh` | `make bench-serve` |
| Time to detection over 200 spliced calls + false alerts over 200 genuine calls, through the service's own alert rule | `callerid/bench/ttd_batch.py` | `make ttd RUN=...` |
| ONNX export with a parity gate, CPU int8 with its own calibration | `callerid/export`, `callerid/serve/onnx_runner.py` | `python scripts/export_onnx.py` |
| TensorRT FP16 engine with a parity gate | `callerid/serve/trt_runner.py`, `scripts/build_trt.py` | `python scripts/build_trt.py --onnx ...` |
| Live Twilio test: per-call rows from a recorder on the results side channel | `callerid/bench/live_calls.py` | `python -m callerid.bench.live_calls <jsonl> --run ...` |
| Paired bootstrap comparisons between runs | `scripts/paired_compare.py` | `python scripts/paired_compare.py RUN_A:RUN_B` |
| Snapdragon on-device profile through Qualcomm AI Hub | `scripts/aihub_profile.py` | `make aihub RUN=... SUBMIT=--submit` |
| White-box waveform PGD at the operating threshold | `callerid/adversarial` | `make pgd RUN=...` |
| ASVspoof 2021 LA: audio sent over real telephone channels (LA-C1–C7) | `callerid/data/protocols.py` | `bash scripts/fetch_data.sh la21` |
| Fresh attack set from 2026 open-weight zero-shot TTS (corpus voices only) | `callerid/freshtts` | `make freshtts SYSTEM=f5tts_v1 VENV=f5` |
| Hugging Face Space (CPU, upload a clip) and model card | `space/`, `MODEL_CARD.md` | `make publish-dry RUN=...` |
| Preprint whose every number is generated from `results/results.csv` | `paper/`, `callerid/report/paper.py` | `make paper` |

Every number in this README, the docs and the paper is written by `make report` from `results/results.csv`; values
not yet measured read PENDING.

## Data

Audio is never redistributed; this repository holds utterance lists, scores and metrics only.

- **ASVspoof 2019 LA** (fast iteration): © 2019 The Centre for Speech Technology Research, University of Edinburgh,
  ODC-By 1.0. Yamagishi et al., doi:10.7488/ds/2555. [Zenodo 6906306](https://zenodo.org/records/6906306).
- **ASVspoof 5 Track 1** (headline): ODC-By 1.0; bona fide audio CC BY 4.0 (Multilingual LibriSpeech). Wang et al. 2024,
  doi:10.21437/ASVspoof.2024-1. [Zenodo 14498691](https://zenodo.org/records/14498691).

- **ASVspoof 2021 LA eval** (real telephone channels, optional): ODC-By 1.0. Liu et al. 2023,
  doi:10.1109/TASLP.2023.3285283. [Zenodo 4837263](https://zenodo.org/records/4837263); keys from asvspoof.org.

`scripts/fetch_data.sh` downloads the first two (and 2021 LA with the `la21` target), verifies MD5s, and extracts
one archive at a time.

## Licence

Code: Apache-2.0 (see LICENSE and NOTICE). Fine-tuned WavLM checkpoints inherit CC BY-SA 3.0 (the licence the
`microsoft/wavlm-base` card links to) and are released separately with MODEL_CARD.md. The CPU demo in `space/` is
published with `scripts/publish_hf.py`, which is a dry run unless given `--push`.
