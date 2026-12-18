# Method

What was measured, how, and the rules that keep the numbers honest. Every number in the README is generated from
`results/results.csv` by `make report`; this file explains where those rows come from.

## Task and data

A countermeasure (CM) scores a 4-second audio window; higher means more likely bona fide (the ASVspoof convention).

| Dataset | Use | Train | Dev | Eval |
|---|---|---|---|---|
| ASVspoof 2019 LA (ODC-By) | pipeline gate, fast iteration, front-end control | 2,580 bona / 22,800 spoof, A01–A06 | 2,548 / 22,296, A01–A06 | 7,355 / 63,882, A07–A19 (11 truly unseen) |
| ASVspoof 5 Track 1 (ODC-By) | headline | 182,357 (18,797 bona), A01–A08 | 140,950, A09–A16 | 680,774, A17–A32, codecs C00–C11 |
| ASVspoof 2021 LA eval (keys: asvspoof.org) | the only audio sent over real telephone channels | – | – | 14,816 / 133,360 eval-phase trials, A07–A19, conditions LA-C1–C7 |

Counts as verified on this machine are in `results/env/data.json`. ASVspoof 5 eval is the only set with codec
conditions; C08–C11 (Opus-NB, AMR-NB, Speex-NB, simulated PSTN) are the narrowband "phone group" in every table.
ASVspoof 2021 LA is opt-in (`bash scripts/fetch_data.sh la21`: Zenodo 4837263 `ASVspoof2021_LA_eval.tar.gz`,
7,763,666,128 B, md5 2abee34d8b0b91159555fc4f016e4562, plus `LA-keys-full.tar.gz`, 21,235,082 B,
md5 f052cc2ed276745afa3b5198665d3b26). Only its official eval-phase trials are scored. Its transmission
conditions are grouped into codec types the telephony augmentation imitates (LA-C2 a-law, LA-C5 μ-law, LA-C6 GSM)
and types it never saw (LA-C3 real PSTN/VoIP, LA-C4 G.722, LA-C7 Opus).

<!-- BEGIN:data_check -->
<!-- END:data_check -->

## The dev-only rule

Model selection, early stopping, score calibration and every operating-point threshold are chosen on **dev**.
Eval is scored once per final checkpoint and read only by `callerid/evaluate.py`, which has no path from eval metrics
back into any choice. Per-epoch selection uses `dev_sel`, a fixed stratified 20,000-utterance subset of ASVspoof 5 dev
(seed 0, stratified by attack × key, list in `data/splits/dev_sel.txt`); the full dev set is used once per run for
calibration and thresholds.

### Follow-up runs, fixed before any ASVspoof 5 eval score exists (2026-12-17)

Written down while R5 was training and the ASVspoof 5 eval audio was still downloading, so none of these choices
can have been informed by eval results.

- **Headline checkpoint:** among R4, R5 and R4d, the lowest full-dev minDCF (ties: lower full-dev EER). R3 is the
  no-augmentation control and is not eligible: dev is studio-channel audio, so dev cannot reward channel robustness.
- **R4d** (`configs/r4d_wavlm_asv5la19_tel.yaml`): R4 plus 2019 LA train at a fixed 0.8/0.2 share of every epoch,
  each corpus balanced on its own. One run, seed 0, no tuning of the share.
- **Seed spread:** R4 repeated with seeds 1 and 2 (`configs/r4_wavlm_asv5_tel_s{1,2}.yaml`). The R3 vs R4 phone-group
  comparison is reported with the paired bootstrap CI of the seed-0 pair *and* the range over R4's three seeds.
- **Adversarial fine-tune** (`configs/r4d_adv_wavlm_asv5la19_tel.yaml`, added 2026-12-17 ~14:05, after the R4d PGD
  measurement on 2019 LA eval showed 2.3% -> 99-100% spoof miss and before any ASVspoof 5 eval score or any run of
  this config): one epoch from R4d's best checkpoint with each batch's spoof rows replaced by 3-step PGD at eps 0.003.
  Reported as a trade-off row: PGD spoof miss at eps 0.001/0.003/0.01 (same 1,000 seeded spoofs, 10 steps) next to
  clean full-dev and eval minDCF. Not eligible as the headline, whatever its dev numbers.
- **ASVspoof 2021 LA** (added 2026-12-17 ~16:55, after the audio was verified complete and before any 2021 score existed):
  R3, R4, R5 and R4d each scored once on its 148,176 eval-phase trials, with the ASVspoof 5 dev calibration and
  threshold unchanged. Reported per transmission condition and as two pooled groups: codec types the telephony
  augmentation imitates (LA-C2 a-law, LA-C5 μ-law, LA-C6 GSM) and types it never saw (LA-C3 real PSTN/VoIP, LA-C4
  G.722, LA-C7 Opus). R4d trained on 2019 LA, whose speakers and attacks (A07-A19 aside) overlap 2021 LA's source
  material, so its 2021 numbers are not an unseen-domain test and are labelled as such.
- **Test-time multi-crop** (`--crops 3`) is applied to the headline only, and reported as a separate row, never
  substituted for the single-window numbers the service actually produces.

## Cropping conventions

- Training: a random 4.0 s crop (64,000 samples at 16 kHz); shorter files are repeat-padded (AASIST convention).
- Scoring: the **first 64,600 samples**, repeat-padded, as in the AASIST and SSL_Anti-spoofing code, so our numbers are
  comparable with the literature. The 2 s row of Table 4 scores the first 32,000 samples instead.
- The streaming service scores 4.0 s windows with a 1.0 s hop; its window is 64,000 samples, the training crop.

## Model

`microsoft/wavlm-base` (94.4M, LibriSpeech 960 h, CC BY-SA 3.0) loaded through `transformers`, all 13 hidden states
combined by a learned softmax weighting, projected 768 → 128, then the AASIST graph-attention back end ported from
SSL_Anti-spoofing (`callerid/models/aasist_backend.py`, 414k parameters). The convolutional feature encoder is frozen;
the transformer and the back end are fine-tuned. The back end runs in fp32 inside bf16 autocast: its graph attention
divides tanh logits by a temperature of 100, which bf16 cannot resolve.

One thing the port surfaced: the reference `Residual_block` computes a BatchNorm + SELU pre-activation and then
discards it, feeding the raw input to the first convolution. We keep that behaviour by default so results compare with
the published recipe (`pre_activation: false`), and expose the intended variant as an option.

## Training recipe

AdamW (weight decay 1e-4), two parameter groups (SSL 1e-5, back end 1e-4), linear warm-up over 1,000 steps then cosine
decay to 1%, batch 24 in bf16 autocast, gradient clipping at 1.0. ASVspoof 5 epochs are balanced draws of 40,000
utterances (all bona fide plus an equal number of spoofs spread evenly over A01–A08, resampled every epoch); 2019 LA
runs use the full training set with class-weighted cross-entropy (0.9 / 0.1), as in the reference. Selection by
dev_sel minDCF, EER as tiebreak, early stop after 3 epochs without improvement. Seed 0 unless a row says otherwise.

## Telephony augmentation

Applied on the CPU worker after cropping, with probability 0.6: resample 16 → 8 kHz, optional 300–3400 Hz band-pass,
one codec (G.711 μ-law 0.35, A-law 0.25, G.726 32 kbit/s 0.2, GSM-FR 0.2), Gilbert–Elliott packet loss on 20 ms frames
(loss 1–10%, bursts 1–3 frames, zero-fill or repeat-with-fade concealment) with probability 0.5, resample back to
16 kHz. Then RawBoost algorithm 5 with probability 0.5 and a random gain of ±6 dB. G.711 is NumPy (exact ITU segment
quantisation, unit-tested against ffmpeg to ≤ 1 code); G.726 and GSM go through ffmpeg pipes.

**Held out from training:** Opus, AMR-NB/WB, Speex, MP3, M4A, Encodec and PSTN. Every ASVspoof 5 eval codec is
therefore unseen. The two "own channel" rows of Table 3 (G.711 and G.711 + loss applied to C00 eval audio) are the
only seen-codec-type conditions and are labelled as such.

## Metrics

Own implementations in `callerid/eval/metrics.py`, checked against the official ASVspoof 5 evaluation package to
machine precision on synthetic scores (parity test in `tests/test_metrics.py`; the package is unlicensed, so it is
called, not vendored).

- **EER** from the DET curve built exactly as the official package builds it.
- **minDCF** with C_miss = 1, C_fa = 10, π_spoof = 0.05, normalised as in the ASVspoof 5 paper: DCF(τ) = 1.9·P_miss,bona(τ) + P_fa,spoof(τ).
- **actDCF** at τ = −log β on scores calibrated to log-likelihood ratios by logistic regression fitted on full dev;
  reported before and after calibration. **Cllr** on calibrated scores.
- **Operating point:** the dev threshold rejecting 1% of bona fide; eval reports the bona fide false-alarm and spoof miss
  rates at that fixed threshold, overall, per codec and on the phone group.
- Per-attack rows pair each attack's spoofs with all bona fide trials. 95% CIs are percentile bootstraps over utterances
  (1,000 resamples, stratified by key); R3-vs-R4 differences use a paired bootstrap on the same utterances.

## Gates

<!-- BEGIN:gates -->
| Gate | Check | Result |
|---|---|---|
| G1 pipeline | original AASIST with released weights reproduces 0.83% EER on 2019 LA eval within ±0.15 | **pass**: 0.82% (95% CI 0.72–0.98), minDCF 0.0236 (R0, `results.csv`) |
| G2 model | SSL+AASIST overfits one batch; finite logits in fp32 and bf16 | **pass**: `tests/test_model.py` (`test_overfit_one_batch`, `test_bf16_autocast_finite`, `test_real_wavlm_base` on the GPU, 94,796,423 parameters) |
| G3 collapse | epoch-1 dev EER < 20% (2019 LA) and < 30% (ASVspoof 5) | **pass** on 2019 LA: R2 0.75%, R1 0.86% after epoch 1 (`results/logs/*/train_log.csv`); **pass** on ASVspoof 5, dev_sel EER after the first epoch: R3 3.47%, R4 7.76% (seeds 1, 2: 9.20%, 7.29%), R5 4.23%, R4d 4.39% |
| G4 parity | our minDCF/EER/actDCF/Cllr match the official package to 3 decimals on the headline eval scores | **pass** on 2019 LA eval for R0 and R2: all four metrics agree with the official ASVspoof 5 package, largest absolute difference 1.8e-10 (Cllr); synthetic check agrees to 1e-11. Re-run on the headline's (R4d) 680,774 ASVspoof 5 eval scores: minDCF 0.201027, EER 0.072436, raw Cllr 1.148677 and actDCF 0.340330 match the official package, largest difference 3.0e-11 (`results/logs/g4_r4d_asv5_eval.log`) |
<!-- END:gates -->

## Environment

Windows 11, RTX 4070 (12 GB), WSL2 Ubuntu, Docker Desktop. Container `nvcr.io/nvidia/pytorch:26.11-py3` (Python 3.12.3,
PyTorch 2.15 NGC build) plus ffmpeg with libavcodec-extra and transformers 5.27.1; full `pip freeze` in
`results/env/env.json`. GPU clocks were left unlocked. Every latency number is labelled with its scope (L1 model
forward, L2 server, L3 end to end) and concurrency.

Latency at one call is a power-state measurement, not a model measurement. One call asks for one 4 s window per second,
a few percent GPU duty, so the driver holds the RTX 4070 in P8/P5 at roughly 300–420 MHz SM clock (sampled every 200 ms
with `nvidia-smi` during a 1-call replay) and each window takes about 100 ms. Under load the clocks rise, which is why
per-window inference gets faster from 1 to 4 calls in Table 5; the offline L1 numbers (`results/raw/latency_offline_*`,
scope `L1-offline` in `results.csv`) are taken back to back and show the boosted figure. A deployment that cares about
single-call latency should pin the GPU to its maximum-performance state (NVIDIA Control Panel, or `nvidia-smi -lgc` with
administrator rights); this machine left clocks unlocked and every row says so (`clocks_locked = False`).

## Export

`scripts/export_onnx.py` exports a checkpoint to ONNX (fixed 4 s input, dynamic batch) and quantises it to int8 with
ONNX Runtime dynamic quantisation. Parity is checked on 800 labelled 2019 LA eval utterances
(half bona fide, seed 0) for R1 (`results.csv`, subset `export_parity`):

| File | Max abs score diff vs torch | Mean abs diff | EER % torch / ONNX | Gate |
|---|---|---|---|---|
| fp32 | 8.5e-05 | 2.6e-06 | 1.50 / 1.50 | pass |
| int8 | 7.59 | 0.22 | 1.50 / 1.50 | fail |

The int8 file keeps the EER on this sample but fails the per-utterance gate (every |diff| < 0.05): most scores move by
a fraction of a logit and a few by several, so a threshold calibrated on the fp32 model is not transferable. Serve int8
only with its own dev calibration. On one Ryzen 7 7700 with 4 ONNX Runtime threads a single 4 s window takes
134 ms (fp32) and 108 ms (int8) at p50, so one CPU process keeps up
with a handful of calls at a 1 s hop.

On device, through Qualcomm AI Hub (R4d, fp32, one 4 s window; `scripts/aihub_profile.py`, scope `L1-device` in
`results.csv`): TFLite runs the model at 231 ms on a Galaxy S25 and 307 ms on a Galaxy S24 (peak memory 536 / 546 MB),
with all 1,194 layers on the GPU (179) and CPU (1,015) and none on the NPU. The QNN build compiles but fails to profile
on both phones with `QNN_COMMON_ERROR_MEM_ALLOC`: the fp32 graph does not fit the NPU path. Either phone keeps up with
one call at a 1 s hop; running on the NPU needs an fp16 or w8a16 build, which was not tried.

## Deviations from the brief, found on the machine

- The WSL distro is Ubuntu 26.04 (`Ubuntu`), not 24.04; no effect on the method.
- Disk: the full ASVspoof 5 download needs about 160 GB more than the PC had free at the start; the fetch script waits
  for space. In the end every table uses the complete eval set (680,774 trials).
- The training image's ffmpeg (6.1) holds back the last G.726 frame until stdin closes, so the persistent G.726 pipe
  stalled; G.726 falls back to one ffmpeg call per clip (same output, slower).
- The GPU threw "CUDA error: unknown error" four times during the day (one training run, three scoring runs). Training
  resumed from `last.pt`; scoring resumes from its intact TSV, and the scoring chain retries until every trial has a
  score. No result in this repository comes from a partial score file.
- libsndfile cannot decode 65,530 of the 148,176 ASVspoof 2021 LA eval files ("unknown error in flac decoder") that
  ffmpeg decodes cleanly; `read_wave` falls back to ffmpeg, bit-identical on files both can read.
- The dev set contains no codec conditions, so dev-based selection and thresholds cannot see the phone channel. This
  was a known property of ASVspoof 5, accepted when the dev-only rule was written; its cost is measured in WRITEUP
  sections 6 and 7 rather than worked around after the fact.
