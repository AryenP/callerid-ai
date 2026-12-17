---
license: cc-by-sa-3.0
language:
  - en
base_model: microsoft/wavlm-base
pipeline_tag: audio-classification
tags:
  - anti-spoofing
  - audio-deepfake-detection
  - synthetic-speech-detection
  - asvspoof
  - wavlm
  - aasist
  - telephony
  - onnx
---

# CallerID-AI: WavLM-base + AASIST, telephony-augmented

A countermeasure that scores whether the voice in a 4 s, 16 kHz audio window is bona fide or synthetic
(text-to-speech or voice conversion). A `microsoft/wavlm-base` front end (all 13 hidden states combined by a learned
weighting) feeds an AASIST graph-attention back end; the transformer and the back end are fine-tuned, the
convolutional feature encoder is frozen. Training adds a simulated phone channel: 8 kHz G.711 μ/A-law, G.726, GSM,
bursty packet loss and RawBoost. Code, recipe and every number's provenance: <https://github.com/AryenP/callerid-ai>
(`docs/METHOD.md`).

This repository holds run **r4_wavlm_asv5_tel**: ASVspoof 5 Track 1 training data with telephony augmentation.

| File | What it is |
|---|---|
| `onnx/r4_wavlm_asv5_tel.onnx` | fp32 ONNX graph, input `wave` float32 `[batch, 64000]` (4 s at 16 kHz, mono, nominal [-1, 1]), output `logits` `[batch, 2]` |
| `onnx/r4_wavlm_asv5_tel.onnx.json` | sidecar: run, git commit, window length, dev calibration `[a, b]`, dev thresholds on P(synthetic) |
| `checkpoint/best.pt` | PyTorch checkpoint (state dict, run config, dev metrics), for `callerid.serve.model_runner.TorchRunner`; a pickle, so load it only if you trust this repository |
| `checkpoint/best.pt.calib.json` | the calibration and thresholds written by `callerid.evaluate` |

## How to use

Score = `logits[:, 1] - logits[:, 0]`; higher means more likely bona fide (the ASVspoof convention). The sidecar maps
it to a log-likelihood ratio `llr = a * score + b`, fitted on the full development set with equal effective priors,
and `P(synthetic) = 1 / (1 + exp(llr))`. Its `thresholds` are on that probability: `synthetic` is the dev threshold
that flags 1% of bona fide dev trials, `uncertain` the one that flags 5%.

```python
import json

import numpy as np
import onnxruntime as ort

path = "onnx/r4_wavlm_asv5_tel.onnx"
meta = json.load(open(path + ".json"))
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
wave = np.zeros((1, meta["window_samples"]), dtype=np.float32)  # your first 4 s at 16 kHz, repeat-padded if shorter
logits = session.run(None, {"wave": wave})[0]
score = logits[:, 1] - logits[:, 0]
a, b = meta["calibration"]
p_synthetic = 1.0 / (1.0 + np.exp(a * score + b))
verdict = np.where(p_synthetic >= meta["thresholds"]["synthetic"], "likely_synthetic",
                   np.where(p_synthetic >= meta["thresholds"]["uncertain"], "uncertain", "likely_real"))
```

For phone audio streamed live, `python -m callerid.serve.app --onnx onnx/r4_wavlm_asv5_tel.onnx` serves Twilio's
media-stream format and scores a 4 s window every second (`docs/INTEGRATION.md` in the code repository).

## Intended use

- A **screening signal** inside family-safety and fraud-prevention products, for example to prompt a person to hang
  up and call back on a known number, or to route a call for a closer look.
- Research on synthetic-speech detection over narrowband phone channels, compared against the ASVspoof 5 baselines.

## Out-of-scope use

- **Evidence.** A score is not proof that a recording is fake or real, and must not be presented as such in legal,
  journalistic, disciplinary or forensic settings.
- **Accusing or identifying individuals.** Do not use a score to accuse a person of fraud or impersonation, or to
  identify a speaker; the model does not verify identity.
- **Automatic blocking or account decisions** without a human in the loop and a separate evaluation on the target
  traffic.
- Languages other than English, music, multi-speaker recordings, and audio that is mostly not speech: none were
  evaluated.
- Any deployment without re-running the evaluation gate (official-metric parity, codec table, operating point) on
  this exact file.

## Training data

| Run | Training set | Licence |
|---|---|---|
| r4_wavlm_asv5_tel (this repository) | ASVspoof 5 Track 1 train: 182,357 utterances (18,797 bona fide), attacks A01–A08; development set (attacks A09–A16) for model selection, calibration and thresholds | ODC-By 1.0; bona fide audio from Multilingual LibriSpeech, CC BY 4.0. Wang et al. 2024, doi:10.21437/ASVspoof.2024-1 |
| r1_wavlm_la19 (pipeline check, not this repository) | ASVspoof 2019 LA train, attacks A01–A06 | ODC-By 1.0, © 2019 The Centre for Speech Technology Research, University of Edinburgh. Yamagishi et al., doi:10.7488/ds/2555 |
| `microsoft/wavlm-base` (pre-training) | LibriSpeech 960 h | CC BY 4.0 |

No audio is redistributed here. Augmentation is applied on the fly with probability 0.6 per training crop: 16 → 8
kHz, optional 300–3400 Hz band-pass, one codec (G.711 μ-law, A-law, G.726 32 kbit/s or GSM-FR), Gilbert–Elliott
packet loss with probability 0.5, back to 16 kHz; then RawBoost (algorithm 5) with probability 0.5 and ±6 dB gain.
Opus, AMR, Speex, MP3, M4A, Encodec and PSTN were held out, so every ASVspoof 5 eval codec is unseen.

## Evaluation

Every number below comes from `results/results.csv` in the code repository (rows with `run=r4_wavlm_asv5_tel`),
written by `callerid/evaluate.py`, which scores each eval set once per final checkpoint. The metric code is checked
against the official ASVspoof 5 evaluation package (gate G4 in `docs/METHOD.md`). minDCF uses C_miss = 1, C_fa = 10,
π_spoof = 0.05; scoring uses the first 64,600 samples of each utterance. 95% confidence intervals are bootstrap
percentiles (`ci_low`, `ci_high`).

| Set | Metric | Value | Source rows in `results/results.csv` |
|---|---|---|---|
| ASVspoof 5 eval, all conditions | EER % (95% CI) | PENDING | `eval_set=asv5_eval, subset=full, condition=overall, metric=eer` |
| ASVspoof 5 eval, all conditions | minDCF (95% CI) | PENDING | `eval_set=asv5_eval, subset=full, condition=overall, metric=min_dcf` |
| ASVspoof 5 eval, all conditions | actDCF raw → calibrated | PENDING | `eval_set=asv5_eval, condition=overall, metric=act_dcf_raw / act_dcf_cal` |
| ASVspoof 5 eval, all conditions | Cllr (calibrated) | PENDING | `eval_set=asv5_eval, condition=overall, metric=cllr_cal` |
| ASVspoof 5 eval, all conditions | bona fide FAR / spoof miss at the dev 1% threshold | PENDING | `eval_set=asv5_eval, subset=full, condition=overall, metric=bona_far_at_dev_thr / spoof_miss_at_dev_thr` |
| ASVspoof 5 eval, phone group C08–C11 | EER %, minDCF | PENDING | `eval_set=asv5_eval, subset=phone_group, condition=C08-C11, metric=eer / min_dcf` |
| ASVspoof 5 eval, phone group C08–C11 | bona fide FAR / spoof miss at the dev 1% threshold | PENDING | `eval_set=asv5_eval, subset=full, condition=C08-C11, metric=bona_far_at_dev_thr / spoof_miss_at_dev_thr` |
| ASVspoof 5 eval, per codec C00–C11 | EER %, minDCF | PENDING | `eval_set=asv5_eval, subset=codec`; table `results/tables/table3_codecs.md` |
| ASVspoof 5 eval, per attack A17–A32 | EER % | PENDING | `eval_set=asv5_eval, subset=attack`; table `results/tables/table4_attacks.md` |
| ASVspoof 2019 LA eval (cross-dataset) | EER %, minDCF | PENDING | `eval_set=la19_eval, subset=full, condition=overall, metric=eer / min_dcf` |
| ASVspoof 2021 LA eval (transmitted audio) | EER %, minDCF | PENDING | `eval_set=la21_eval, subset=full, condition=overall, metric=eer / min_dcf` (only if this evaluation is run) |
| ASVspoof 5 dev (calibration set) | EER %, minDCF | PENDING | `eval_set=asv5_dev, subset=full, condition=overall, metric=eer / min_dcf` |
| ONNX fp32 vs PyTorch | max / mean abs score difference, EER match | PENDING | `subset=export_parity, metric=max_abs_score_diff / mean_abs_score_diff`; `results/raw/onnx_parity_r4_wavlm_asv5_tel.json` |
| ONNX Runtime CPU, one 4 s window | latency p50 / p95 ms | PENDING | `scope=L1-offline, metric=latency`; `results/raw/latency_offline_r4_wavlm_asv5_tel_onnx_fp32.json` |

## Limitations

- **First-window scoring.** Evaluation, calibration and thresholds use the first 4 s of each utterance. Later
  windows of a long call, silence-heavy openings and clips of a few hundred milliseconds (repeat-padded to 4 s) are
  outside what was measured; the streaming service's per-second windows and its moving average are not calibrated
  as a group.
- **Attack coverage.** Training and evaluation attacks are the ASVspoof 5 TTS and voice-conversion systems
  (2023–24). Voices from current commercial cloning services, and attacks crafted against this model, may evade it.
- **No real calls.** The narrowband conditions are codec simulations. Unless the ASVspoof 2021 LA row above is
  filled in, there is no measurement on audio that crossed a real telephone network, and none on carrier audio
  recorded in the field.
- **Calibration travels with one file.** The sidecar calibration and thresholds belong to the fp32 export. An int8
  quantised copy keeps the EER on the parity sample but moves individual scores by up to several logits
  (`docs/METHOD.md`, Export), so its dev calibration drifts; serve int8 only after recalibrating it on dev.
- **Operating point is a dev prior.** P(synthetic) assumes equal priors and the thresholds were chosen on ASVspoof 5
  dev; the false-alarm rate on a real population of callers is unknown.
- English read speech only (Multilingual LibriSpeech English for bona fide).

## Ethical considerations

- Treat every output as a prompt for caution, never as a finding about a person. A false alarm on a real caller can
  cause harm, as can a missed synthetic voice; products should offer a safe next step (call back on a known number)
  rather than an accusation.
- The model processes voice, which is personal data. Score audio in memory, keep scores rather than recordings, and
  tell people that their calls are being screened, as local law requires.
- Publishing a detector helps attackers test against it. The weights are released for research and safety use with
  that trade-off accepted; an adaptive attacker should be assumed.
- This project cloned no voices itself: all synthetic speech used for training and testing comes from the ASVspoof
  datasets, generated by their organisers.

## Licence

The weights are a fine-tune of `microsoft/wavlm-base`. That model card carries no licence metadata and points to the
licence of the `microsoft/UniSpeech` repository, which is Creative Commons Attribution-ShareAlike 3.0 Unported, so
these weights are released under **CC BY-SA 3.0**. (The WavLM code in `microsoft/unilm` is MIT; the share-alike
licence is the one the published checkpoint links to.) The training data are ODC-By 1.0 with bona fide audio under
CC BY 4.0, attributed above. The code in the CallerID-AI repository is Apache-2.0.
