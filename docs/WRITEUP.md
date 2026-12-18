# What a phone line does to a deepfake detector

*Every number below is measured by this repository and generated from `results/results.csv`; nothing is quoted from
other systems except where a published row is labelled as such.*

## 1. Setup

The countermeasure is a WavLM-base front end (94.8 M parameters, 13 hidden states mixed by learned softmax weights)
feeding the AASIST graph-attention back end, trained end to end on 4 s crops and scored on the first 4 s of each
utterance; the score is the bona fide-minus-spoof logit difference. ASVspoof 5 Track 1 eval has 680,774 utterances:
16 attacks (A17–A32) that do not occur in train or dev, three of them adversarial (Malafide, Malacopula), each utterance
passed through one of 12 codec conditions (C00 uncompressed, C01–C11 codecs) that the training data never contains.
C08–C11 are narrowband telephone channels (Opus-NB, AMR-NB, Speex-NB, simulated PSTN) and form the "phone group" in
every table below. Three training variants differ only in augmentation: R3 trains on the clean studio audio, R4 adds
a telephony channel simulation (8 kHz resampling, G.711 μ/A-law, G.726, GSM, bursty packet loss) plus RawBoost, and R5
is R4 without RawBoost. The pipeline is gated on ASVspoof 2019 LA first (`docs/METHOD.md`, Gates): the released AASIST
weights reproduce their published 0.83% EER (0.82%, 95% CI 0.72–0.98), and our metric code matches the official
ASVspoof 5 evaluation package on real score files to 1e-10.

## 2. Domain shift, measured

<!-- pending: R3 (studio-trained) on C00 vs C08–C11; what the score histograms show; whether the bona fide distribution
moves toward "spoof" on phone audio, which is the false-alarm risk for real callers -->

## 3. What augmentation bought, and where

<!-- pending: R4 vs R3 per codec with paired CIs; whether G.711/GSM/packet-loss training transfers to AMR-NB, Speex-NB,
Opus-NB and PSTN, which it never saw; the cost on C00 and on Encodec -->

## 4. RawBoost

<!-- pending: R5 vs R4; contrast with the published finding that RawBoost hurt on ASVspoof 5 -->

## 5. Adversarial attacks

The headline R4d's per-attack EER on ASVspoof 5 eval (each attack's spoofs against all bona fide trials):

| Attack group | Attacks | Mean EER % | Range % |
|---|---|---|---|
| Ordinary TTS / VC | A17, A19, A21, A22, A24, A25, A26, A28, A29 | 4.27 | 1.11 (A29) – 16.95 (A28) |
| Malafide (adversarial filter aimed at a CM) | A18, A20, A23 | 6.54 | 4.56 – 9.99 |
| Malacopula (adversarial, aimed at ASV) | A27, A30, A31, A32 | 9.12 | 8.25 – 11.27 |

The adversarial families cost 1.5–2x the ordinary-attack EER, but they are not the worst single attack: A28, an
ordinary system, is. Malacopula was built to fool speaker verification, not countermeasures, yet it is the hardest
group here, which suggests its filtering also removes the artefacts a CM relies on.

**White-box PGD** is a different threat model: the attacker has the weights. On 1,000 seeded 2019 LA eval spoofs,
10-step L-inf PGD on the waveform took R4d's spoof miss at the dev threshold from 2.3% to 99.1%, 99.7% and 100% at
eps 0.001, 0.003 and 0.01 (perturbation SNR 45, 36 and 26 dB): an undefended detector offers no protection against
anyone who has its weights. On 1,000 ASVspoof 5 eval spoofs the same attack took miss from 7.5% to 100% at every eps
tried (SNR 45, 36 and 26 dB).

**One epoch of PGD fine-tuning did not fix it.** R4d-adv (pre-registered in METHOD.md before it ran) replaced each
batch's spoof rows with 3-step PGD at eps 0.003. Clean full-dev EER rose from 1.98% to 6.33%, and on 2019 LA PGD still
took spoof miss from 59.7% to 97.6–100%; the clean miss of 59.7% at the dev threshold shows the fine-tune also moved the
score scale away from the dev calibration. A robust detector needs far more than one epoch, and the clean-accuracy bill
is already large; this project reports the negative result rather than a robustness claim.

## 6. The operating point

A family product does not get to see an EER. It ships one threshold, fixed in advance, and lives with two numbers:
how often a real caller is flagged, and how often a synthetic caller gets through. Both are measured here at the
threshold fixed on dev to flag 1% of real speech, per 4-second window:

| Model | Eval subset | Real speech flagged % | Synthetic speech missed % |
|---|---|---|---|
| R4d (headline) | all ASVspoof 5 eval | 7.93 | 6.54 |
| R4d | C00, uncompressed | 1.53 | 5.01 |
| R4d | phone group C08–C11 | 6.84 | 9.98 |
| R5 | all ASVspoof 5 eval | 3.64 | 9.94 |
| R5 | phone group C08–C11 | 2.42 | 14.50 |

On uncompressed audio the dev threshold holds (1.53% against the 1% it was set for); the codecs are what multiply the
false alarms. Dev contains no codecs, so a threshold fitted on it is optimistic about exactly the channel a phone
product runs on. The practical consequence: calibrate the production threshold on real calls through the real carrier,
which is what the live test below starts to do.

**Per call, not per window.** The service alerts after two consecutive windows above threshold, smoothed by an EMA.
Through that rule, on 200 spliced calls built from 2019 LA eval (20 s bona fide, then an attack unseen in training),
R4d alerted a median 4.0 s (95% CI 3–4) after the spoof began, 6.0 s at the 90th percentile, and never alerted on 1%
of spoofed calls; it also alerted on 6% (3–9.5%) of 200 all-bona-fide calls, which is the per-window false-alarm
problem above compounded over 40 s. On 200 spliced calls built from ASVspoof 5 eval and sent through G.711 μ-law, it
alerted on every spoofed call, a median 3.0 s (3–4) after the spoof began and 5 s at the 90th percentile, but it also
alerted on **42.5% (36–50%) of 200 all-bona-fide calls**. A per-window false-alarm rate near 8% at the dev threshold
becomes a coin flip per 40-second call. As shipped, threshold and alert rule are not usable on phone audio; they have to
be recalibrated on bona fide carrier calls, and the alert rule probably needs a longer window than two seconds of
agreement.

**Live, through a real carrier.** The CPU int8 service was reached by Twilio over a public tunnel. The owner's own voice
for 68 s: 65 windows scored, 64 decided likely real and one uncertain, median p(synthetic) 0.002, no alert. Stock
provider TTS voices played into calls: Amazon Polly Joanna and Matthew (neural) raised alerts (at 16 s and 6 s), while
Polly Ruth (generative) and Google Neural2-D never did, and Google Chirp 3 (voice Aoede, two calls) scored as real in most windows. Six
calls are an anecdote, not a measurement, but it points the same way as the ASVspoof 5 attack table: the newest
generative voices are the hard case.

## 7. Limits

- **The dev rule picked the worse model.** R4d had the best full-dev minDCF (0.0448 against R5's 0.0774) and was
  named the headline before any eval score existed; on eval R5 is better (EER 6.51% against 7.24%, minDCF 0.168
  against 0.201). The headline is not switched after the fact. Dev is studio audio, so it rewarded R4d's extra 2019 LA
  data rather than robustness to codecs; a dev set with codec conditions would be the fix.
- **Calibration and thresholds are fitted on dev**, whose attacks (A09–A16) and channel (no codecs) differ from eval;
  the operating-point table above is the cost.
- **First 4 s only.** Every eval number scores the first 4 s of an utterance, as the service scores 4 s windows.
  Averaging three crops helps (R4d full-dev EER 1.98% to 1.43%, 2019 LA eval 3.28% to 3.05%) and is reported as a
  separate row, never substituted for the single-window numbers the service produces.
- **Undefended against white-box attacks** (section 5).
- **Served precision.** The service runs bf16 autocast, which on 800 dev windows differs from fp32 by up to 2.45 in
  score (EER 2.75% vs 3.00%); fp16 autocast (max 0.097) and the TensorRT FP16 engine (max 0.186) are closer to fp32.
- **Live evidence is thin**: one own-voice call and six synthetic-voice calls on one carrier.
- **Seeds**: R4 was trained three times (seeds 0–2); the spread is in Table 2. R3, R5 and R4d are single runs.

## Interview notes

<!-- pending: short answers with numbers from this repo for the questions in the brief's section 13 -->
