# What a phone line does to a deepfake detector

*Every number below is measured by this repository and generated from `results/results.csv`; nothing is quoted from
other systems except where a published row is labelled as such.*

## 1. Setup

The countermeasure is a WavLM-base front end (94.8 M parameters, 13 hidden states mixed by learned softmax weights)
feeding the AASIST graph-attention back end, trained end to end on 4 s crops and scored on the first 4 s of each
utterance; the score is the bona fide-minus-spoof logit difference. ASVspoof 5 Track 1 eval has 680,774 utterances:
16 attacks (A17–A32) that do not occur in train or dev, seven of them adversarial (Malafide A18/A20/A23, Malacopula
A27/A30–A32), each utterance
passed through one of 12 codec conditions (C00 uncompressed, C01–C11 codecs) that the training data never contains.
C08–C11 are narrowband telephone channels (Opus-NB, AMR-NB, Speex-NB, simulated PSTN) and form the "phone group" in
every table below. The runs, all WavLM-base + AASIST with the same schedule:

| Run | Training data | Augmentation | Role |
|---|---|---|---|
| R3 | ASVspoof 5 train | none | control: what the studio-trained model does on phone audio |
| R4 (seeds 0, 1, 2) | ASVspoof 5 train | telephony channel (8 kHz, G.711 μ/A-law, G.726, GSM, bursty packet loss) + RawBoost | the augmentation recipe, with a seed spread |
| R5 | ASVspoof 5 train | telephony channel, no RawBoost | RawBoost ablation |
| R4d (headline) | ASVspoof 5 train + 2019 LA train (0.8/0.2 per epoch) | as R4 | corpus diversity; chosen on dev by the rule in METHOD.md |
| R4d-adv | as R4d | as R4d, + one epoch of PGD fine-tuning | adversarial-training trade-off |

Two more eval sets test transfer: ASVspoof 2019 LA eval (studio audio, different speakers and attacks) and ASVspoof 2021
LA eval (the 2019 LA eval material sent over real telephone channels). The pipeline is gated on 2019 LA first
(`docs/METHOD.md`, Gates): the released AASIST weights reproduce their published 0.83% EER (0.82%, 95% CI 0.72–0.98),
and our metric code matches the official ASVspoof 5 evaluation package on the headline's 680,774 eval scores to 3e-11.

## 2. Domain shift, measured

R3 never hears a codec in training. On ASVspoof 5 eval its EER is 6.08% on uncompressed audio (C00) and 13.01% on the
narrowband phone group, every codec in that group worse than C00: Opus-NB 13.86%, AMR-NB 12.30%, Speex-NB 14.82%,
simulated PSTN 10.06% (Table 3). The wideband neural codec is as damaging as the phone line: Encodec 12.14%, MP3 followed
by Encodec 14.77%.

The score histograms (`results/plots/score_histograms.png`) show which side moves. On AMR-NB the bona fide scores stay
where they are on clean audio (a sharp peak near +15) while the spoof scores slide up from a mode near -17 towards the
bona fide peak; the phone line mostly makes synthetic speech look real, so for R3 the codec failure is a miss problem
first. At the dev threshold R3 also flags 7.79% of real speech overall (6.93% on the phone group), which is the false-alarm
side the operating-point section takes up.

The shift is not only about codecs. R3 trained on ASVspoof 5 scores 20.92% EER on ASVspoof 2019 LA eval, a corpus of
studio audio from different speakers and attack systems: a detector learns its training corpus as much as it learns
"synthetic".

## 3. What augmentation bought, and where

The telephony simulation trains on G.711 μ-law and A-law, G.726, GSM and bursty packet loss. None of the four phone-group
codecs in eval (Opus-NB, AMR-NB, Speex-NB, PSTN) is among them, so any gain there is transfer, not memorisation.

Paired bootstrap differences in EER (percentage points, positive = the second system is better; same trials for both,
1,000 draws):

| Comparison | All eval | Phone group C08–C11 |
|---|---|---|
| R3 → R4 (telephony aug + RawBoost) | 2.22 (2.13 to 2.30) | 4.85 (4.65 to 5.03) |
| R3 → R5 (telephony aug, no RawBoost) | 3.27 (3.20 to 3.35) | 5.88 (5.72 to 6.05) |

The phone group goes from 13.01% (R3) to 8.16% (R4) and 7.12% (R5), and every phone codec improves: Opus-NB 13.86% to
8.41% / 7.49%, AMR-NB 12.30% to 9.00% / 6.41%, Speex-NB 14.82% to 9.29% / 8.87%, PSTN 10.06% to 5.66% / 5.19% (R4 / R5).
The augmentation costs nothing on clean audio: C00 goes from 6.08% to 5.53% / 4.31%. It also helps the wideband codecs
it never simulated, including the neural Encodec (12.14% to 8.60% / 8.93%).

**Seeds.** R4 was trained three times. On the phone group its EER is 8.16%, 10.51% and 7.80% (overall 7.57%, 8.92%,
6.76%). The seed spread (2.7 points on the phone group) is larger than some of the differences between recipes, so
single-run comparisons between the augmented models (R4, R5, R4d) should be read as indicative. The R3 to augmented gap
(13.01% against 7.80–10.51% for all three R4 seeds) is larger than the spread and survives it.

**R4d** (R4 plus 2019 LA training data) is the best model on C00 (3.07%), MP3 (3.73%) and PSTN (4.26%) but the worst
augmented model on Encodec (12.31%, 15.12% after MP3), so adding a second studio corpus bought cleaner-audio accuracy and
cost robustness to the neural codec.

**Real telephone channels (ASVspoof 2021 LA).** 2021 LA eval is 2019 LA's eval speakers and attacks sent through real
transmission channels: a-law, μ-law and GSM (codec types the augmentation imitates), and real PSTN/VoIP, G.722 and Opus
(types it never saw). Scored once per run with the ASVspoof 5 dev calibration (pre-registered in METHOD.md):

| Run | EER % all | Seen codec types (LA-C2/C5/C6) | Unseen (LA-C3/C4/C7) |
|---|---|---|---|
| R3, no augmentation | 23.28 | 25.23 | 21.21 |
| R4, telephony aug | 27.37 | 27.49 | 27.52 |
| R5, telephony aug, no RawBoost | 32.76 | 33.32 | 31.89 |
| R4d, + 2019 LA train (not an unseen-domain test) | 3.83 | 4.04 | 3.84 |

This is the result that most limits the telephony claim. On a different corpus, the augmentation that helped on
ASVspoof 5 does not help, and the ordering R3 < R4 < R5 is the same one seen on 2019 LA eval (20.92%, 24.05%, 30.43%):
what fails is the change of speakers and attack systems, not the channel, and models that fit ASVspoof 5 better transfer
worse. Only R4d, which saw 2019 LA training audio, handles 2021 LA, and there its unseen real channels (3.84%) are no
harder than the seen ones (4.04%). The honest reading: channel robustness is necessary but not sufficient; corpus
diversity in training matters more.

## 4. RawBoost

R5 is R4 without RawBoost (the signal-dependent and stationary additive noise, plus linear/non-linear convolutive
distortion, that the original SSL+AASIST recipe uses). Removing it helped on every view we have: dev EER 7.18% (R4) to
3.71% (R5); eval 1.05 (0.98 to 1.13) points overall and 1.04 (0.89 to 1.19) on the phone group (paired, R4 → R5).
R5 (6.51% overall, 7.12% phone group) is also better than all three R4 seeds (6.76–8.92%, 7.80–10.51%), so the direction
does not hinge on seed 0. A plausible reason is overlap: once the telephony channel already band-limits, companding and
drops packets, RawBoost's extra distortion moves training audio further from anything in eval rather than covering a new
nuisance; this project did not test that explanation.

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

Short answers, each with the number from this repository that backs it.

- **EER vs minDCF vs actDCF.** EER is threshold-free and symmetric; minDCF prices a miss and a false alarm at the
  challenge's costs (C_miss 1, C_fa 10, P_spoof 0.05) at the best threshold, which is why ASVspoof 5 made it primary.
  actDCF uses the threshold the system actually commits to, so it needs calibrated scores: R4d's actDCF is 0.340 on raw
  scores and 0.204 after the dev-fitted calibration, against a minDCF of 0.201.
- **Held-out attacks and codecs, dev-only selection.** All 16 eval attacks and all codecs are unseen in training. The
  headline rule (lowest full-dev minDCF among R4, R5, R4d) was committed to METHOD.md before any eval score existed, and
  evaluate.py has no path from eval metrics to a choice. The rule picked R4d (7.24% EER); R5 is better on eval (6.51%)
  and is not promoted.
- **Open vs closed, and the 29% baseline.** WavLM pretraining and the 2019 LA data make every run here open-condition;
  the AASIST baseline (29.12%) is closed-condition, so beating it is not the claim. The open-condition reference is the
  best published fused system at 2.59%; a single model at 6.51–7.24% is not state of the art.
- **What WavLM brings, and a confound.** Self-supervised features learned by masked prediction on real speech carry
  fine spectral and temporal structure that vocoders get wrong. The learned layer weights stayed within 1.8% of uniform
  in R1–R3, so no single layer dominates here. WavLM-base was pretrained on LibriSpeech (960 h of LibriVox audiobooks),
  and ASVspoof 5's bona fide speech comes from Multilingual LibriSpeech, also LibriVox, so the front end may have heard
  some of the same speakers; this project does not control for that.
- **AASIST.** Two graph-attention branches, one over spectral sub-bands and one over time frames of the encoder output,
  combined in a heterogeneous stacking layer, so an artefact localised in frequency and one localised in time can both
  reach the decision.
- **G.711 μ-law and band-limiting.** 8 kHz sampling keeps only 0–4 kHz (narrowband telephony passes about 0.3–3.4 kHz),
  and μ-law compands each sample to 8 bits. Vocoder artefacts above 4 kHz are simply removed, which is why R3 goes from
  6.08% EER on uncompressed audio to 13.01% on the phone codecs.
- **Packet-loss concealment as a false-alarm source.** Concealment repeats or zeros 20 ms frames, which produces
  discontinuities and periodic repetitions that look like synthesis glitches to a CM; it is one reason codecs multiply
  false alarms (R4d flags 1.53% of real speech on C00 but 6.84% on the phone group at the dev threshold).
- **RawBoost.** Linear and non-linear convolutive noise, impulsive signal-dependent noise, stationary signal-independent
  noise. Here it hurt: dropping it improved eval EER by 1.05 points (paired CI 0.98–1.13).
- **Adversarial robustness.** Malafide (A18, A20, A23) filters spoofs adversarially against a CM: R4d's mean EER on
  them is 6.54% vs 4.27% on ordinary TTS/VC. White-box PGD on the waveform takes spoof miss to 100% at 26–45 dB SNR,
  and one epoch of PGD fine-tuning did not fix it.
- **False-positive cost and the threshold.** A family product ships one threshold and pays for every false alert in
  trust. Ours was fixed on dev at 1% real-speech false alarm; on phone-channel eval audio it is 6.84–7.93% per window
  and, through the two-window alert rule, 42.5% of simulated 40-second genuine calls. The fix is calibrating on carrier audio;
  the live test (one genuine 68-second call, no alert) is the first step.
- **Streaming design.** 4 s windows every 1 s, micro-batched across calls up to 16 windows, bounded queue with
  drop-oldest per stream as back-pressure, EMA + two consecutive windows for the alert. Three latency scopes: model
  only (L1), queue + model (L2), first audio byte of the window to result delivered (L3). TensorRT FP16 holds L3 p95
  17.7 ms at 64 concurrent calls with no dropped windows.
- **Privacy and consent.** The service stores scores, never audio. California requires all-party consent to record
  confidential calls (Penal Code §632), so live tests used the owner's own voice and providers' stock TTS voices; no
  real person's voice was cloned.
- **Next.** Calibrate on real carrier calls; a dev set with codecs so selection rewards channel robustness; newer
  generative TTS (the live test suggests Polly generative and Google Neural2 evade it); an NPU build (fp32 runs on a
  Galaxy S25's GPU and CPU at 231 ms per window, and its QNN build fails to allocate on the NPU); fusing this score with Guardian Line's transcript scorer.
