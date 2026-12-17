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

<!-- pending: Malafide (A18, A20, A23) vs ordinary TTS/VC for R4 -->

## 6. The operating point

<!-- pending: at the dev threshold rejecting 1% of real callers, how many synthetic calls get through on eval and on
the phone group; why a family product cares about this number and not EER -->

## 7. Limits

<!-- pending: seeds, first-4 s scoring, 2023–24 TTS systems, no real phone calls (or: the live Twilio test), calibration
fitted on dev with different attacks -->

## Interview notes

<!-- pending: short answers with numbers from this repo for the questions in the brief's section 13 -->
