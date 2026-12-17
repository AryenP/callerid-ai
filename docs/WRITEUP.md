# What a phone line does to a deepfake detector

*Every number below is measured by this repository and generated from `results/results.csv`; nothing is quoted from
other systems except where a published row is labelled as such.*

## 1. Setup

<!-- pending: two sentences on the SSL + AASIST countermeasure and what ASVspoof 5 eval contains (16 unseen attacks,
12 codec conditions, 4 of them narrowband phone channels) -->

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
