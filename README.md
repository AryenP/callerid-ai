# CallerID-AI

Is this caller's voice synthetic? A telephony-robust anti-spoofing countermeasure: a **WavLM-base** front end with an
**AASIST** graph-attention back end, trained with **phone-channel augmentation** (8 kHz G.711 μ/A-law, G.726, GSM,
bursty packet loss, RawBoost), evaluated with the **official ASVspoof 5 metrics** on 16 unseen attacks and 12 codec
conditions it never saw, and served as a **WebSocket service that speaks Twilio's media-stream format** with measured
per-window latency.

<!-- BEGIN:table2 -->
| System | Condition | minDCF | EER % | actDCF (raw → calibrated) | Cllr | Spoof miss @ dev 1% bona fide FAR |
|---|---|---|---|---|---|---|
| Official baseline B02, AASIST | closed (published) | 0.7106 | 29.12 | 0.9298 | 4.0014 | — |
| Official baseline B01, RawNet2 | closed (published) | 0.8266 | 36.04 | 0.9922 | 4.0935 | — |
| Best closed submission | closed (published) | 0.2436 | 8.61 | — | — | — |
| Best open submission (fused) | open (published) | 0.0750 | 2.59 | — | — | — |
<!-- END:table2 -->

<!-- BEGIN:table3_phone -->
—
<!-- END:table3_phone -->

**Reproduce:** `make build && make data-check && make test && make train RUN=r4_wavlm_asv5_tel && make score RUN=r4_wavlm_asv5_tel SET=all && make eval RUN=r4_wavlm_asv5_tel && make report`

Method, gates and conventions: [docs/METHOD.md](docs/METHOD.md). What a phone line does to a deepfake detector:
[docs/WRITEUP.md](docs/WRITEUP.md). Product integration: [docs/INTEGRATION.md](docs/INTEGRATION.md).
Interfaces: [docs/DESIGN.md](docs/DESIGN.md).

## Data

Audio is never redistributed; this repository holds utterance lists, scores and metrics only.

- **ASVspoof 2019 LA** (fast iteration): © 2019 The Centre for Speech Technology Research, University of Edinburgh,
  ODC-By 1.0. Yamagishi et al., doi:10.7488/ds/2555. [Zenodo 6906306](https://zenodo.org/records/6906306).
- **ASVspoof 5 Track 1** (headline): ODC-By 1.0; bona fide audio CC BY 4.0 (Multilingual LibriSpeech). Wang et al. 2024,
  doi:10.21437/ASVspoof.2024-1. [Zenodo 14498691](https://zenodo.org/records/14498691).

`scripts/fetch_data.sh` downloads both, verifies MD5s, and extracts one archive at a time.

## Licence

Code: Apache-2.0 (see LICENSE and NOTICE). Fine-tuned WavLM checkpoints inherit CC BY-SA 3.0 (the licence the
`microsoft/wavlm-base` card links to) and are released separately with MODEL_CARD.md. The CPU demo in `space/` is
published with `scripts/publish_hf.py`, which is a dry run unless given `--push`.
