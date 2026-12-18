# Handoff: wiring CallerID-AI into Guardian Line's Twilio stack

*For the Claude Code session on the MacBook that holds the Guardian Line project. Written by the CallerID-AI build
session on the Windows PC. Numbers marked PENDING are filled in when the corresponding run finishes; do not copy a
PENDING value anywhere.*

## What exists

- Repository `AryenP/callerid-ai` (Apache-2.0). The service is `python -m callerid.serve.app`, a FastAPI WebSocket server
  with `/ws/twilio` (Twilio Media Streams JSON, μ-law 8 kHz, inbound track only), `/ws/pcm` (binary s16le 16 kHz) and
  `/healthz`. One JSON result per 4-second window every second:
  `{"stream_id","window_end_ms","score","p_synthetic","p_ema","decision","alert","model","latency_ms":{"inference","server"}}`.
- Headline checkpoint: **R4d** (`r4d_wavlm_asv5la19_tel`: WavLM-base + AASIST, ASVspoof 5 + 2019 LA train, telephony
  augmentation), chosen on dev by the rule fixed in `docs/METHOD.md` before any eval score existed. It lives on the PC
  at `checkpoints/r4d_wavlm_asv5la19_tel/best.pt` with its calibration `best.pt.calib.json`; the service runs there,
  so the MacBook needs no weights. ASVspoof 5 eval (680,774 utterances): EER 7.24%, minDCF 0.201; narrowband phone
  codecs C08-C11: EER 8.31%, minDCF 0.222 (`results/results.csv`).
- Three ways to serve it on the PC, all with the same API:
  - GPU, PyTorch: `make serve RUN=r4d_wavlm_asv5la19_tel` (end-to-end p95 108 ms at 64 concurrent calls).
  - GPU, TensorRT FP16: `python -m callerid.serve.app --trt export/r4d_wavlm_asv5la19_tel.onnx` (p95 17.7 ms at 64
    calls).
  - CPU only, int8 ONNX with its own calibration: `python -m callerid.serve.app --onnx
    export/r4d_wavlm_asv5la19_tel.int8.onnx --threads 4` (122 ms per window on 4 threads). Use this one for a live test
    while the GPU is busy; one call needs one window per second.

## What to do on the Guardian Line side

1. **Media stream.** On the call leg you already control with Twilio, add a unidirectional stream so the detector hears
   the caller without touching the call audio:
   ```xml
   <Start><Stream url="wss://<public-host>/ws/twilio" track="inbound_track"/></Start>
   ```
   The service must be reachable from Twilio: a tunnel (ngrok, cloudflared) to the PC's port 8000 is enough for the test.
   The PC runs the service; the MacBook only configures Twilio and consumes results.
2. **Results channel.** The service sends results back on the same WebSocket, which Twilio ignores on a unidirectional
   stream, so read them from the side channel instead. Pick one:
   - `GET http://<pc>:8000/results/<streamSid>` returns the latest result, the last 32 results and `active`; results
     stay readable for 5 minutes after the call ends.
   - `ws://<pc>:8000/ws/results?stream_id=<streamSid>` (or without the query for every call) pushes each result as it
     is scored, then one `{"event": "summary", "windows_scored", "max_p_ema", "alert_fired", "duration_ms"}` when the
     call ends. This is the easiest fit for a per-turn record.
   - Start the service with `--webhook-url https://<guardian-line>/callerid` to receive a POST the moment `alert`
     turns true and the same summary at call end.
   Put Guardian Line's own call id in the `<Stream>` as `<Parameter name="call_id" value="..."/>`; it comes back in
   every result and summary as `"custom": {"call_id": ...}`.
3. **Per-turn record.** Attach the latest `p_synthetic`, `p_ema`, `decision` and `alert` to each turn's record so the
   transcript scorer can use them as features and the family alert can say "this voice may be AI-generated".
4. **Storage.** Scores only, never audio: `cm_scores(call_id, window_end_ms, p_synthetic, decision, model_version)`.
5. **Thresholds.** Start from the dev-set 1%-false-alarm threshold shipped with the checkpoint (`best.pt.calib.json`) and
   the two-consecutive-window rule (`alert`). Per window on ASVspoof 5 eval, that threshold flags 7.93% of real speech
   and misses 6.54% of synthetic speech; on the phone codecs C08-C11 it flags 6.84% and misses 9.98%. The false-alarm
   rate is about eight times what dev promised, because eval audio has passed through codecs dev never contains.
   Treat `alert` as a signal for the family alert to mention, never as a verdict, and expect the live test's own
   bona fide calls to be what sets the production threshold.

## Live tests to run (your own voice only)

The rule for this project is that no real person's voice is cloned and no third party is called. The live test is:

1. Call the Twilio number from your phone and speak normally for 60 s. Expected: `decision` stays `likely_real`, no `alert`.
   Record the per-window `p_synthetic` series; it is the first real-carrier bona fide measurement of the project.
2. Play the blind playlist from a speaker into the phone: `C:\Users\aryen\Downloads\callerid-playlist\` on the PC
   (20 clips, 8 kHz WAV, 10 bona fide and 10 spoof over ten 2019 LA eval attacks, A08–A19; copy the folder to the
   MacBook). `manifest.csv` lists clip and duration only; `answer_key.csv` has the labels, so do not open it until
   the clips are scored. Expected: `alert` within a few windows on the spoof clips. Record the time to first alert per
   clip, then compare with the key. Regenerate with `python scripts/make_playlist.py --out <dir>` on the PC.
3. Repeat 1 in a noisy room and over speakerphone, to see the false-alarm side under realistic conditions.
4. Send the recorded JSON (no audio) back to the build session; it becomes the "live Twilio" row in the write-up.

## Live test so far (2026-12-17)

Served by the CPU int8 service on the PC behind a cloudflared quick tunnel; every result was recorded off
`/ws/results` (scores only) and turned into rows by `python -m callerid.bench.live_calls <jsonl> --run <run>`.

| Call | What was on the line | Windows | Alert | Median p(synthetic) |
|---|---|---|---|---|
| live-1 | owner's own voice, 68 s | 65 | no | 0.002 |
| synth-polly-joanna-neural | Amazon Polly Joanna (neural) | 28 | yes, at 16 s | 0.705 |
| synth-polly-matthew-neural | Amazon Polly Matthew (neural) | 20 | yes, at 6 s | 0.381 |
| synth-polly-ruth-generative | Amazon Polly Ruth (generative) | 29 | no | 0.126 |
| synth-google-neural2-d | Google Neural2-D | 24 | no | 0.132 |
| synth-google-chirp3-aoede (2 calls) | Google Chirp 3, voice Aoede | 24, 25 | yes, but from isolated spikes | 0.009, low |

Still to run: the blind playlist, a noisy room and speakerphone (steps 2–3 above). **Name every call's `call_id`
`live-<n>` for your own voice and `synth-<provider>-<voice>` for a stock TTS voice**; the converter labels calls from
that prefix. When those calls are in, refit the threshold on the `live-*` windows before any alert is shown to a family.

## Privacy and consent

California is an all-party-consent state for recording confidential communications (Penal Code §632). The test calls
are your own, score-only, and no audio is stored. Anything beyond that (other people's calls, storing audio) needs a
consent and notice design and a conversation with counsel; see `docs/INTEGRATION.md`.

## Open items the build session still owes

- Recalibration on carrier audio (see Thresholds). Through the shipped alert rule, on 200 spliced ASVspoof 5 calls sent
  through G.711 μ-law, R4d caught every spoofed call (median 3.0 s after the spoof began) but alerted on 42.5% of 200
  genuine 40-second calls. Do not surface `alert` to families until the threshold is refitted on bona fide calls from
  the live tests.
- A public Hugging Face copy of the weights (needs the owner's token; not needed for the live test).
