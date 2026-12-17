# Handoff: wiring CallerID-AI into Guardian Line's Twilio stack

*For the Claude Code session on the MacBook that holds the Guardian Line project. Written by the CallerID-AI build
session on the Windows PC. Numbers marked PENDING are filled in when the corresponding run finishes; do not copy a
PENDING value anywhere.*

## What exists

- Repository `AryenP/callerid-ai` (Apache-2.0). The service is `python -m callerid.serve.app`, a FastAPI WebSocket server
  with `/ws/twilio` (Twilio Media Streams JSON, μ-law 8 kHz, inbound track only), `/ws/pcm` (binary s16le 16 kHz) and
  `/healthz`. One JSON result per 4-second window every second:
  `{"stream_id","window_end_ms","score","p_synthetic","p_ema","decision","alert","model","latency_ms":{"inference","server"}}`.
- Checkpoints: PENDING (Hugging Face link once the headline run is evaluated). Until then the R2 checkpoint
  (`wav2vec2-base + AASIST`, trained on ASVspoof 2019 LA) runs the service for integration work; its scores are not the
  headline numbers.
- Container: `make build` then `make serve` on a machine with an NVIDIA GPU; CPU-only serving is possible for integration
  tests with `--device cpu` (slow but functional).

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
   the two-consecutive-window rule (`alert`). Measured eval false-alarm and miss rates at that threshold: PENDING.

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

## Privacy and consent

California is an all-party-consent state for recording confidential communications (Penal Code §632). The test calls
are your own, score-only, and no audio is stored. Anything beyond that (other people's calls, storing audio) needs a
consent and notice design and a conversation with counsel; see `docs/INTEGRATION.md`.

## Open items the build session still owes

- Headline checkpoint and calibration file (R4 or R5, chosen on dev).
- Measured latency table (Table 5) so the capacity line in INTEGRATION.md is real.
