# Adding an AI-voice signal to a family call-screening product

This note describes how the detector in this repository would sit next to a per-turn transcript scorer in a
family phone-scam protection service. It is written against public telephony interfaces (Twilio Media Streams)
and makes no reference to any specific product's code, prompts, vendors or data.

## Where it sits

A transcript scorer judges *what is said*: an LLM reads each turn and rates it for scam patterns. The
countermeasure here judges *whether the voice is real*. They fail differently, which is the reason to run both:
a cloned voice reading an innocuous script passes a content scorer, and a real human scammer passes the voice
detector. The two signals are combined downstream, not fused inside either model.

```
caller ──► telephony provider ──► <Start><Stream track="inbound_track"/> ──► ws://cm/ws/twilio ──► per-window JSON
                       │                                                                    │
                       └──► speech-to-text ──► per-turn LLM scorer ◄── attach latest p_synthetic + decision per turn
```

## Interface

- **Input.** A unidirectional, inbound-only media stream (`<Start><Stream url="wss://.../ws/twilio" track="inbound_track"/>`),
  which does not touch the call audio. Messages are Twilio's documented `connected` / `start` / `media` / `stop` JSON;
  `media.payload` is base64 μ-law at 8 kHz. Frame size is not assumed; the service buffers by payload length and timestamp.
  Providers that send 16 kHz linear PCM (Telnyx, Vonage) use `/ws/pcm` with binary frames.
- **Output.** One JSON object per 4-second window, every second once speech has started:
  `{"stream_id", "window_end_ms", "score", "p_synthetic", "decision", "alert", "model", "latency_ms": {"inference", "server"}}`.
  `p_synthetic` is the dev-calibrated posterior, not a raw sigmoid. `decision` is one of `likely_real`, `uncertain`,
  `likely_synthetic` from two dev-set thresholds (the 1% and 5% bona fide false-alarm points).
- **Per-call rule.** The product recommendation is an exponential moving average of `p_synthetic` over windows, and an
  alert only when the EMA stays above the `likely_synthetic` threshold for **two consecutive windows**. The server exposes
  this as `alert`. Windows below the silence floor (dial tone, hold music, pauses) are not scored.
- **Consuming it.** The per-turn pipeline attaches the latest `p_synthetic`, `decision` and `alert` to each turn's record,
  so the transcript scorer can use it as a feature and the family alert can say "this voice may be AI-generated".
- **Getting results back from a one-way stream.** A `<Start><Stream>` socket only carries audio from Twilio, so the
  service also publishes results on a side channel, any of which the product can use:
  - `GET /results/{stream_id}` returns `{"stream_id", "active", "latest", "history", "custom"}`: the latest result,
    the last 32 results and whether the stream is still open; 404 for an unknown stream. Results stay readable for
    5 minutes after the call ends.
  - `WS /ws/results` pushes every result from every stream as JSON text, followed by one
    `{"event": "summary", ...}` message when a call ends; `?stream_id=MZ...` narrows it to one call.
    Each subscriber has its own bounded queue (oldest dropped when it falls behind), so a slow consumer cannot slow
    scoring or other subscribers.
  - `--webhook-url URL` POSTs `{"event": "alert", ...result}` the moment `alert` turns true and
    `{"event": "summary", "stream_id", "windows_scored", "max_p_ema", "alert_fired", "duration_ms"}` when the
    stream closes, with a 2 s timeout; failures are logged and counted in `/healthz` and never affect scoring.
  - Twilio `<Parameter>` values from the `<Stream>` element arrive as `customParameters` and are echoed in every
    result, the `GET` body and the summary as `"custom"`, so results can be matched to the product's own call id.

## Storage and privacy

- Persist **scores only**, never audio. A minimal table:

  | column | type | note |
  |---|---|---|
  | call_id | text | provider call SID |
  | window_end_ms | int | position in the call |
  | p_synthetic | real | calibrated |
  | decision | text | likely_real / uncertain / likely_synthetic |
  | model_version | text | `<run>@<commit>` from the JSON |

- California is an all-party-consent state for recording confidential communications (Cal. Penal Code §632), and the
  FCC's 2024 notice on AI robocalls raised real-time call-content analysis as a privacy question
  ([Federal Register, 2024-19028](https://www.federalregister.gov/documents/2024/09/10/2024-19028/implications-of-artificial-intelligence-technologies-on-protecting-consumers-from-unwanted-robocalls)).
  Whether ephemeral, score-only analysis counts as recording is a question for counsel; the product needs a consent and
  notice design either way. This note states the question and does not answer it.
- The FCC ruled in February 2024 that AI-generated voices are "artificial" under the TCPA
  ([FCC](https://www.fcc.gov/document/fcc-makes-ai-generated-voices-robocalls-illegal)), which is the regulatory context
  for flagging them.

## Thresholds and what they cost

Start from the dev-set threshold that rejects 1% of real callers and the two-window rule. The measured eval numbers at
that fixed threshold, overall and on the narrowband phone codecs, are in the README (Table 2 and Table 3) and are the
trade-off a product owner should look at: the false-alarm rate on real callers is the number a family product cannot
afford to get wrong, more than EER.

<!-- BEGIN:integration_numbers -->
Measured values are filled in by `make report` once the headline run is evaluated.
<!-- END:integration_numbers -->

## Capacity

Table 5 (`results/tables/table5_service.md`) gives p50/p95 latency per window at 1, 4, 16 and 64 concurrent calls on
one RTX 4070 (bf16, 4 s window, 1 s hop, 60 s synthetic Twilio calls). At 64 calls no window was dropped and the
end-to-end p95 stayed near 115 ms, a ninth of the 1 s hop, with the GPU about a third busy; the test did not go
higher, so 64 is a measured floor on capacity, not a ceiling. Two caveats for planning: single-call latency (~110 ms)
is higher than at 4 calls (~50 ms) because the idle GPU drops to a low power state (METHOD.md, Environment), and
all calls here are synthetic audio on a loopback socket, so real network time comes on top of L3. A CPU path exists
(`--onnx` with the int8 export) for hosts without a GPU; its latency is not in the table yet.

## Known gaps

- Training and evaluation data are ASVspoof 5 (TTS and voice-conversion systems from 2023–24). Voices from current
  commercial cloning services are not covered unless the fresh-attack evaluation in the write-up says so.
- No real carrier audio was used; the narrowband conditions are codec simulations plus, where reported, ASVspoof 2021's
  transmitted audio.
- Adversaries can target the detector (the Malafide rows in Table 4 are attacks crafted against this back end).
- Any model update needs the same evaluation gate before deployment: official-package parity, codec table, operating point.
- The detector is a signal, not a verdict. It must not be used to accuse an individual.
