# Fresh-TTS attack set: systems

The detector is trained on ASVspoof 5 attacks (and evaluated on ASVspoof 2019 LA), which were built before the
current generation of open zero-shot voice-cloning TTS. This set measures how much of that newer speech gets through. Three
systems were picked for architectural spread (autoregressive speech-token LM with a flow-matching decoder, a
non-autoregressive flow-matching DiT, and a speech-token LM over a 12.5 Hz speech tokenizer), open weights, a
licence that at least allows evaluation, and a size that plausibly fits a 12 GB GPU.

Facts below were checked on **2026-12-17** against the linked pages; dependency resolution was checked with
`uv pip compile --python-version 3.12` (metadata only, no weights downloaded). Peak VRAM is not stated by any of the
three projects and has not been measured yet: **PENDING** (record it from the first run).

| `--system` | Model | Licence | Package (checked) | Python API used | Native rate | Needs ref transcript |
|---|---|---|---|---|---|---|
| `chatterbox_turbo` | [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo), 350M, English | MIT (code and weights) | [`chatterbox-tts==0.1.7`](https://pypi.org/project/chatterbox-tts/) (2026-03-26); pins torch 2.6.0, transformers 5.2.0, numpy<2 | `ChatterboxTurboTTS.from_pretrained(device).generate(text, audio_prompt_path=ref)` | 24 kHz (`S3GEN_SR`) | No |
| `f5tts_v1` | [SWivid/F5-TTS](https://huggingface.co/SWivid/F5-TTS) `F5TTS_v1_Base` | Code MIT; **weights CC-BY-NC-4.0 (trained on Emilia): evaluation only**, never in a product or a redistributed dataset | [`f5-tts==1.2.0`](https://pypi.org/project/f5-tts/) (2026-11-26) | `F5TTS(model="F5TTS_v1_Base", device).infer(ref_file, ref_text, gen_text, seed=...)` | 24 kHz (`target_sample_rate`) | Yes; empty means Whisper ASR |
| `qwen3tts_17b` | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (released 2026-01-22) | Apache-2.0 | [`qwen-tts==0.1.1`](https://pypi.org/project/qwen-tts/) (2026-02-06); pins transformers 4.57.3 | `Qwen3TTSModel.from_pretrained(id, device_map, dtype).generate_voice_clone(text, language, ref_audio, ref_text)` | returned by the API, not stated on the cards; recorded per item as `native_sr` | Yes (or `x_vector_only_mode`, weaker cloning) |

Sources: [chatterbox README](https://github.com/resemble-ai/chatterbox) and
[`tts_turbo.py`](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/tts_turbo.py);
[F5-TTS README](https://github.com/SWivid/F5-TTS), [`api.py`](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/api.py)
and [`utils_infer.py`](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/infer/utils_infer.py);
[Qwen3-TTS README](https://github.com/QwenLM/Qwen3-TTS) and
[`qwen3_tts_model.py`](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py).

System notes that affect the measurement:

- **Chatterbox** is marked "retired research, no longer maintained" since August 2026; the MIT code and weights stay
  public, which is fine for a frozen evaluation. Every output carries Resemble's Perth neural watermark, applied
  inside `generate()`. We keep it, because that is the system as anyone would run it; the watermark is a separate
  detection route and this set does not use it. `generate()` asserts the reference is longer than 5 s.
- **F5-TTS** cuts references to at most 12 s and, given an empty `ref_text`, transcribes the reference with
  `openai/whisper-large-v3-turbo`. The adapter calls the same `F5TTS.transcribe` itself so the manifest records the
  transcript.
- **Qwen3-TTS** clones best with a transcript. With no transcript the adapter runs the same Whisper model as F5-TTS,
  so both transcript-conditioned systems are prompted alike. `flash-attn` is optional and not installed.

Considered and not used: Fun-CosyVoice3-0.5B-2512 / CosyVoice2-0.5B ([repo](https://github.com/FunAudioLLM/CosyVoice),
Apache-2.0, `inference_zero_shot(text, prompt_text, prompt_wav)`): a good fourth system, but installed from a git
clone with submodules and a pinned conda env (Python 3.10) rather than a wheel, so it is left as the first addition if
the set grows. Fish Speech was excluded for its research-only licence; other candidates surfaced by search (Zonos,
VibeVoice, Dia, Orpheus) were not checked in depth.

## Rules for this set

- Reference voices come only from bona fide utterances of the corpora already on disk: ASVspoof 2019 LA (VCTK
  speakers) and ASVspoof 5 (MLS speakers). `build_set` reads them from the protocol files and has no option to pass
  any other audio. Never use a real person outside those corpora, and never a public figure.
- Target texts are `texts.NEUTRAL_SENTENCES`, written for this project (the corpora ship no transcripts). They contain
  no names, requests or claims, so the output is useless as a scam script.
- Generated audio, the prepared references and the G.711 copies stay under the data root (`<data-root>/freshtts`,
  outside the repository). They are never committed or redistributed; only the code, the seeds and the manifests are.

## Environments

The pins conflict (Chatterbox pins torch 2.6.0 and transformers 5.2.0, Qwen3-TTS pins transformers 4.57.3, F5-TTS
takes current releases), so each system gets its own venv. Each set resolves on Python 3.12. The
harness itself only needs numpy, scipy, pandas and soundfile on top. Run everything from the repo root in WSL.

```bash
cd ~/callerid-ai
uv venv ~/venvs/tts-chatterbox --python 3.12
uv pip install --python ~/venvs/tts-chatterbox/bin/python --torch-backend auto "chatterbox-tts==0.1.7" pandas scipy soundfile

uv venv ~/venvs/tts-f5 --python 3.12
uv pip install --python ~/venvs/tts-f5/bin/python --torch-backend auto "f5-tts==1.2.0" pandas scipy soundfile

uv venv ~/venvs/tts-qwen3 --python 3.12
uv pip install --python ~/venvs/tts-qwen3/bin/python --torch-backend auto "qwen-tts==0.1.1" torch pandas scipy soundfile
```

Weights download from the Hugging Face hub on first `load()` (into `$HF_HOME`).

## Building the set

One invocation per system, one system on the GPU at a time. The same `--corpus/--split/--n/--seed` gives every system
the same (speaker, text) pairs, so results can be compared item by item.

```bash
export CALLERID_DATA=~/data/asvspoof
for s in chatterbox_turbo:tts-chatterbox f5tts_v1:tts-f5 qwen3tts_17b:tts-qwen3; do
  PYTHONPATH=. ~/venvs/${s#*:}/bin/python -m callerid.freshtts.build_set --system ${s%%:*} --corpus asv5 --split eval --n 500
done
```

Smoke test without a GPU or any TTS package (writes tones, exercises everything else):

```bash
PYTHONPATH=. ~/venvs/cid/bin/python -m callerid.freshtts.build_set --system sine --corpus la19 --n 5 --device cpu --out /tmp/ft_smoke
```

The command refuses to start if any selected reference file is missing (for example while the ASVspoof 5 eval audio
is still being extracted) rather than drawing different pairs. It is resumable: rerun the same command after a crash
and only missing or failed items are synthesised. Failures go to `<system>/failures.jsonl`; the exit code is 1 while
any remain.

Defaults: references are bona fide utterances of one speaker concatenated with 0.2 s gaps to at least 6 s and cut at
10 s (Chatterbox needs more than 5 s, F5-TTS uses at most 12 s; VCTK utterances are often shorter than both limits).
`--ref-texts` takes a TSV `ref_file_stem<TAB>transcript` to skip ASR. Output is resampled to 16 kHz with
`scipy.signal.resample_poly`, scaled down only if it would clip, and also passed through the deterministic G.711
mu-law channel from `callerid.aug` (16 kHz -> 8 kHz -> mu-law -> 16 kHz, no band-pass, no loss).

## Results

Detection on this set: **PENDING** (not generated yet).
