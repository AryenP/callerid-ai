# Design contract

Interfaces every module builds against. Change this file before changing an interface.

## Conventions
- Python 3.12 (the NGC `pytorch:26.11-py3` image). Type hints, no boilerplate comments, docstrings only where the behaviour is not obvious from the name.
- Audio is `np.ndarray`, `float32`, mono, 16 kHz, nominal range [-1, 1], unless a function name says 8 kHz or int16.
- **Score convention (everywhere):** higher = more likely bona fide (ASVspoof convention). Model logits are `(B, 2)` with **index 1 = bonafide, index 0 = spoof**; `score = logits[:, 1] - logits[:, 0]`. Labels: `1 = bonafide, 0 = spoof`.
- Randomness: functions that draw random numbers take `rng: np.random.Generator` (or `torch.Generator`) explicitly. Deterministic under a fixed seed.
- Data root: env `CALLERID_DATA`, default `/data/asvspoof` (container) = `~/data/asvspoof` (host). Layout: `2019/LA/...` (unzipped LA.zip), `5/` (ASVspoof 5 tars extracted in place; protocol TSVs under `5/ASVspoof5_protocols/` or wherever the tar put them: discover and record in `callerid/data/protocols.py`).
- Nothing imports `torchaudio`, `fairseq`, `pydub` or `audioop`. Resampling is `scipy.signal.resample_poly`.
- Tests (`tests/`) run on CPU with no dataset, using tiny synthetic fixtures, in under a minute total. `pytest -q` from the repo root.

## `callerid.data`
```python
# protocols.py
def load_protocol(dataset: Literal["la19", "asv5"], split: Literal["train", "dev", "eval"], root: Path | None = None) -> pd.DataFrame
# columns: utt_id str, path str (absolute FLAC path), key {"bonafide","spoof"}, label int {1,0}, attack str ("A01".. or "-"),
#          codec str ("C00".."C11"; la19 rows and asv5 train/dev rows are "C00"), codec_q str, speaker str, gender str,
#          split str, dataset str
def load_split_list(name: str) -> list[str]           # data/splits/<name>.txt, one utt_id per line
# splits.py
def make_dev_sel(df_dev: pd.DataFrame, n: int = 20000, seed: int = 0) -> list[str]   # stratified by attack x key
# dataset.py
class CMDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, mode: Literal["train", "score"], n_samples: int,
                 augment: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None, seed: int = 0)
    def __getitem__(self, i) -> dict   # {"wave": FloatTensor[n_samples], "label": int, "utt_id": str}
    # train: random crop of n_samples (repeat-pad if shorter), then augment(wave, rng)
    # score: first n_samples (repeat-pad if shorter), no augment
class BalancedEpochSampler(torch.utils.data.Sampler):
    def __init__(self, df: pd.DataFrame, n_per_epoch: int = 40000, seed: int = 0)   # all bonafide + equal spoof, spoof spread evenly over attacks
    def set_epoch(self, epoch: int) -> None
```
Default lengths: train crop **64,000**; scoring **64,600** (AASIST convention); 2 s row uses **32,000**.

## `callerid.aug`
```python
# g711.py          (NumPy, exact ITU G.711 segment quantisation)
def mulaw_encode(x: np.ndarray) -> np.ndarray[uint8]; def mulaw_decode(u: np.ndarray[uint8]) -> np.ndarray[float32]
def alaw_encode(x) -> uint8;                           def alaw_decode(a) -> float32
# ffmpeg_codecs.py (subprocess pipes; s16le 8 kHz in and out; raises CodecError with ffmpeg stderr on failure)
def gsm_roundtrip(x8k: np.ndarray[int16]) -> np.ndarray[int16]
def g726_roundtrip(x8k: np.ndarray[int16], bitrate: int = 32000) -> np.ndarray[int16]
def available_encoders() -> set[str]
# packet_loss.py
def gilbert_elliott_mask(n_frames: int, loss_rate: float, mean_burst: float, rng) -> np.ndarray[bool]   # True = lost
def apply_packet_loss(x8k: np.ndarray[float32], mask: np.ndarray[bool], concealment: Literal["zero", "repeat"], frame: int = 160) -> np.ndarray[float32]
# rawboost.py      (vendored from TakHemlata/RawBoost-antispoofing, MIT header kept; wrapper below)
class RawBoostAugment:  def __init__(self, cfg: dict); def __call__(self, x: np.ndarray, rng) -> np.ndarray
# telephony.py
class TelephonyAugment:  def __init__(self, cfg: dict); def __call__(self, x: np.ndarray, rng) -> np.ndarray   # length-preserving, float32, |x| <= 1
class Compose: list of callables with the same signature
def build_augment(cfg: dict | None) -> Callable | None   # from the `aug:` block of a run config
```
Default `aug:` config block (R4):
```yaml
aug:
  telephony: {p: 0.6, bandpass_p: 0.5, codec_weights: {mulaw: 0.35, alaw: 0.25, g726: 0.2, gsm: 0.2},
              loss_p: 0.5, loss_rate: [0.01, 0.10], burst: [1.0, 3.0], conceal_repeat_p: 0.7}
  rawboost: {p: 0.5, algo: 5}
  gain_db: 6.0
```

## `callerid.models`
```python
# aasist_backend.py  (port of TakHemlata/SSL_Anti-spoofing model.py back end; MIT header kept; no fairseq/torchcontrib)
class AASISTBackend(nn.Module):   def forward(self, feats: Tensor[B, T, D_in]) -> Tensor[B, 2]
# ssl_cm.py
class SSLAASIST(nn.Module):
    def __init__(self, ssl_name: str = "microsoft/wavlm-base", layer_weighting: bool = True,
                 freeze_feature_encoder: bool = True, backend_cfg: dict | None = None)
    def forward(self, wave: Tensor[B, T]) -> Tensor[B, 2]        # applies per-utterance zero-mean/unit-var if the SSL config says do_normalize
    def param_groups(self, lr_ssl: float, lr_backend: float) -> list[dict]
    @property layer_weights -> Tensor | None                     # softmax-normalised, for logging
def score_from_logits(logits: Tensor[B, 2]) -> Tensor[B]
# aasist_orig.py  (clovaai/aasist, MIT; released weights load with strict=True)
class AASISTOriginal(nn.Module):  forward(wave: Tensor[B, 64600]) -> Tensor[B, 2] in the same index convention
def load_aasist_original(weights_path: Path, config_path: Path | None = None) -> AASISTOriginal
```
Checkpoint: `torch.save({"model": state_dict, "config": run_cfg, "epoch": int, "dev_metrics": dict, "git_sha": str}, path)`.

## `callerid.eval`
```python
# metrics.py (own implementation)
def eer(bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]                       # (eer, threshold)
def min_dcf(bona, spoof, c_miss=1.0, c_fa=10.0, p_spoof=0.05) -> tuple[float, float]       # (mindcf, threshold); beta = (c_miss/c_fa)*(1-p)/p
def act_dcf(bona_llr, spoof_llr, c_miss=1.0, c_fa=10.0, p_spoof=0.05) -> float             # threshold = -log(beta) on LLR scores
def cllr(bona_llr, spoof_llr) -> float
def rates_at(threshold, bona, spoof) -> tuple[float, float]                                # (bona_far, spoof_miss)
def threshold_at_bona_far(bona, far: float = 0.01) -> float
# calibrate.py
def fit_llr_calibration(bona_dev, spoof_dev) -> tuple[float, float]                        # logistic regression (a, b): llr = a*score + b
def apply(a, b, scores) -> np.ndarray
# bootstrap.py (vectorised; 680k scores must take seconds, not minutes)
def bootstrap_ci(bona, spoof, metric: Callable, n: int = 1000, seed: int = 0) -> tuple[float, float]
def paired_bootstrap_diff(bona_a, spoof_a, bona_b, spoof_b, metric, n=1000, seed=0) -> tuple[float, float, float]  # (diff, lo, hi)
# breakdown.py
def breakdown(scores: pd.DataFrame, protocol: pd.DataFrame, by: Literal["codec", "attack", "phone_group", "overall"], ...) -> list[dict]  # rows for results.csv
# official_check.py: runs the official asvspoof5 evaluation package (cloned outside the repo, path via env ASVSPOOF5_PKG) on a score file and compares
```
Score files: `scores/<run>/<set>.tsv`, tab-separated, header `utt_id\tscore`, one row per utterance, resumable writer.

## `callerid.serve` and `callerid.bench`
```python
# model_runner.py
class ModelRunner(Protocol):
    window_samples: int                                            # 64000
    def score(self, waves: np.ndarray[B, window_samples]) -> np.ndarray[B]   # raw scores
    calibration: tuple[float, float]; thresholds: dict             # {"synthetic": float, "uncertain": float} on calibrated p
class DummyRunner(ModelRunner)      # deterministic, CPU, for tests and the bench harness without a checkpoint
class TorchRunner(ModelRunner)      # loads a checkpoint via callerid.models.ssl_cm, bf16 autocast, inference_mode, warm-up
class OnnxRunner(ModelRunner)       # onnx_runner.py: onnxruntime CPU over a callerid.export file (fp32 or int8) and its sidecar; no torch import
class TrtRunner(ModelRunner)        # trt_runner.py: TensorRT FP16 (ModelOpt AutoCast + strongly typed engine), cached per ONNX sha/TRT/GPU; "<run>@<sha8>+trt-fp16"
# sidecar.py: torch-free <model>.onnx.json read/write; calibration_for(meta, variant) picks calibration_<variant> by file suffix
# stream.py: per-stream ring buffer, 4.0 s window / 1.0 s hop, silence floor, mu-law LUT decode, 8k->16k resample_poly
# twilio.py: parse Twilio Media Streams JSON (connected/start/media/stop; sequenceNumber is a string; frame size not assumed); score only track "inbound"
# app.py: FastAPI; /ws/twilio, /ws/pcm (binary s16le 16 kHz), /healthz; one asyncio.Queue, one inference task, micro-batch <= 16, drop-oldest per stream
#   side channel (Twilio <Start><Stream> is one-way, so results cannot go back on the audio socket):
#   GET /results/{stream_id} -> {"stream_id", "active", "latest", "history": last history_len (32) results, "custom"?}; 404 unknown; kept retain_s (300 s) after close, at most retain_max (1024) closed streams
#   WS /ws/results[?stream_id=] -> every result (or one stream's) plus a {"event":"summary"} message at stream close, as JSON text; per-subscriber queue of subscriber_bound (64), drop-oldest, counted in /healthz "subscribers"
#   --webhook-url -> POST {"event": "alert", ...result} on each alert false->true edge and {"event": "summary", "stream_id", "windows_scored", "max_p_ema", "alert_fired", "duration_ms", "custom"?} at close;
#                    httpx.AsyncClient, 2 s timeout, fire-and-forget, failures logged and counted in /healthz "webhook"
# result JSON: {"stream_id", "window_end_ms", "score", "p_synthetic", "decision": "likely_real|uncertain|likely_synthetic", "model", "latency_ms": {"inference", "server"},
#               "p_ema", "alert", "custom"?}   # custom = Twilio start customParameters, present only when the start message had any
# bench/replay_client.py: replays audio as Twilio media messages, 20 ms frames on an absolute schedule (loop.time()), N concurrent calls, logs L3 per window
# bench/latency_offline.py: L1 with CUDA events (200 warm-up, 2000 timed, 3 fresh processes), p50/p95/p99
# bench/gpu_state.py: NVML clocks/temp/power snapshot (as in EdgeBench)
# bench/ttd_batch.py: 200 spliced (bona fide -> unseen attack) + 200 bona fide calls through G.711 and the service's own
#   InferenceService in-process; seconds of spoofed speech to the alert, never-detected fraction, false-alert rate, bootstrap CIs
# GET /dashboard -> static/dashboard.html (live monitor on /ws/results); GET /dashboard/config -> thresholds + alert rule
```

## `callerid.export` (ONNX)
```python
# onnx_export.py
def export_onnx(model: SSLAASIST, path, window_samples: int = 64000, opset: int = 17, dynamo: bool = False,
                dynamic_time: bool = False, meta: dict | None = None) -> Path   # fp32 wave[batch, T] -> logits[batch, 2]
def export_checkpoint(checkpoint_path, out_path, **kw) -> Path   # torch.load -> SSLAASIST -> export_onnx, sidecar filled from the checkpoint
def quantize_int8(onnx_path, out_path=None) -> Path              # ORT quantize_dynamic, QUInt8 weights on MatMul/Gemm; default <stem>.int8.onnx
def parity(torch_scores, onnx_scores, labels=None, max_abs_tol=0.05) -> dict
#   {"n", "max_abs_diff", "mean_abs_diff", "pass", + with labels: "eer_torch", "eer_onnx", "eer_match_2dp"}
# serve/onnx_runner.py
class OnnxRunner(ModelRunner)   # onnxruntime CPU; name "<run>@<sha8>+onnx" or "+onnx-int8"; no torch import
```
- Batch is a dynamic axis; time is fixed at `window_samples` (what Qualcomm AI Hub compiles best; `dynamic_time=True` for ORT-only use). Input `wave`, output `logits`, same index convention as the model.
- Exporter: the TorchScript exporter by default, which keeps opset 17; `dynamo=True` tries the torch.export-based one (writes opset 18) and falls back to TorchScript when it raises. `onnxscript` is needed for the dynamo path and is not in the `export` extra.
- Sidecar `<path>.onnx.json`, written by every export and copied by `quantize_int8`: `run, front_end, window_samples, opset, exporter, git_sha, calibration [a, b], thresholds {synthetic, uncertain}, int8`. Calibration and thresholds come from the checkpoint by the same lookup TorchRunner uses (`model_runner.load_calibration`), so an ONNX file is served without its checkpoint.
- Parity gate (fp32 export vs torch, raw scores): |diff| < 0.05 on every utterance and EER equal to 2 dp when labels are given. int8 is reported, not gated.
- int8: dynamic quantisation fails the per-utterance gate, so the sidecar may carry `calibration_int8`/`thresholds_int8`, fitted on dev scores of the int8 graph by `python -m callerid.serve.onnx_runner <run>.int8.onnx --dev asv5:dev`. Its activation scales are per input tensor, so a window's int8 score depends on its batch: OnnxRunner runs int8 one window per call, which keeps callers independent.
- CLI: `python scripts/export_onnx.py --checkpoint checkpoints/<run>/best.pt --out export/<run>.onnx [--int8] [--parity 64]` prints the parity JSON and exits 1 if fp32 parity fails. Serve: `python -m callerid.serve.app --onnx export/<run>.int8.onnx [--threads 4]` or `--trt export/<run>.onnx` (mutually exclusive with `--checkpoint` / `--dummy`).
- TensorRT: `python scripts/build_trt.py --onnx export/<run>.onnx --checkpoint ... --parity 800 --parity-data la19:eval` builds the FP16 engine and runs the same gate against torch fp32.
- On device: `python scripts/aihub_profile.py --checkpoint ... [--frontend-only] [--submit]` compiles and profiles on Qualcomm AI Hub (dry run without `--submit`); rows land in results.csv with scope `L1-device`.
- Install: `pip install -e ".[export]"` (`onnx`, `onnxruntime`).

## Evaluation extras
```python
# callerid/adversarial/pgd.py
def pgd_attack(model, wave, eps, steps=10, alpha=None, target="bonafide", generator=None) -> Tensor   # L-inf on the waveform, eval mode, frozen weights
def pgd_augment(model, wave, labels, eps, steps) -> Tensor        # spoof rows only, for adversarial fine-tuning
# scripts/pgd_eval.py -> results/raw/pgd_<run>.json: clean vs adversarial spoof miss at the dev 1% FAR threshold, per eps
# callerid/freshtts: build_set.py (one zero-shot TTS system per venv; references only from corpus bona fide; 16 kHz + G.711 copy),
#   protocol.py (load_protocol("freshtts", "eval") via callerid.data.protocols)
# callerid/score.py --crops N: N evenly spaced 4 s crops averaged -> *_mc<N> score files; callerid/evaluate.py --crops N reads them
# callerid/report/paper.py: paper/generated/macros.tex + table_*.tex from results.csv; --check validates main.tex statically
# callerid/report/layers.py: softmaxed SSL layer weights per checkpoint -> results/raw/layer_weights_<run>.json + plot
```
- Datasets: `la19`, `asv5`, `la21` (ASVspoof 2021 LA eval; `codec` = transmission condition LA-C1..C7, `codec_q` = site) and `freshtts`.
  `breakdown.CODEC_GROUPS` names the pooled groups per dataset (asv5: C08-C11; la21: codec types seen in augmentation vs unseen).

## `results/results.csv`
Single source of truth; `callerid/report/results.py` has `append_rows(path, rows: list[dict])` and the exact column list:
`run, model, front_end, train_set, aug, eval_set, subset, condition, attack, metric, value, ci_low, ci_high, n_bona, n_spoof, scope, concurrency, p50_ms, p95_ms, p99_ms, gpu, clocks_locked, commit, timestamp, notes`.
Tables and plots are generated from it. Nobody types a number into a Markdown file.

## Run config (`configs/*.yaml`)
```yaml
run: r4_wavlm_asv5_tel
front_end: microsoft/wavlm-base
layer_weighting: true
train: {dataset: asv5, extra: []}          # extra: [la19] adds 2019 LA train (unweighted union)
# or: train_sets: [{dataset: asv5, split: train, weight: 0.8}, {dataset: la19, split: train, weight: 0.2}]
#     weighted: each corpus gets its share of n_per_epoch, balanced bona fide/spoof within the corpus (callerid/data/mix.py)
select: {dataset: asv5, split_list: dev_sel}
aug: {...}                                 # see callerid.aug; null for R3
optim: {lr_ssl: 1.0e-5, lr_backend: 1.0e-4, weight_decay: 1.0e-4, warmup_steps: 1000, batch_size: 24, grad_accum: 1,
        epochs: 8, n_per_epoch: 40000, grad_clip: 1.0, patience: 3}
crop_samples: 64000
seed: 0
```
