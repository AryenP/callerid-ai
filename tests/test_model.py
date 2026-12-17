import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2Config, WavLMConfig

from callerid.models import (
    AASIST_DEFAULTS,
    DO_NORMALIZE,
    SSLAASIST,
    AASISTBackend,
    AASISTOriginal,
    load_aasist_original,
)

AASIST_REF = Path(os.environ.get("AASIST_REF", "~/src/aasist")).expanduser()
AASIST_WEIGHTS = AASIST_REF / "models" / "weights" / "AASIST.pth"
AASIST_CONF = AASIST_REF / "config" / "AASIST.conf"


def tiny_config(kind: str = "wavlm"):
    common = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(16,) * 7,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        layerdrop=0.0,
        apply_spec_augment=False,
        vocab_size=32,
    )
    if kind == "wavlm":
        return WavLMConfig(num_buckets=32, max_bucket_distance=80, **common)
    return Wav2Vec2Config(**common)


def tiny_model(kind: str = "wavlm", **kwargs) -> SSLAASIST:
    torch.manual_seed(0)
    return SSLAASIST.from_ssl_config(tiny_config(kind), **kwargs)


def n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("kind", ["wavlm", "wav2vec2"])
@pytest.mark.parametrize("n_samples", [64_000, 64_600])
def test_forward_shapes(kind, n_samples):
    model = tiny_model(kind).eval()
    wave = torch.randn(4, n_samples, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        logits = model(wave)
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("autocast_backend", [False, True])
def test_bf16_autocast_finite(autocast_backend):
    model = tiny_model(autocast_backend=autocast_backend).eval()
    wave = torch.randn(4, 32_000, generator=torch.Generator().manual_seed(2))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(wave)
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()
    assert logits.dtype == (torch.bfloat16 if autocast_backend else torch.float32)


def test_backend_fp32_inside_autocast_region():
    backend = AASISTBackend(in_dim=32).eval()
    feats = torch.randn(2, 100, 32)
    with torch.inference_mode():
        ref = backend(feats)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with torch.autocast("cpu", enabled=False):
                inside = backend(feats.float())
    torch.testing.assert_close(inside, ref)


def test_backend_shapes_and_param_count():
    backend = AASISTBackend(in_dim=768)
    for t in (67, 199, 201):
        assert backend(torch.randn(4, t, 768)).shape == (4, 2)
    print(f"\nAASISTBackend(in_dim=768) parameters: {n_params(backend):,}")
    assert 400_000 < n_params(backend) < 600_000


def test_layer_weights():
    model = tiny_model()
    w = model.layer_weights
    assert w.shape == (model.ssl.config.num_hidden_layers + 1,)
    assert torch.isclose(w.sum(), torch.tensor(1.0))
    assert not w.requires_grad
    assert tiny_model(layer_weighting=False).layer_weights is None


def test_normalize_is_per_utterance():
    model = tiny_model(normalize=True).eval()
    wave = torch.randn(2, 16_000, generator=torch.Generator().manual_seed(3))
    scaled = torch.stack([wave[0] * 10 + 3, wave[1] * 0.01 - 1])
    with torch.inference_mode():
        torch.testing.assert_close(model(scaled), model(wave), rtol=1e-3, atol=1e-3)


def test_freeze_feature_encoder():
    model = tiny_model(freeze_feature_encoder=True).train()
    frozen = list(model.ssl.feature_extractor.parameters())
    assert frozen and all(not p.requires_grad for p in frozen)
    model(torch.randn(2, 16_000)).sum().backward()
    assert all(p.grad is None for p in frozen)
    assert all(p.grad is not None for p in model.ssl.encoder.parameters())

    unfrozen = tiny_model(freeze_feature_encoder=False)
    assert all(p.requires_grad for p in unfrozen.ssl.feature_extractor.parameters())


def test_param_groups_cover_every_trainable_parameter_once():
    model = tiny_model()
    groups = model.param_groups(lr_ssl=1e-5, lr_backend=1e-4)
    assert [g["lr"] for g in groups] == [1e-5, 1e-4]
    seen = [id(p) for g in groups for p in g["params"]]
    assert len(seen) == len(set(seen))
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(seen) == trainable
    backend_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.layer_logits) in backend_ids
    assert all(id(p) in backend_ids for p in model.backend.parameters())
    print(f"\ntiny SSLAASIST parameters: {n_params(model):,} (backend {n_params(model.backend):,})")


def test_gradient_checkpointing_backward():
    model = tiny_model(gradient_checkpointing=True).train()
    assert model.ssl.is_activation_checkpointing
    loss = model(torch.randn(2, 16_000)).sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert model.layer_logits.grad is not None


def test_overfit_one_batch():
    model = tiny_model().train()
    g = torch.Generator().manual_seed(4)
    wave = torch.randn(4, 16_000, generator=g)
    labels = torch.tensor([1, 0, 1, 0])
    opt = torch.optim.Adam(model.param_groups(lr_ssl=1e-3, lr_backend=1e-3))
    for _ in range(60):
        opt.zero_grad()
        loss = F.cross_entropy(model(wave), labels)
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        loss = F.cross_entropy(model(wave), labels)
    assert loss.item() < 0.1, loss.item()


def test_score_from_logits():
    from callerid.models import score_from_logits

    logits = torch.tensor([[0.0, 2.0], [1.5, -0.5]])
    torch.testing.assert_close(score_from_logits(logits), torch.tensor([2.0, -2.0]))


def test_aasist_original_defaults_match_released_conf():
    if not AASIST_CONF.exists():
        pytest.skip("reference AASIST.conf not found")
    with open(AASIST_CONF) as f:
        conf = json.load(f)["model_config"]
    conf.pop("architecture")
    assert conf == AASIST_DEFAULTS


def test_aasist_original_parity_with_reference():
    ref_file = AASIST_REF / "models" / "AASIST.py"
    if not (ref_file.exists() and AASIST_WEIGHTS.exists()):
        pytest.skip("reference clovaai/aasist checkout or weights not found")
    spec = importlib.util.spec_from_file_location("aasist_reference", ref_file)
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)

    ours = load_aasist_original(AASIST_WEIGHTS, AASIST_CONF)
    with open(AASIST_CONF) as f:
        d_args = json.load(f)["model_config"]
    ref = ref_mod.Model(d_args)
    ref.load_state_dict(torch.load(AASIST_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    ref.eval()

    wave = torch.randn(2, 64_600, generator=torch.Generator().manual_seed(5))
    with torch.inference_mode():
        out_ours = ours(wave)
        _, out_ref = ref(wave)
    diff = (out_ours - out_ref).abs().max().item()
    print(f"\nAASIST parity max |diff| = {diff:.3e}")
    assert diff < 1e-5
    assert out_ours.shape == (2, 2)
    assert isinstance(ours, AASISTOriginal)


@pytest.mark.slow
def test_real_wavlm_base():
    from transformers import AutoFeatureExtractor

    model = SSLAASIST("microsoft/wavlm-base").eval()
    assert model.ssl.config.hidden_size == 768
    assert model.layer_weights.shape == (13,)
    assert model.normalize is False
    for name in ("microsoft/wavlm-base", "facebook/wav2vec2-base"):
        assert AutoFeatureExtractor.from_pretrained(name).do_normalize is DO_NORMALIZE[name]
    with torch.inference_mode():
        out = model.ssl(torch.zeros(1, 16_000), output_hidden_states=True)
    assert len(out.hidden_states) == 13
    print(f"\nwavlm-base + backend parameters: {n_params(model):,} (ssl {n_params(model.ssl):,})")
