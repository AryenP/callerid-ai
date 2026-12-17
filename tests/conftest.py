import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from transformers import Wav2Vec2Config, WavLMConfig  # noqa: E402

from callerid.models import SSLAASIST  # noqa: E402


def tiny_config(kind: str = "wavlm"):
    """Two-layer, 32-wide SSL config: the CPU stand-in for WavLM / wav2vec 2.0 across the test suite."""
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
