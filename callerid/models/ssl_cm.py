"""SSL front end (WavLM / wav2vec 2.0 via transformers) + AASIST back end."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoModel, PreTrainedConfig

from callerid.models.aasist_backend import AASISTBackend

log = logging.getLogger(__name__)

# ``do_normalize`` from each checkpoint's preprocessor_config.json. The model config does not carry it,
# so known front ends are tabulated and anything else is read from the hub feature extractor.
DO_NORMALIZE: dict[str, bool] = {
    "microsoft/wavlm-base": False,
    "microsoft/wavlm-base-plus": False,
    "microsoft/wavlm-base-sv": False,
    "microsoft/wavlm-large": True,
    "facebook/wav2vec2-base": True,
    "facebook/wav2vec2-base-960h": True,
    "facebook/wav2vec2-large": True,
    "facebook/wav2vec2-xls-r-300m": True,
    "facebook/hubert-base-ls960": False,
}


def resolve_do_normalize(ssl_name: str) -> bool:
    if ssl_name in DO_NORMALIZE:
        return DO_NORMALIZE[ssl_name]
    try:
        from transformers import AutoFeatureExtractor

        return bool(AutoFeatureExtractor.from_pretrained(ssl_name).do_normalize)
    except Exception as exc:  # no preprocessor config or no network
        log.warning("could not read do_normalize for %s (%s); assuming False", ssl_name, exc)
        return False


def score_from_logits(logits: Tensor) -> Tensor:
    return logits[:, 1] - logits[:, 0]


class SSLAASIST(nn.Module):
    """``wave (B, T) -> logits (B, 2)``, index 1 = bonafide.

    ``autocast_backend=False`` runs the layer pooling and the AASIST back end in fp32
    even inside an autocast region: the back end is <0.5 M parameters, so this costs
    nothing, and its tanh/softmax attention with temperature 100 and its SELU chains
    are the parts most likely to lose precision or overflow in bf16.
    """

    def __init__(
        self,
        ssl_name: str = "microsoft/wavlm-base",
        layer_weighting: bool = True,
        freeze_feature_encoder: bool = True,
        backend_cfg: dict | None = None,
        *,
        normalize: bool | None = None,
        autocast_backend: bool = False,
        gradient_checkpointing: bool = False,
        ssl_model: nn.Module | None = None,
    ):
        super().__init__()
        self.ssl_name = ssl_name
        if ssl_model is None:
            # SpecAugment-style time masking is the SSL model's pre-training regulariser; the reference
            # recipe (fairseq, mask=False) does not use it for fine-tuning.
            ssl_model = AutoModel.from_pretrained(
                ssl_name, dtype=torch.float32, apply_spec_augment=False, use_kernels=False, layerdrop=0.0
            )
            if normalize is None:
                normalize = resolve_do_normalize(ssl_name)
        self.ssl = ssl_model
        self.normalize = bool(normalize)
        self.autocast_backend = autocast_backend

        n_states = self.ssl.config.num_hidden_layers + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_states)) if layer_weighting else None
        self.backend = AASISTBackend(self.ssl.config.hidden_size, backend_cfg)

        if freeze_feature_encoder:
            self.ssl.freeze_feature_encoder()
        if gradient_checkpointing:
            self.ssl.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})

    @classmethod
    def from_ssl_config(cls, config: PreTrainedConfig, **kwargs) -> SSLAASIST:
        """Randomly initialised front end from a transformers config; no download."""
        config.apply_spec_augment = False
        kwargs.setdefault("normalize", False)
        return cls(ssl_name=config.model_type, ssl_model=AutoModel.from_config(config), **kwargs)

    @property
    def layer_weights(self) -> Tensor | None:
        if self.layer_logits is None:
            return None
        return torch.softmax(self.layer_logits.detach(), dim=0)

    def forward(self, wave: Tensor) -> Tensor:
        if self.normalize:
            mean = wave.mean(dim=1, keepdim=True)
            var = wave.var(dim=1, keepdim=True, unbiased=False)
            wave = (wave - mean) / torch.sqrt(var + 1e-7)
        out = self.ssl(wave, output_hidden_states=self.layer_logits is not None)
        if self.autocast_backend:
            return self.backend(self._pool_layers(out))
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.backend(self._pool_layers(out, dtype=torch.float32))

    def _pool_layers(self, out, dtype: torch.dtype | None = None) -> Tensor:
        if self.layer_logits is None:
            feats = out.last_hidden_state
            return feats if dtype is None else feats.to(dtype)
        states = torch.stack(out.hidden_states)  # (L + 1, B, T, H)
        if dtype is not None:
            states = states.to(dtype)
        weights = torch.softmax(self.layer_logits, dim=0).to(states.dtype)
        return torch.einsum("l,lbth->bth", weights, states)

    def param_groups(self, lr_ssl: float, lr_backend: float) -> list[dict]:
        ssl = [p for p in self.ssl.parameters() if p.requires_grad]
        rest = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("ssl.")]
        return [
            {"params": ssl, "lr": lr_ssl, "name": "ssl"},
            {"params": rest, "lr": lr_backend, "name": "backend"},
        ]
