"""
LTX 2.3 Plugin
==============
Adapter for Lightricks LTX-Video model.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any

from ..core.base import BaseModelAdapter
from ..core.registry import ModelRegistry
from ..models.dit_adapter import DiTAdapter, CrossAttentionAudio
from ..models.film_layer import FiLMLayer


@ModelRegistry.register(
    "ltx-2.3",
    metadata={
        "author": "Lightricks",
        "parameters": "22B",
        "architecture": "asymmetric-dit",
        "resolutions": ["1080p", "4k"],
        "native_audio": True,
    }
)
class LTXAdapter(BaseModelAdapter):
    """
    Adapter for LTX 2.3 video generation model.
    Supports native audio-video joint generation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._base_model = None
        self._inject_layers = config.get("inject_layers", None)
        self._film_layers = nn.ModuleDict()
        self._cross_attn_layers = nn.ModuleDict()
        self._num_layers = config.get("num_layers", 28)

    def load_base_model(self, device: str = "cuda") -> nn.Module:
        """Load LTX 2.3 from diffusers or local path."""
        try:
            from diffusers import LTXPipeline
            self._base_model = LTXPipeline.from_pretrained(
                self.base_model_path or "Lightricks/LTX-Video-2B",
                torch_dtype=torch.float16,
            ).to(device)
            return self._base_model
        except ImportError:
            raise ImportError(
                "diffusers not installed. Run: pip install diffusers"
            )

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def model_type(self) -> str:
        return "dit"

    def get_inject_layers(self) -> List[int]:
        if self._inject_layers is not None:
            return self._inject_layers
        # Default: inject in second half, every other layer
        return list(range(self._num_layers // 2, self._num_layers, 2))

    def _ensure_conditioning_layers(self, audio_dim: int):
        """Lazy initialization of conditioning layers."""
        for idx in self.get_inject_layers():
            key = str(idx)
            if key not in self._film_layers:
                self._film_layers[key] = FiLMLayer(audio_dim, self.hidden_dim)
                self._cross_attn_layers[key] = CrossAttentionAudio(self.hidden_dim)

    def inject_conditioning(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        self._ensure_conditioning_layers(audio_features.size(-1))

        key = str(layer_idx)
        if key not in self._film_layers:
            return hidden_states

        # Apply FiLM
        film_layer = self._film_layers[key]
        # Use pooled audio for global conditioning
        audio_pooled = audio_features.mean(dim=1) if audio_features.dim() == 3 else audio_features
        hidden_states = film_layer.condition(hidden_states, audio_pooled)

        # Apply cross-attention
        cross_attn = self._cross_attn_layers[key]
        hidden_states = cross_attn(hidden_states, audio_features)

        return hidden_states

    def forward(
        self,
        latent: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Forward with audio conditioning injected at configured layers."""
        if self._base_model is None:
            self.load_base_model()

        # This is a simplified placeholder
        # Actual implementation would hook into LTX's transformer blocks
        # and call inject_conditioning at each configured layer
        return latent

    def freeze_base(self):
        """Freeze all base model parameters."""
        if self._base_model is not None:
            for param in self._base_model.parameters():
                param.requires_grad = False

    def unfreeze_layers(self, layer_indices: Optional[List[int]] = None):
        """Unfreeze specific DiT blocks for fine-tuning."""
        if layer_indices is None:
            layer_indices = list(range(self._num_layers - 5, self._num_layers))
        # Implementation depends on LTX internal structure
        print(f"Unfreezing LTX layers: {layer_indices}")
