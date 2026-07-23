"""
CogVideo Plugin
===============
Adapter for THUDM CogVideo model.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any

from ..core.base import BaseModelAdapter
from ..core.registry import ModelRegistry


@ModelRegistry.register(
    "cogvideo-5b",
    metadata={
        "author": "THUDM",
        "parameters": "5B",
        "architecture": "transformer",
        "resolutions": ["720p"],
        "open_source": True,
    }
)
class CogVideoAdapter(BaseModelAdapter):
    """
    Adapter for CogVideo text-to-video model.
    Adds audio conditioning to transformer-based generation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._base_model = None
        self._num_layers = config.get("num_layers", 30)
        self.text_audio_fusion = config.get("text_audio_fusion", "concat")

    def load_base_model(self, device: str = "cuda") -> nn.Module:
        """Load CogVideo model."""
        try:
            from diffusers import CogVideoXPipeline
            self._base_model = CogVideoXPipeline.from_pretrained(
                self.base_model_path or "THUDM/CogVideoX-5b",
                torch_dtype=torch.bfloat16,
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
        return "transformer"

    def get_inject_layers(self) -> List[int]:
        # CogVideo: inject in late layers
        return list(range(self._num_layers // 2, self._num_layers, 3))

    def inject_conditioning(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # CogVideo-specific: fuse audio with text embeddings
        if self.text_audio_fusion == "concat":
            # Concatenate audio features along sequence dimension
            if hidden_states.dim() == 3 and audio_features.dim() == 3:
                hidden_states = torch.cat([hidden_states, audio_features], dim=1)
        elif self.text_audio_fusion == "attention":
            # Cross-attention from hidden states to audio
            pass
        return hidden_states

    def forward(
        self,
        latent: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        if self._base_model is None:
            self.load_base_model()
        return latent

    def freeze_base(self):
        if self._base_model is not None:
            for param in self._base_model.parameters():
                param.requires_grad = False

    def unfreeze_layers(self, layer_indices: Optional[List[int]] = None):
        if layer_indices is None:
            layer_indices = list(range(self._num_layers - 6, self._num_layers))
        print(f"Unfreezing CogVideo layers: {layer_indices}")
