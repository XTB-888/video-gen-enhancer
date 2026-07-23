"""
Abstract Base Classes for Video Avatar Enhancer Framework
==========================================================
Defines the contract that all plugins must implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn as nn
from pathlib import Path


class BaseAudioEncoder(ABC, nn.Module):
    """
    Abstract base for audio feature extractors.
    Implementations: Whisper, Wav2Vec2, HuBERT, Data2Vec, etc.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.freeze = config.get("freeze", True)
        self.output_dim = config.get("output_dim", 1280)

    @abstractmethod
    def preprocess(
        self,
        audio_input: Union[str, torch.Tensor, Any],
        sample_rate: int = 16000
    ) -> torch.Tensor:
        """
        Preprocess raw audio into model-ready features.

        Args:
            audio_input: Path, numpy array, or raw tensor
            sample_rate: Audio sampling rate

        Returns:
            Processed features [B, C, T] or [B, T, C]
        """
        pass

    @abstractmethod
    def extract_features(
        self,
        processed_audio: torch.Tensor,
        return_all_layers: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Extract hierarchical audio features.

        Args:
            processed_audio: Preprocessed audio
            return_all_layers: Whether to return intermediate layers

        Returns:
            Dictionary with at least 'last_hidden_state' key
        """
        pass

    @abstractmethod
    def align_to_frames(
        self,
        audio_features: torch.Tensor,
        num_frames: int,
        fps: float = 24.0
    ) -> torch.Tensor:
        """
        Temporal interpolation to align audio with video frames.

        Args:
            audio_features: [B, T_audio, D]
            num_frames: Target number of video frames
            fps: Video frame rate

        Returns:
            Frame-aligned features [B, num_frames, D]
        """
        pass

    def forward(
        self,
        audio_input: Union[str, torch.Tensor],
        num_frames: Optional[int] = None,
        fps: float = 24.0
    ) -> Dict[str, torch.Tensor]:
        """End-to-end audio feature extraction with frame alignment."""
        processed = self.preprocess(audio_input)
        features = self.extract_features(processed)
        if num_frames is not None:
            features["frame_aligned"] = self.align_to_frames(
                features["last_hidden_state"], num_frames, fps
            )
        return features


class BaseConditioningModule(ABC, nn.Module):
    """
    Abstract base for conditioning injection mechanisms.
    Implementations: FiLM, Cross-Attention, AdaIN, Prompt Tuning, etc.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.condition_dim = config.get("condition_dim", 1280)
        self.target_dim = config.get("target_dim", 2048)

    @abstractmethod
    def condition(
        self,
        target_features: torch.Tensor,
        condition_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply conditioning to target features.

        Args:
            target_features: Features to condition [B, ..., D]
            condition_features: Conditioning signal [B, ..., D_cond]

        Returns:
            Conditioned features with same shape as target
        """
        pass


class BaseModelAdapter(ABC, nn.Module):
    """
    Abstract base for video generation model adapters.
    Wraps any DiT/UNet/Transformer-based video model.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.model_name = config.get("model_name", "unknown")
        self.base_model_path = config.get("base_model_path")
        self.hidden_dim = config.get("hidden_dim", 2048)

    @abstractmethod
    def load_base_model(self, device: str = "cuda") -> nn.Module:
        """Load the underlying video generation model."""
        pass

    @abstractmethod
    def get_inject_layers(self) -> List[int]:
        """
        Return layer indices where audio conditioning should be injected.
        """
        pass

    @abstractmethod
    def inject_conditioning(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Inject audio conditioning into a specific layer.

        Args:
            layer_idx: Layer index
            hidden_states: Current hidden states
            audio_features: Audio conditioning features
            timestep: Diffusion timestep (optional)

        Returns:
            Modified hidden states
        """
        pass

    @abstractmethod
    def forward(
        self,
        latent: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Forward pass with audio conditioning."""
        pass

    @abstractmethod
    def freeze_base(self):
        """Freeze base model weights."""
        pass

    @abstractmethod
    def unfreeze_layers(self, layer_indices: Optional[List[int]] = None):
        """Selectively unfreeze layers for fine-tuning."""
        pass

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Total number of transformer/dit layers."""
        pass

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Model architecture type: 'dit', 'unet', 'transformer', etc."""
        pass


class BaseRewardModel(ABC, nn.Module):
    """
    Abstract base for multi-dimensional reward models.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.dimensions = config.get("dimensions", ["overall"])
        self.dimension_weights = config.get("dimension_weights", {})

    @abstractmethod
    def forward(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Evaluate video and return per-dimension rewards.

        Args:
            video: [B, T, C, H, W]

        Returns:
            Dictionary mapping dimension name to reward tensor [B, 1]
        """
        pass

    @abstractmethod
    def compute_preference_loss(
        self,
        video_a: torch.Tensor,
        video_b: torch.Tensor,
        preference: torch.Tensor
    ) -> torch.Tensor:
        """Compute pairwise ranking loss."""
        pass

    def compute_weighted_reward(
        self,
        video: torch.Tensor,
        custom_weights: Optional[Dict[str, float]] = None
    ) -> torch.Tensor:
        """Compute weighted combination of all dimension rewards."""
        rewards = self.forward(video)
        weights = custom_weights or self.dimension_weights
        total = sum(
            weights.get(name, 1.0) * rewards[name].squeeze(-1)
            for name in rewards if name in weights
        )
        return total


class BaseTrainer(ABC):
    """
    Abstract base for all training stages.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        model_adapter: BaseModelAdapter,
        audio_encoder: BaseAudioEncoder,
        device: str = "cuda"
    ):
        self.config = config
        self.model_adapter = model_adapter
        self.audio_encoder = audio_encoder
        self.device = device
        self.current_epoch = 0
        self.global_step = 0

    @abstractmethod
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Execute one training step."""
        pass

    @abstractmethod
    def validate(self, dataloader: Any) -> Dict[str, float]:
        """Run validation."""
        pass

    @abstractmethod
    def save_checkpoint(self, path: Union[str, Path], is_best: bool = False):
        """Save training checkpoint."""
        pass

    @abstractmethod
    def load_checkpoint(self, path: Union[str, Path]):
        """Load training checkpoint."""
        pass

    @abstractmethod
    def train(self, train_dataloader: Any, val_dataloader: Optional[Any] = None):
        """Main training loop."""
        pass


class BaseInferencePipeline(ABC):
    """
    Abstract base for inference pipelines.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        model_adapter: BaseModelAdapter,
        audio_encoder: BaseAudioEncoder,
        device: str = "cuda"
    ):
        self.config = config
        self.model_adapter = model_adapter
        self.audio_encoder = audio_encoder
        self.device = device

    @abstractmethod
    def generate(
        self,
        audio_input: Union[str, torch.Tensor],
        num_frames: int = 121,
        height: int = 1080,
        width: int = 1920,
        fps: int = 24,
        num_steps: int = 8,
        guidance_scale: float = 2.5,
        **kwargs
    ) -> Any:
        """Generate video from audio."""
        pass

    @abstractmethod
    def save_output(self, output: Any, path: Union[str, Path], **kwargs):
        """Save generated output."""
        pass

    @abstractmethod
    def apply_optimizations(self, optimizations: Dict[str, Any]):
        """Apply runtime optimizations (quantization, tiling, etc.)."""
        pass
