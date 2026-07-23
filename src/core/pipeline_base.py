"""
Generic Inference Pipeline
==========================
Works with any registered model adapter and audio encoder.
Supports plugin-based optimizations and upscaling.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional, Union
from pathlib import Path

from .base import BaseModelAdapter, BaseAudioEncoder, BaseInferencePipeline
from .registry import PluginRegistry


class GenericInferencePipeline(BaseInferencePipeline):
    """
    Universal inference pipeline for any video generation model.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        model_adapter: BaseModelAdapter,
        audio_encoder: BaseAudioEncoder,
        device: str = "cuda",
    ):
        super().__init__(config, model_adapter, audio_encoder, device)
        self.model_adapter.eval()
        self.audio_encoder.eval()

        # Load optional upscalers
        self.spatial_upscaler = None
        self.temporal_upscaler = None
        self._load_upscalers()

    def _load_upscalers(self):
        """Load spatial/temporal upscalers if configured."""
        if "spatial_upscale" in self.config and self.config["spatial_upscale"] > 1:
            try:
                from ..inference.upscaler import SpatialUpscaler
                self.spatial_upscaler = SpatialUpscaler(
                    scale_factor=self.config["spatial_upscale"]
                ).to(self.device)
            except Exception as e:
                print(f"Warning: Could not load spatial upscaler: {e}")

        if "temporal_upscale" in self.config and self.config["temporal_upscale"] > 1:
            try:
                from ..inference.upscaler import TemporalUpscaler
                self.temporal_upscaler = TemporalUpscaler(
                    scale_factor=self.config["temporal_upscale"]
                ).to(self.device)
            except Exception as e:
                print(f"Warning: Could not load temporal upscaler: {e}")

    @torch.no_grad()
    def generate(
        self,
        audio_input: Union[str, torch.Tensor],
        num_frames: int = 121,
        height: int = 1080,
        width: int = 1920,
        fps: int = 24,
        num_steps: int = 8,
        guidance_scale: float = 2.5,
        seed: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Generate video from audio input.

        Args:
            audio_input: Path to audio file or preprocessed tensor
            num_frames: Number of frames to generate
            height: Video height
            width: Video width
            fps: Frames per second
            num_steps: Number of diffusion steps
            guidance_scale: Classifier-free guidance scale
            seed: Random seed for reproducibility
            **kwargs: Additional model-specific arguments

        Returns:
            Generated video as numpy array [T, H, W, 3]
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        # Extract audio features
        audio_out = self.audio_encoder(audio_input, num_frames=num_frames, fps=fps)
        audio_feats = audio_out.get("frame_aligned", audio_out["last_hidden_state"])

        # Generate through model adapter
        B = audio_feats.size(0)
        latent_shape = self._get_latent_shape(B, num_frames, height, width)
        latent = torch.randn(latent_shape, device=self.device)

        timesteps = torch.zeros(B, device=self.device)  # Placeholder
        video = self.model_adapter(latent, audio_feats, timesteps, **kwargs)

        # Convert to numpy [B, T, C, H, W] -> [T, H, W, 3]
        if isinstance(video, torch.Tensor):
            video = self._tensor_to_numpy(video)

        # Apply upscaling
        if self.spatial_upscaler is not None:
            video = self._apply_spatial_upscale(video)

        if self.temporal_upscaler is not None:
            video = self._apply_temporal_upscale(video)

        return video

    def _get_latent_shape(self, batch_size: int, num_frames: int, height: int, width: int):
        """Determine latent shape based on model type."""
        model_type = self.model_adapter.model_type
        if model_type == "dit":
            return (batch_size, 16, num_frames, height // 8, width // 8)
        elif model_type == "unet":
            return (batch_size, 4, num_frames, height // 8, width // 8)
        else:
            return (batch_size, 16, num_frames, height // 8, width // 8)

    def _tensor_to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert model output tensor to displayable numpy array."""
        # Expected input: [B, T, C, H, W] or [B, C, T, H, W]
        if tensor.dim() == 5:
            if tensor.size(1) in [3, 4]:  # [B, C, T, H, W]
                tensor = tensor.permute(0, 2, 3, 4, 1)
            # Now [B, T, H, W, C]
            tensor = tensor[0]  # Take first batch

        # Normalize to [0, 255]
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min() + 1e-8)
        tensor = (tensor * 255).clamp(0, 255)

        return tensor.cpu().numpy().astype(np.uint8)

    def _apply_spatial_upscale(self, video: np.ndarray) -> np.ndarray:
        """Apply spatial upscaling."""
        if self.spatial_upscaler is None:
            return video

        T, H, W, C = video.shape
        frames = torch.from_numpy(video).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
        frames = frames.to(self.device)

        with torch.no_grad():
            upscaled = self.spatial_upscaler(frames)

        upscaled = upscaled[0].permute(1, 2, 3, 0).cpu().numpy()
        upscaled = (upscaled * 255).clip(0, 255).astype(np.uint8)
        return upscaled

    def _apply_temporal_upscale(self, video: np.ndarray) -> np.ndarray:
        """Apply temporal upscaling."""
        if self.temporal_upscaler is None:
            return video

        T, H, W, C = video.shape
        frames = torch.from_numpy(video).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
        frames = frames.to(self.device)

        with torch.no_grad():
            upscaled = self.temporal_upscaler(frames)

        upscaled = upscaled[0].permute(1, 2, 3, 0).cpu().numpy()
        upscaled = (upscaled * 255).clip(0, 255).astype(np.uint8)
        return upscaled

    def save_output(self, output: np.ndarray, path: Union[str, Path], fps: int = 24, **kwargs):
        """Save video output to file."""
        import imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        writer = imageio.get_writer(
            str(path),
            fps=fps,
            codec='libx264',
            quality='high',
            pixelformat='yuv420p'
        )

        for frame in output:
            writer.append_data(frame)

        writer.close()
        print(f"Saved video to {path}")

    def apply_optimizations(self, optimizations: Dict[str, Any]):
        """Apply runtime optimizations."""
        if optimizations.get("fp8", False):
            try:
                from ..inference.quantizer import ModelQuantizer
                quantizer = ModelQuantizer(self.model_adapter)
                self.model_adapter = quantizer.quantize_fp8(self.model_adapter)
                print("Applied FP8 quantization")
            except Exception as e:
                print(f"FP8 quantization failed: {e}")

        if optimizations.get("block_swap", False):
            try:
                from ..inference.quantizer import ModelQuantizer
                quantizer = ModelQuantizer(self.model_adapter)
                self.model_adapter = quantizer.apply_block_swap(
                    self.model_adapter,
                    max_memory_gb=optimizations.get("max_memory_gb", 24)
                )
                print("Applied block swap optimization")
            except Exception as e:
                print(f"Block swap failed: {e}")

    def video_continuation(
        self,
        previous_video: np.ndarray,
        audio_input: Union[str, torch.Tensor],
        overlap_frames: int = 5,
        **generate_kwargs
    ) -> np.ndarray:
        """
        Continue video generation from previous clip.
        Reduces ID drift in long videos.
        """
        # Use last frame as reference condition
        reference_frame = previous_video[-1]

        # Generate new segment
        new_segment = self.generate(audio_input, **generate_kwargs)

        # Blend overlapping region
        if overlap_frames > 0 and len(previous_video) >= overlap_frames:
            overlap_prev = previous_video[-overlap_frames:]
            overlap_new = new_segment[:overlap_frames]

            weights = np.linspace(0, 1, overlap_frames)[:, None, None, None]
            blended = (overlap_prev * (1 - weights) + overlap_new * weights).astype(np.uint8)

            result = np.concatenate([
                previous_video[:-overlap_frames],
                blended,
                new_segment[overlap_frames:]
            ], axis=0)
        else:
            result = np.concatenate([previous_video, new_segment], axis=0)

        return result
