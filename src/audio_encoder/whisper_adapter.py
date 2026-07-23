"""
Whisper Audio Encoder & Adapter Module
=====================================
Integrates Whisper-Large-v3 for high-fidelity audio feature extraction
and adapts features for DiT conditioning via FiLM-like mechanisms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperModel, WhisperProcessor
from typing import Dict, List, Optional, Tuple
import numpy as np
import librosa


class WhisperAudioEncoder(nn.Module):
    """
    Frozen Whisper-Large-v3 encoder for audio feature extraction.
    Extracts rich phonetic and semantic features from audio waveforms.
    """
    
    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        freeze: bool = True,
        device: str = "cuda"
    ):
        super().__init__()
        self.device = device
        self.model_name = model_name
        
        # Load Whisper encoder
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.whisper = WhisperModel.from_pretrained(model_name)
        
        if freeze:
            for param in self.whisper.parameters():
                param.requires_grad = False
            self.whisper.eval()
        
        # Whisper-large-v3 encoder dimension
        self.hidden_dim = self.whisper.config.d_model
        
    def preprocess_audio(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        target_sr: int = 16000
    ) -> torch.Tensor:
        """
        Preprocess audio for Whisper input.
        
        Args:
            audio_path: Path to audio file
            audio_array: Raw audio array
            sample_rate: Original sample rate
            target_sr: Target sample rate (Whisper expects 16kHz)
            
        Returns:
            Processed input features
        """
        if audio_path is not None:
            audio_array, sr = librosa.load(audio_path, sr=target_sr)
        elif audio_array is not None:
            if sample_rate != target_sr:
                audio_array = librosa.resample(
                    audio_array, 
                    orig_sr=sample_rate, 
                    target_sr=target_sr
                )
        else:
            raise ValueError("Either audio_path or audio_array must be provided")
        
        # Process through Whisper processor
        inputs = self.processor(
            audio_array,
            sampling_rate=target_sr,
            return_tensors="pt"
        )
        
        return inputs.input_features.to(self.device)
    
    def forward(
        self,
        input_features: torch.Tensor,
        return_all_layers: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Extract audio features using Whisper encoder.
        
        Args:
            input_features: Preprocessed audio features [B, 80, T]
            return_all_layers: Whether to return all encoder layer outputs
            
        Returns:
            Dictionary containing:
                - last_hidden_state: [B, T, D] final encoder output
                - hidden_states: List of all layer outputs (if requested)
                - attentions: Attention weights (if requested)
        """
        with torch.no_grad() if not self.whisper.training else torch.enable_grad():
            outputs = self.whisper.encoder(
                input_features,
                output_hidden_states=return_all_layers,
                return_dict=True
            )
        
        result = {
            "last_hidden_state": outputs.last_hidden_state,
            "hidden_states": outputs.hidden_states if return_all_layers else None
        }
        
        return result
    
    def extract_temporal_features(
        self,
        input_features: torch.Tensor,
        num_frames: int,
        fps: int = 24
    ) -> torch.Tensor:
        """
        Extract frame-aligned audio features.
        Maps audio features to video frames for synchronization.
        
        Args:
            input_features: Audio features [B, 80, T]
            num_frames: Target number of video frames
            fps: Video frame rate
            
        Returns:
            Frame-aligned audio features [B, num_frames, D]
        """
        # Get encoder output
        enc_out = self.forward(input_features)
        audio_feats = enc_out["last_hidden_state"]  # [B, T_audio, D]
        
        # Temporal interpolation to match video frames
        B, T_audio, D = audio_feats.shape
        
        # Calculate expected audio length in seconds
        audio_duration = T_audio * 0.02  # Whisper uses 20ms per token approximately
        video_duration = num_frames / fps
        
        # Linear interpolation to align with frames
        audio_feats = audio_feats.transpose(1, 2)  # [B, D, T_audio]
        frame_feats = F.interpolate(
            audio_feats,
            size=num_frames,
            mode="linear",
            align_corners=False
        )
        frame_feats = frame_feats.transpose(1, 2)  # [B, num_frames, D]
        
        return frame_feats


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) layer.
    Generates scale and shift parameters from audio features to condition DiT blocks.
    """
    
    def __init__(self, audio_dim: int, target_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.audio_dim = audio_dim
        self.target_dim = target_dim
        
        # MLP to generate scale and shift
        self.film_net = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, target_dim * 2)  # *2 for scale and shift
        )
        
    def forward(self, x: torch.Tensor, audio_feat: torch.Tensor) -> torch.Tensor:
        """
        Apply FiLM conditioning.
        
        Args:
            x: Input feature tensor [B, C, H, W] or [B, T, C]
            audio_feat: Audio feature [B, D] or [B, T, D]
            
        Returns:
            Conditioned features with same shape as x
        """
        # Generate scale and shift
        film_params = self.film_net(audio_feat)  # [B, ..., target_dim * 2]
        
        # Split into scale and shift
        if film_params.dim() == 2:
            scale, shift = film_params.chunk(2, dim=-1)
        else:
            scale, shift = film_params.chunk(2, dim=-1)
        
        # Apply FiLM: x = x * (1 + scale) + shift
        # Handle different input dimensions
        if x.dim() == 4:  # [B, C, H, W]
            scale = scale.unsqueeze(-1).unsqueeze(-1)
            shift = shift.unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 3:  # [B, T, C]
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        
        return x * (1 + scale) + shift


class WhisperAdapter(nn.Module):
    """
    Lightweight adapter network that maps Whisper audio features
    to DiT-compatible conditioning signals.
    """
    
    def __init__(
        self,
        audio_dim: int = 1280,  # Whisper-large-v3 dimension
        dit_dim: int = 2048,    # LTX DiT hidden dimension
        adapter_dim: int = 512,
        num_layers: int = 4,
        use_film: bool = True
    ):
        super().__init__()
        
        self.audio_dim = audio_dim
        self.dit_dim = dit_dim
        self.use_film = use_film
        
        # Projection from Whisper to adapter dimension
        self.input_proj = nn.Linear(audio_dim, adapter_dim)
        
        # Adapter layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=adapter_dim,
                nhead=8,
                dim_feedforward=adapter_dim * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True
            )
            for _ in range(num_layers)
        ])
        
        # Output projections
        self.output_proj = nn.Linear(adapter_dim, dit_dim)
        
        # FiLM layers for DiT block conditioning
        if use_film:
            self.film_layers = nn.ModuleList([
                FiLMLayer(dit_dim, dit_dim, adapter_dim)
                for _ in range(num_layers)
            ])
        
        # Time embedding projection
        self.time_proj = nn.Sequential(
            nn.Linear(dit_dim, adapter_dim),
            nn.SiLU(),
            nn.Linear(adapter_dim, dit_dim)
        )
        
    def forward(
        self,
        audio_features: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Adapt Whisper features for DiT conditioning.
        
        Args:
            audio_features: Whisper encoder output [B, T, audio_dim]
            timesteps: Diffusion timesteps [B] (optional)
            
        Returns:
            Dictionary containing:
                - audio_embed: Adapted audio embeddings [B, T, dit_dim]
                - film_params: FiLM parameters per layer (if enabled)
                - pooled_audio: Global audio representation [B, dit_dim]
        """
        # Project to adapter dimension
        x = self.input_proj(audio_features)  # [B, T, adapter_dim]
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Output projection to DiT dimension
        audio_embed = self.output_proj(x)  # [B, T, dit_dim]
        
        # Global pooling
        pooled_audio = audio_embed.mean(dim=1)  # [B, dit_dim]
        
        # Add timestep conditioning if provided
        if timesteps is not None:
            time_embed = self.time_proj(timesteps.unsqueeze(-1))
            pooled_audio = pooled_audio + time_embed
        
        result = {
            "audio_embed": audio_embed,
            "pooled_audio": pooled_audio,
            "film_params": None
        }
        
        # Generate FiLM parameters if enabled
        if self.use_film:
            film_params = []
            for film_layer in self.film_layers:
                # Use pooled audio for global FiLM
                params = film_layer.film_net(pooled_audio)
                film_params.append(params)
            result["film_params"] = film_params
        
        return result


class AudioVisualSyncLoss(nn.Module):
    """
    Synchronization loss for lip-audio alignment.
    Uses contrastive learning to align audio and visual features.
    """
    
    def __init__(self, embed_dim: int = 512, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        
        # Projectors for audio and visual features
        self.audio_proj = nn.Linear(1280, embed_dim)  # Whisper dim -> embed_dim
        self.visual_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, embed_dim)  # Assuming visual feature dim
        )
        
    def forward(
        self,
        audio_features: torch.Tensor,
        visual_features: torch.Tensor,
        margin: float = 0.2
    ) -> torch.Tensor:
        """
        Compute audio-visual sync loss.
        
        Args:
            audio_features: [B, T, D_audio]
            visual_features: [B, T, C, H, W] or [B, T, D_visual]
            
        Returns:
            Contrastive loss value
        """
        B, T = audio_features.shape[:2]
        
        # Project features
        audio_embed = self.audio_proj(audio_features)  # [B, T, embed_dim]
        
        if visual_features.dim() == 5:
            # Pool spatial dimensions
            B, T, C, H, W = visual_features.shape
            visual_features = visual_features.view(B * T, C, H, W)
            visual_embed = self.visual_proj(visual_features)
            visual_embed = visual_embed.view(B, T, -1)
        else:
            visual_embed = self.visual_proj(visual_features)
        
        # Normalize
        audio_embed = F.normalize(audio_embed, dim=-1)
        visual_embed = F.normalize(visual_embed, dim=-1)
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(audio_embed, visual_embed.transpose(-2, -1))
        sim_matrix = sim_matrix / self.temperature
        
        # Positive pairs are diagonal elements (aligned frames)
        labels = torch.arange(T, device=audio_features.device).unsqueeze(0).expand(B, -1)
        
        # Cross-entropy loss for alignment
        loss = F.cross_entropy(sim_matrix.view(-1, T), labels.view(-1))
        
        return loss
