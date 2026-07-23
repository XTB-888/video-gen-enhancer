"""
DiT Adapter Module
=================
Integrates audio conditioning into LTX 2.3's DiT architecture
via cross-attention and FiLM-based feature modulation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from .film_layer import FiLMLayer


class CrossAttentionAudio(nn.Module):
    """
    Cross-attention layer for audio-to-visual conditioning.
    Allows DiT blocks to attend over audio features.
    """
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        
        self.scale = self.head_dim ** -0.5
        
        # Q projection from visual, K/V from audio
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        visual_feat: torch.Tensor,
        audio_feat: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            visual_feat: [B, N, D] visual tokens
            audio_feat: [B, T, D] audio tokens
            audio_mask: [B, T] optional mask
            
        Returns:
            Conditioned visual features [B, N, D]
        """
        B, N, D = visual_feat.shape
        _, T, _ = audio_feat.shape
        
        # Projections
        Q = self.q_proj(visual_feat).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(audio_feat).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(audio_feat).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, H, N, T]
        
        # Apply mask if provided
        if audio_mask is not None:
            audio_mask = audio_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            attn = attn.masked_fill(~audio_mask.bool(), float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = torch.matmul(attn, V)  # [B, H, N, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        
        return self.out_proj(out)


class DiTBlockWithFiLM(nn.Module):
    """
    Enhanced DiT block with FiLM audio conditioning.
    Wraps around standard DiT block and injects audio-based scale/shift.
    """
    
    def __init__(
        self,
        original_block: nn.Module,
        audio_dim: int,
        use_film: bool = True,
        use_cross_attn: bool = True
    ):
        super().__init__()
        self.original_block = original_block
        self.use_film = use_film
        self.use_cross_attn = use_cross_attn
        
        # Get dimensions from original block
        # Assuming original_block has norm1, attn, norm2, mlp structure
        hidden_dim = self._get_hidden_dim()
        
        if use_film:
            self.film_scale = nn.Linear(audio_dim, hidden_dim)
            self.film_shift = nn.Linear(audio_dim, hidden_dim)
            
        if use_cross_attn:
            self.audio_cross_attn = CrossAttentionAudio(hidden_dim)
            self.cross_attn_norm = nn.LayerNorm(hidden_dim)
            
    def _get_hidden_dim(self) -> int:
        """Extract hidden dimension from original block."""
        # Try common attribute names
        for attr in ['dim', 'hidden_dim', 'embed_dim', 'n_embd']:
            if hasattr(self.original_block, attr):
                return getattr(self.original_block, attr)
        # Fallback: try to infer from norm layer
        if hasattr(self.original_block, 'norm1'):
            return self.original_block.norm1.normalized_shape[0]
        return 2048  # Default for LTX
        
    def forward(
        self,
        x: torch.Tensor,
        audio_feat: Optional[torch.Tensor] = None,
        timestep_emb: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward with audio conditioning.
        
        Args:
            x: Input visual tokens
            audio_feat: Audio features [B, T, D] or [B, D]
            timestep_emb: Timestep embeddings
            
        Returns:
            Processed visual tokens
        """
        # Apply original block
        if hasattr(self.original_block, 'forward'):
            # Try to pass audio through if original supports it
            try:
                x = self.original_block(x, timestep_emb, **kwargs)
            except TypeError:
                x = self.original_block(x, timestep_emb)
        
        # Apply FiLM conditioning
        if self.use_film and audio_feat is not None:
            # Use pooled audio if temporal
            if audio_feat.dim() == 3:
                audio_feat = audio_feat.mean(dim=1)  # [B, D]
            
            scale = self.film_scale(audio_feat)
            shift = self.film_shift(audio_feat)
            
            # Apply to x (assuming x is [B, N, D])
            x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        
        # Apply cross-attention to audio
        if self.use_cross_attn and audio_feat is not None:
            residual = x
            x = self.cross_attn_norm(x)
            x = self.audio_cross_attn(x, audio_feat)
            x = residual + x
            
        return x


class DiTAdapter(nn.Module):
    """
    Main adapter that wraps LTX 2.3 DiT and injects audio conditioning.
    """
    
    def __init__(
        self,
        dit_model: nn.Module,
        audio_dim: int = 1280,
        adapter_dim: int = 512,
        num_film_layers: int = 4,
        inject_layers: Optional[List[int]] = None
    ):
        super().__init__()
        self.dit = dit_model
        self.audio_dim = audio_dim
        self.adapter_dim = adapter_dim
        
        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, adapter_dim),
            nn.SiLU(),
            nn.Linear(adapter_dim, audio_dim)
        )
        
        # Identify layers to inject conditioning
        self.inject_layers = inject_layers or self._auto_detect_layers()
        
        # Create adapter layers
        self.film_layers = nn.ModuleDict()
        self.cross_attn_layers = nn.ModuleDict()
        
        for layer_idx in self.inject_layers:
            self.film_layers[str(layer_idx)] = FiLMLayer(audio_dim, self._get_dit_dim())
            self.cross_attn_layers[str(layer_idx)] = CrossAttentionAudio(self._get_dit_dim())
            
    def _auto_detect_layers(self) -> List[int]:
        """Auto-detect which DiT layers to inject into."""
        # Default: inject into every other layer in the second half
        num_layers = self._get_num_layers()
        return list(range(num_layers // 2, num_layers, 2))
        
    def _get_num_layers(self) -> int:
        """Get number of DiT layers."""
        if hasattr(self.dit, 'transformer_blocks'):
            return len(self.dit.transformer_blocks)
        elif hasattr(self.dit, 'blocks'):
            return len(self.dit.blocks)
        return 24  # Default
        
    def _get_dit_dim(self) -> int:
        """Get DiT hidden dimension."""
        if hasattr(self.dit, 'dim'):
            return self.dit.dim
        elif hasattr(self.dit, 'hidden_size'):
            return self.dit.hidden_size
        return 2048
        
    def forward(
        self,
        latent: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: torch.Tensor,
        text_embeds: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass with audio conditioning.
        
        Args:
            latent: Video latent [B, C, F, H, W]
            audio_features: Audio features from Whisper [B, T, D]
            timestep: Diffusion timestep [B]
            text_embeds: Text conditioning [B, L, D] (optional)
            
        Returns:
            Predicted noise [B, C, F, H, W]
        """
        # Project audio features
        audio_cond = self.audio_proj(audio_features)
        
        # Store for layer injection
        self._current_audio = audio_cond
        
        # Pass through DiT with hooks for audio injection
        # This is a simplified version - actual implementation depends on DiT structure
        output = self.dit(latent, timestep, text_embeds, **kwargs)
        
        return output
        
    def inject_audio_to_layer(
        self,
        layer_idx: int,
        visual_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Inject audio conditioning into a specific layer.
        Called via forward hooks during DiT forward pass.
        """
        if str(layer_idx) not in self.film_layers:
            return visual_tokens
            
        audio = self._current_audio
        
        # Apply FiLM
        visual_tokens = self.film_layers[str(layer_idx)](visual_tokens, audio)
        
        # Apply cross-attention
        visual_tokens = self.cross_attn_layers[str(layer_idx)](visual_tokens, audio)
        
        return visual_tokens
