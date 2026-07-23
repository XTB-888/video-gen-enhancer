"""
Feature-wise Linear Modulation (FiLM) Implementation
====================================================
FiLM allows conditioning neural networks via feature-wise
affine transformations learned from conditioning inputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation layer.
    
    Generates scale (gamma) and shift (beta) parameters from
    conditioning features to modulate target features.
    """
    
    def __init__(
        self,
        condition_dim: int,
        feature_dim: int,
        hidden_dim: Optional[int] = None,
        activation: str = "swish"
    ):
        super().__init__()
        self.condition_dim = condition_dim
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim or feature_dim
        
        # MLP to generate FiLM parameters
        layers = [
            nn.Linear(condition_dim, self.hidden_dim),
            self._get_activation(activation),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            self._get_activation(activation),
        ]
        
        self.film_net = nn.Sequential(*layers)
        self.scale_proj = nn.Linear(self.hidden_dim, feature_dim)
        self.shift_proj = nn.Linear(self.hidden_dim, feature_dim)
        
        # Initialize to identity (scale=1, shift=0)
        nn.init.zeros_(self.scale_proj.weight)
        nn.init.ones_(self.scale_proj.bias)
        nn.init.zeros_(self.shift_proj.weight)
        nn.init.zeros_(self.shift_proj.bias)
        
    def _get_activation(self, name: str):
        """Get activation function by name."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "swish": nn.SiLU(),
            "silu": nn.SiLU(),
        }
        return activations.get(name.lower(), nn.SiLU())
        
    def forward(
        self,
        features: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply FiLM conditioning.
        
        Args:
            features: Features to condition [B, ..., feature_dim]
            condition: Conditioning signal [B, condition_dim]
            
        Returns:
            Conditioned features with same shape as input
        """
        # Generate FiLM parameters
        film_params = self.film_net(condition)
        scale = self.scale_proj(film_params)
        shift = self.shift_proj(film_params)
        
        # Broadcast to match feature dimensions
        while scale.dim() < features.dim():
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
            
        # Apply: feature = feature * (1 + scale) + shift
        return features * (1 + scale) + shift


class AdaptiveFiLMLayer(nn.Module):
    """
    Adaptive FiLM with learned gating.
    Allows the model to dynamically control conditioning strength.
    """
    
    def __init__(
        self,
        condition_dim: int,
        feature_dim: int,
        num_scales: int = 4
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_scales = num_scales
        
        # Multi-scale FiLM
        self.film_layers = nn.ModuleList([
            FiLMLayer(condition_dim, feature_dim)
            for _ in range(num_scales)
        ])
        
        # Gating network to combine scales
        self.gate_net = nn.Sequential(
            nn.Linear(condition_dim, num_scales),
            nn.Softmax(dim=-1)
        )
        
    def forward(
        self,
        features: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply adaptive multi-scale FiLM.
        
        Args:
            features: Features to condition
            condition: Conditioning signal
            
        Returns:
            Adaptively conditioned features
        """
        # Get gating weights
        gates = self.gate_net(condition)  # [B, num_scales]
        
        # Apply each FiLM layer
        conditioned = []
        for film_layer in self.film_layers:
            conditioned.append(film_layer(features, condition))
            
        # Stack and weight by gates
        conditioned = torch.stack(conditioned, dim=-1)  # [B, ..., num_scales]
        
        # Apply gating
        while gates.dim() < conditioned.dim():
            gates = gates.unsqueeze(1)
            
        output = (conditioned * gates).sum(dim=-1)
        return output


class SpatialFiLMLayer(nn.Module):
    """
    FiLM layer for spatial features (images/videos).
    Handles 4D/5D tensors with spatial dimensions.
    """
    
    def __init__(
        self,
        condition_dim: int,
        num_channels: int,
        hidden_dim: Optional[int] = None
    ):
        super().__init__()
        self.num_channels = num_channels
        
        hidden_dim = hidden_dim or num_channels
        
        self.film_net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_channels * 2)
        )
        
        # Initialize
        nn.init.zeros_(self.film_net[-1].weight)
        with torch.no_grad():
            self.film_net[-1].bias[:num_channels].fill_(1.0)  # scale = 1
            self.film_net[-1].bias[num_channels:].fill_(0.0)  # shift = 0
            
    def forward(
        self,
        spatial_features: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply spatial FiLM.
        
        Args:
            spatial_features: [B, C, H, W] or [B, C, T, H, W]
            condition: [B, condition_dim]
            
        Returns:
            Conditioned spatial features
        """
        # Generate FiLM params
        params = self.film_net(condition)
        
        # Split scale and shift
        if params.dim() == 2:
            scale, shift = params.chunk(2, dim=1)
        else:
            scale, shift = params.chunk(2, dim=-1)
        
        # Reshape for broadcasting
        # For 4D: [B, C] -> [B, C, 1, 1]
        # For 5D: [B, C] -> [B, C, 1, 1, 1]
        while scale.dim() < spatial_features.dim():
            scale = scale.unsqueeze(-1)
            shift = shift.unsqueeze(-1)
            
        return spatial_features * (1 + scale) + shift
