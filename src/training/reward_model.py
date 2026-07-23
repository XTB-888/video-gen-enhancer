"""
Reward Model for GRPO Training
==============================
Evaluates generated videos on multiple dimensions:
- Motion smoothness
- Physical plausibility  
- Hand quality
- Gaze consistency
- Temporal consistency
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


class SpatialTemporalEncoder(nn.Module):
    """
    Encodes video clips into spatiotemporal feature representations.
    """
    
    def __init__(self, input_channels: int = 3, feature_dim: int = 512):
        super().__init__()
        
        # Spatial encoder (2D CNN)
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(256, feature_dim, 3, padding=1),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Temporal encoder (1D CNN over time)
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(feature_dim, feature_dim, 3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.Conv1d(feature_dim, feature_dim, 3, padding=1),
            nn.AdaptiveAvgPool1d(1)
        )
        
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video: [B, T, C, H, W]
        Returns:
            features: [B, feature_dim]
        """
        B, T, C, H, W = video.shape
        
        # Encode each frame
        frames = video.view(B * T, C, H, W)
        spatial_feats = self.spatial_encoder(frames)  # [B*T, D, 1, 1]
        spatial_feats = spatial_feats.view(B, T, -1)  # [B, T, D]
        
        # Encode temporally
        temporal_feats = spatial_feats.transpose(1, 2)  # [B, D, T]
        temporal_feats = self.temporal_encoder(temporal_feats)  # [B, D, 1]
        
        return temporal_feats.squeeze(-1)  # [B, D]


class RewardModel(nn.Module):
    """
    Multi-dimensional reward model for evaluating generated videos.
    Trained on human preference data using pairwise ranking.
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        num_dimensions: int = 5,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.encoder = SpatialTemporalEncoder(feature_dim=feature_dim)
        
        # Dimension-specific heads
        self.dimension_names = [
            'motion_smoothness',
            'physical_plausibility',
            'hand_quality',
            'gaze_consistency',
            'temporal_consistency'
        ]
        
        self.heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(feature_dim // 2, 1)
            )
            for name in self.dimension_names
        })
        
        # Overall quality head
        self.overall_head = nn.Sequential(
            nn.Linear(feature_dim * num_dimensions, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 1)
        )
        
    def forward(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Evaluate video and return rewards for each dimension.
        
        Args:
            video: [B, T, C, H, W] generated video
            
        Returns:
            Dictionary of reward scores
        """
        # Encode video
        features = self.encoder(video)  # [B, D]
        
        # Compute per-dimension rewards
        rewards = {}
        dim_features = []
        
        for name, head in self.heads.items():
            reward = head(features)  # [B, 1]
            rewards[name] = torch.sigmoid(reward)
            dim_features.append(reward)
        
        # Overall quality
        combined = torch.cat(dim_features, dim=-1)  # [B, num_dims]
        overall = self.overall_head(combined)
        rewards['overall'] = torch.sigmoid(overall)
        
        return rewards
    
    def compute_preference_loss(
        self,
        video_a: torch.Tensor,
        video_b: torch.Tensor,
        preference: torch.Tensor  # 1 if a preferred, 0 if b preferred
    ) -> torch.Tensor:
        """
        Bradley-Terry pairwise ranking loss.
        
        Args:
            video_a: First video [B, T, C, H, W]
            video_b: Second video [B, T, C, H, W]
            preference: [B] binary preferences
            
        Returns:
            Preference loss
        """
        rewards_a = self.forward(video_a)
        rewards_b = self.forward(video_b)
        
        # Use overall score for preference
        score_a = rewards_a['overall'].squeeze(-1)
        score_b = rewards_b['overall'].squeeze(-1)
        
        # Bradley-Terry model: P(a > b) = sigmoid(score_a - score_b)
        logits = score_a - score_b
        loss = F.binary_cross_entropy_with_logits(logits, preference.float())
        
        return loss
    
    def get_reward_weights(self, config: Dict) -> Dict[str, float]:
        """Get reward dimension weights from config."""
        default_weights = {
            'motion_smoothness': 0.3,
            'physical_plausibility': 0.25,
            'hand_quality': 0.2,
            'gaze_consistency': 0.15,
            'temporal_consistency': 0.1
        }
        return config.get('reward_weights', default_weights)
    
    def compute_weighted_reward(
        self,
        video: torch.Tensor,
        weights: Dict[str, float]
    ) -> torch.Tensor:
        """
        Compute weighted combination of rewards.
        
        Args:
            video: Input video
            weights: Dimension weights
            
        Returns:
            Weighted reward score [B]
        """
        rewards = self.forward(video)
        
        total_reward = 0
        for name, weight in weights.items():
            if name in rewards:
                total_reward += weight * rewards[name].squeeze(-1)
        
        return total_reward
