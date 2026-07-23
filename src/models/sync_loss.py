"""
Synchronization Loss Functions
==============================
Losses for training audio-visual synchronization
in digital human generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LipSyncLoss(nn.Module):
    """
    Lip synchronization loss based on contrastive learning.
    Ensures lip movements align with audio phonemes.
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        temperature: float = 0.07,
        margin: float = 0.5
    ):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        
        # Project audio and visual features to common space
        self.audio_proj = nn.Sequential(
            nn.Linear(1280, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # Visual projector for lip region
        self.visual_proj = nn.Sequential(
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
    def forward(
        self,
        audio_features: torch.Tensor,
        visual_features: torch.Tensor,
        sync_targets: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute lip sync loss.
        
        Args:
            audio_features: [B, T, D_audio] from Whisper
            visual_features: [B, T, D_visual] lip region features
            sync_targets: [B, T] binary sync targets (optional)
            
        Returns:
            Sync loss value
        """
        B, T = audio_features.shape[:2]
        
        # Project to common embedding space
        audio_embed = self.audio_proj(audio_features)  # [B, T, embed_dim]
        visual_embed = self.visual_proj(visual_features)  # [B, T, embed_dim]
        
        # L2 normalize
        audio_embed = F.normalize(audio_embed, dim=-1)
        visual_embed = F.normalize(visual_embed, dim=-1)
        
        # Compute similarity matrix
        sim_matrix = torch.bmm(audio_embed, visual_embed.transpose(1, 2))
        sim_matrix = sim_matrix / self.temperature  # [B, T, T]
        
        if sync_targets is not None:
            # Supervised contrastive loss
            pos_mask = sync_targets.unsqueeze(1) * sync_targets.unsqueeze(2)
            neg_mask = ~pos_mask.bool()
            
            pos_sim = (sim_matrix * pos_mask).sum() / pos_mask.sum().clamp(min=1)
            neg_sim = (sim_matrix * neg_mask).sum() / neg_mask.sum().clamp(min=1)
            
            loss = F.relu(self.margin + neg_sim - pos_sim)
        else:
            # Self-supervised: diagonal elements should be most similar
            labels = torch.arange(T, device=audio_features.device)
            labels = labels.unsqueeze(0).expand(B, -1)
            
            loss = F.cross_entropy(
                sim_matrix.view(-1, T),
                labels.view(-1)
            )
        
        return loss


class TemporalConsistencyLoss(nn.Module):
    """
    Enforces temporal consistency across generated frames.
    Reduces ID drift and frame jumping.
    """
    
    def __init__(
        self,
        temporal_window: int = 3,
        feature_dim: int = 512,
        use_perceptual: bool = True
    ):
        super().__init__()
        self.temporal_window = temporal_window
        self.use_perceptual = use_perceptual
        
        if use_perceptual:
            # Simple perceptual feature extractor
            self.perceptual_net = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(128, feature_dim, 3, padding=1),
                nn.AdaptiveAvgPool2d(1)
            )
            
    def extract_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Extract perceptual features from frames."""
        B, T, C, H, W = frames.shape
        frames_flat = frames.view(B * T, C, H, W)
        feats = self.perceptual_net(frames_flat)
        return feats.view(B, T, -1)
        
    def forward(
        self,
        generated_frames: torch.Tensor,
        reference_frames: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute temporal consistency loss.
        
        Args:
            generated_frames: [B, T, C, H, W] generated video
            reference_frames: [B, T, C, H, W] ground truth (optional)
            
        Returns:
            Consistency loss
        """
        B, T = generated_frames.shape[:2]
        
        if self.use_perceptual:
            gen_feats = self.extract_features(generated_frames)
            
            # Compute temporal differences
            temporal_diff = gen_feats[:, 1:] - gen_feats[:, :-1]
            temporal_smoothness = temporal_diff.pow(2).mean()
            
            if reference_frames is not None:
                ref_feats = self.extract_features(reference_frames)
                feat_alignment = F.mse_loss(gen_feats, ref_feats)
                return temporal_smoothness + feat_alignment
            
            return temporal_smoothness
        else:
            # Pixel-level temporal smoothness
            pixel_diff = generated_frames[:, 1:] - generated_frames[:, :-1]
            return pixel_diff.pow(2).mean()


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using pretrained feature extractor.
    Ensures generated frames maintain visual quality.
    """
    
    def __init__(self, layers: list = [3, 8, 15, 22]):
        super().__init__()
        self.layers = layers
        
        # Simple VGG-like feature extractor
        self.features = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ),
            nn.Sequential(
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ),
            nn.Sequential(
                nn.Conv2d(128, 256, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(256, 256, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ),
            nn.Sequential(
                nn.Conv2d(256, 512, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(512, 512, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )
        ])
        
        # Freeze
        for param in self.parameters():
            param.requires_grad = False
            
    def forward(
        self,
        generated: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute perceptual loss.
        
        Args:
            generated: Generated frames [B, T, C, H, W]
            target: Target frames [B, T, C, H, W]
            
        Returns:
            Perceptual loss
        """
        B, T, C, H, W = generated.shape
        
        # Process all frames
        gen_flat = generated.view(B * T, C, H, W)
        tgt_flat = target.view(B * T, C, H, W)
        
        loss = 0
        gen_x = gen_flat
        tgt_x = tgt_flat
        
        for i, layer in enumerate(self.features):
            gen_x = layer(gen_x)
            tgt_x = layer(tgt_x)
            
            if i in self.layers:
                loss += F.mse_loss(gen_x, tgt_x)
                
        return loss


class TotalLoss(nn.Module):
    """
    Combined loss for stage 1 training.
    """
    
    def __init__(
        self,
        sync_weight: float = 1.0,
        recon_weight: float = 0.5,
        perceptual_weight: float = 0.3,
        temporal_weight: float = 0.2
    ):
        super().__init__()
        self.sync_weight = sync_weight
        self.recon_weight = recon_weight
        self.perceptual_weight = perceptual_weight
        self.temporal_weight = temporal_weight
        
        self.sync_loss = LipSyncLoss()
        self.temporal_loss = TemporalConsistencyLoss()
        self.perceptual_loss = PerceptualLoss()
        
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        audio_features: torch.Tensor,
        lip_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total training loss.
        
        Returns:
            Dictionary of loss components
        """
        losses = {}
        
        # Reconstruction loss
        losses['recon'] = F.mse_loss(predictions, targets)
        
        # Lip sync loss
        if lip_features is not None:
            losses['sync'] = self.sync_loss(audio_features, lip_features)
        else:
            losses['sync'] = torch.tensor(0.0, device=predictions.device)
        
        # Perceptual loss
        losses['perceptual'] = self.perceptual_loss(predictions, targets)
        
        # Temporal consistency
        losses['temporal'] = self.temporal_loss(predictions, targets)
        
        # Total
        total = (
            self.recon_weight * losses['recon'] +
            self.sync_weight * losses['sync'] +
            self.perceptual_weight * losses['perceptual'] +
            self.temporal_weight * losses['temporal']
        )
        losses['total'] = total
        
        return losses
