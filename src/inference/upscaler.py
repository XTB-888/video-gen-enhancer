"""
Video Upscaling Module
======================
Spatial and temporal upscaling for enhancing generated videos.
Supports 1080p -> 4K spatial upscaling and 24fps -> 48fps temporal upscaling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class SpatialUpscaler(nn.Module):
    """
    Spatial upscaler for increasing video resolution.
    Uses lightweight SR network for 2x upscaling.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        scale_factor: int = 2,
        num_blocks: int = 8
    ):
        super().__init__()
        self.scale_factor = scale_factor
        
        # Feature extraction
        self.conv_first = nn.Conv2d(in_channels, 64, 3, padding=1)
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(64) for _ in range(num_blocks)
        ])
        
        # Upsampling
        self.upsample = nn.Sequential(
            nn.Conv2d(64, 64 * (scale_factor ** 2), 3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.ReLU()
        )
        
        # Output
        self.conv_last = nn.Conv2d(64, out_channels, 3, padding=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Upscale spatial resolution.
        
        Args:
            x: Input video [B, C, H, W] or [B, T, C, H, W]
        
        Returns:
            Upscaled video
        """
        if x.dim() == 5:
            # Video input [B, T, C, H, W]
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
            
            feat = self.conv_first(x)
            for block in self.residual_blocks:
                feat = block(feat)
            
            upscaled = self.upsample(feat)
            output = self.conv_last(upscaled)
            
            # Residual connection
            output = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear') + output
            
            _, _, new_H, new_W = output.shape
            return output.view(B, T, -1, new_H, new_W)
        else:
            # Image input
            feat = self.conv_first(x)
            for block in self.residual_blocks:
                feat = block(feat)
            
            upscaled = self.upsample(feat)
            output = self.conv_last(upscaled)
            
            return F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear') + output


class TemporalUpscaler(nn.Module):
    """
    Temporal upscaler for increasing frame rate.
    Uses optical flow-based frame interpolation.
    """
    
    def __init__(self, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor
        
        # Flow estimation network
        self.flow_net = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 2, 3, padding=1)
        )
        
        # Frame synthesis network
        self.synthesis_net = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1),  # 2 frames + flow
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1)
        )
        
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """
        Upsample temporal dimension.
        
        Args:
            video: Input video [B, T, C, H, W]
            
        Returns:
            Temporally upsampled video [B, T*scale, C, H, W]
        """
        B, T, C, H, W = video.shape
        
        if T < 2:
            return video.repeat(1, self.scale_factor, 1, 1, 1)
        
        frames = []
        for i in range(T - 1):
            frame1 = video[:, i]
            frame2 = video[:, i + 1]
            
            frames.append(frame1)
            
            # Generate intermediate frames
            for j in range(1, self.scale_factor):
                alpha = j / self.scale_factor
                
                # Estimate flow
                flow_input = torch.cat([frame1, frame2], dim=1)
                flow = self.flow_net(flow_input) * alpha
                
                # Warp frame1
                grid = self._create_flow_grid(flow, H, W)
                warped = F.grid_sample(frame1, grid, align_corners=False)
                
                # Synthesize intermediate frame
                synth_input = torch.cat([frame1, frame2, warped, flow], dim=1)
                interpolated = self.synthesis_net(synth_input)
                
                frames.append(interpolated)
        
        frames.append(video[:, -1])
        
        return torch.stack(frames, dim=1)
    
    def _create_flow_grid(
        self,
        flow: torch.Tensor,
        H: int,
        W: int
    ) -> torch.Tensor:
        """Create sampling grid from flow field."""
        # Create base grid
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=flow.device),
            torch.linspace(-1, 1, W, device=flow.device),
            indexing='ij'
        )
        grid = torch.stack([x, y], dim=-1).unsqueeze(0).expand(flow.size(0), -1, -1, -1)
        
        # Normalize flow to [-1, 1]
        flow_norm = flow.clone()
        flow_norm[:, 0] = flow_norm[:, 0] / (W / 2)
        flow_norm[:, 1] = flow_norm[:, 1] / (H / 2)
        
        # Add flow to grid
        grid = grid + flow_norm.permute(0, 2, 3, 1)
        
        return grid


class ResidualBlock(nn.Module):
    """Residual block for upscaler."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + residual)
