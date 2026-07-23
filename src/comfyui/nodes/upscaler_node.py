"""
ComfyUI Node: Video Upscaler
============================
Upscales video spatially and temporally.
"""

import numpy as np
import torch
import torch.nn.functional as F


class UpscalerNode:
    """
    ComfyUI node for video upscaling.
    """
    
    CATEGORY = "LTX Avatar"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("upscaled_video",)
    FUNCTION = "upscale"
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "spatial_scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0}),
                "temporal_scale": ("INT", {"default": 2, "min": 1, "max": 4}),
                "mode": (["spatial", "temporal", "both"], {"default": "both"}),
            }
        }
    
    def upscale(self, video, spatial_scale=2.0, temporal_scale=2, mode="both"):
        """Upscale video resolution and/or frame rate."""
        try:
            result = video.copy()
            
            if mode in ["spatial", "both"] and spatial_scale > 1:
                # Spatial upscaling using interpolation
                T, H, W, C = result.shape
                new_H, new_W = int(H * spatial_scale), int(W * spatial_scale)
                
                # Convert to tensor and upscale
                frames = torch.from_numpy(result).permute(0, 3, 1, 2).float()
                upscaled = F.interpolate(
                    frames,
                    size=(new_H, new_W),
                    mode='bilinear',
                    align_corners=False
                )
                result = upscaled.permute(0, 2, 3, 1).numpy().astype(np.uint8)
            
            if mode in ["temporal", "both"] and temporal_scale > 1:
                # Temporal upscaling (frame duplication for now)
                T = result.shape[0]
                new_frames = []
                for i in range(T - 1):
                    new_frames.append(result[i])
                    # Interpolate frames
                    for j in range(1, temporal_scale):
                        alpha = j / temporal_scale
                        interp = (result[i] * (1 - alpha) + result[i + 1] * alpha).astype(np.uint8)
                        new_frames.append(interp)
                new_frames.append(result[-1])
                result = np.stack(new_frames, axis=0)
            
            return (result,)
            
        except Exception as e:
            print(f"Upscaling error: {e}")
            return (video,)
