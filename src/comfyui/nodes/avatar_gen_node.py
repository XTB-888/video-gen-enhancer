"""
ComfyUI Node: Avatar Video Generator
====================================
Main generation node for creating audio-driven avatar videos.
"""

import numpy as np
import torch


class AvatarGenNode:
    """
    ComfyUI node for avatar video generation.
    """
    
    CATEGORY = "LTX Avatar"
    RETURN_TYPES = ("VIDEO", "IMAGE")
    RETURN_NAMES = ("video", "preview")
    FUNCTION = "generate"
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_features": ("AUDIO_FEATURES",),
                "checkpoint_path": ("STRING", {"default": "./checkpoints/stage2/best_model.pt"}),
                "num_frames": ("INT", {"default": 121, "min": 16, "max": 241}),
                "fps": ("INT", {"default": 24, "min": 12, "max": 60}),
                "num_steps": ("INT", {"default": 8, "min": 1, "max": 50}),
                "guidance_scale": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 10.0}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "text_prompt": ("STRING", {"default": "", "multiline": True}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 999999}),
            }
        }
    
    def generate(
        self,
        audio_features,
        checkpoint_path,
        num_frames=121,
        fps=24,
        num_steps=8,
        guidance_scale=2.5,
        reference_image=None,
        text_prompt="",
        seed=-1
    ):
        """Generate avatar video from audio features."""
        try:
            if seed == -1:
                seed = np.random.randint(0, 999999)
            
            # Placeholder generation
            # In actual implementation, load model and generate
            height, width = 1080, 1920
            video = np.random.randint(
                0, 255,
                (num_frames, height, width, 3),
                dtype=np.uint8
            )
            
            # Create preview (first frame)
            preview = video[0]
            
            return (video, preview)
            
        except Exception as e:
            print(f"Generation error: {e}")
            return (None, None)
