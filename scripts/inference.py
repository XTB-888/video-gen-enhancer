#!/usr/bin/env python3
"""
Inference Script
================
Generate avatar videos from audio input.

Usage:
    python scripts/inference.py --config configs/inference.yaml --audio input.wav --output output.mp4
"""

import argparse
import torch
import numpy as np
from omegaconf import OmegaConf
import sys

sys.path.insert(0, 'src')

from inference.pipeline import AvatarGenerationPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/inference.yaml')
    parser.add_argument('--audio', type=str, required=True, help='Input audio file')
    parser.add_argument('--output', type=str, default='output.mp4', help='Output video path')
    parser.add_argument('--reference', type=str, default=None, help='Reference image')
    parser.add_argument('--prompt', type=str, default='', help='Text prompt')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--frames', type=int, default=121)
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create pipeline
    pipeline = AvatarGenerationPipeline(
        config_path=args.config,
        device=device
    )
    
    # Load reference image if provided
    reference_image = None
    if args.reference:
        import cv2
        reference_image = cv2.imread(args.reference)
        reference_image = cv2.cvtColor(reference_image, cv2.COLOR_BGR2RGB)
    
    # Generate
    print(f"Generating video from {args.audio}...")
    video = pipeline.generate(
        audio_input=args.audio,
        reference_image=reference_image,
        text_prompt=args.prompt,
        num_frames=args.frames,
        fps=args.fps,
        seed=args.seed
    )
    
    # Save
    pipeline.save_video(video, args.output, fps=args.fps)
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
