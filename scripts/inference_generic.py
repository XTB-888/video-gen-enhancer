#!/usr/bin/env python3
"""
Generic Inference Script
========================
Generate videos using any registered model.

Usage:
    python scripts/inference_generic.py --config configs/generic_template.yaml --audio input.wav
"""

import argparse
import torch
from pathlib import Path
import sys

sys.path.insert(0, 'src')

from core.config import FrameworkConfig
from core.registry import PluginRegistry
from core.pipeline_base import GenericInferencePipeline


def main():
    parser = argparse.ArgumentParser(description="Generic Avatar Inference")
    parser.add_argument("--config", type=str, required=True, help="Framework config YAML")
    parser.add_argument("--audio", type=str, required=True, help="Input audio file")
    parser.add_argument("--output", type=str, default="output.mp4", help="Output video path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fp8", action="store_true", help="Enable FP8 quantization")
    parser.add_argument("--upscale", action="store_true", help="Enable upscaling")
    args = parser.parse_args()

    # Load config
    config = FrameworkConfig.from_yaml(args.config)
    print(f"Using model: {config.model_name}")

    # Discover plugins
    PluginRegistry.discover_plugins("src.plugins")

    # Create components
    device = args.device if torch.cuda.is_available() else "cpu"

    audio_encoder = PluginRegistry.create_component(
        "audio_encoder",
        config.audio_encoder_name,
        {}
    )

    model_adapter = PluginRegistry.create_component(
        "model",
        config.model_name,
        {}
    )

    # Load checkpoint if provided
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model_adapter.load_state_dict(ckpt.get("model_adapter", ckpt), strict=False)
        print(f"Loaded checkpoint from {args.checkpoint}")

    # Create pipeline
    pipeline = GenericInferencePipeline(
        config=config.inference_config,
        model_adapter=model_adapter,
        audio_encoder=audio_encoder,
        device=device,
    )

    # Apply optimizations
    if args.fp8:
        pipeline.apply_optimizations({"fp8": True})

    if args.upscale:
        pipeline.config["spatial_upscale"] = 2
        pipeline.config["temporal_upscale"] = 2
        pipeline._load_upscalers()

    # Generate
    print(f"Generating video from {args.audio}...")
    video = pipeline.generate(
        audio_input=args.audio,
        num_frames=config.inference_config.get("num_frames", 121),
        height=config.inference_config.get("height", 1080),
        width=config.inference_config.get("width", 1920),
        fps=config.fps,
    )

    # Save
    pipeline.save_output(video, args.output, fps=config.fps)
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
