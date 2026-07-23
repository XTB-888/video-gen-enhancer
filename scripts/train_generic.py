#!/usr/bin/env python3
"""
Generic Training Script
=======================
Works with ANY registered model adapter, audio encoder, and conditioning.

Usage:
    python scripts/train_generic.py --config configs/generic_template.yaml
"""

import argparse
import torch
from pathlib import Path
import sys

sys.path.insert(0, 'src')

from core.config import FrameworkConfig, StageConfig
from core.registry import PluginRegistry
from core.trainer_base import GenericTrainer


def main():
    parser = argparse.ArgumentParser(description="Generic Avatar Trainer")
    parser.add_argument("--config", type=str, required=True, help="Framework config YAML")
    parser.add_argument("--stage", type=str, default=None, help="Specific stage to run")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Load framework configuration
    config = FrameworkConfig.from_yaml(args.config)
    print(f"Loaded config: {config.project_name}")
    print(f"Model: {config.model_name}")
    print(f"Audio Encoder: {config.audio_encoder_name}")

    # Discover and load plugins
    PluginRegistry.discover_plugins("src.plugins")
    print(f"\nAvailable models: {list(PluginRegistry.list_all()['model'].keys())}")

    # Create components from registry
    device = args.device if torch.cuda.is_available() else "cpu"

    # Audio encoder
    audio_encoder = PluginRegistry.create_component(
        "audio_encoder",
        config.audio_encoder_name,
        config.model_card.to_dict() if config.model_card else {}
    )
    print(f"Created audio encoder: {type(audio_encoder).__name__}")

    # Model adapter
    model_adapter = PluginRegistry.create_component(
        "model",
        config.model_name,
        config.model_card.to_dict() if config.model_card else {}
    )
    print(f"Created model adapter: {type(model_adapter).__name__}")

    # Run stages
    stages = config.stages
    if args.stage:
        stages = [s for s in stages if s.stage_name == args.stage]

    for stage_config in stages:
        print(f"\n{'='*60}")
        print(f"Stage: {stage_config.stage_name} ({stage_config.stage_type})")
        print(f"{'='*60}")

        # Create trainer
        trainer = GenericTrainer(
            stage_config=stage_config,
            model_adapter=model_adapter,
            audio_encoder=audio_encoder,
            device=device,
        )

        # Resume if specified
        if args.resume:
            trainer.load_checkpoint(Path(args.resume))

        # Dummy data loaders (replace with actual dataset)
        from torch.utils.data import DataLoader, TensorDataset
        dummy_dataset = TensorDataset(
            torch.randn(100, 3, 16, 1080, 1920),  # video
            torch.randn(100, 80, 3000),            # audio
        )
        train_loader = DataLoader(dummy_dataset, batch_size=stage_config.batch_size, shuffle=True)
        val_loader = DataLoader(dummy_dataset, batch_size=stage_config.batch_size)

        # Train
        save_dir = Path(config.checkpoint_dir) / stage_config.stage_name
        trainer.train(train_loader, val_loader, save_dir=str(save_dir))

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
