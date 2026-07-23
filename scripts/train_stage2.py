#!/usr/bin/env python3
"""
Stage 2 Training Script
=======================
Fine-tune with GRPO for motion naturalness.

Usage:
    python scripts/train_stage2.py --config configs/stage2_grpo.yaml --stage1_checkpoint checkpoints/stage1/best_model.pt
"""

import argparse
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
import sys

sys.path.insert(0, 'src')

from audio_encoder.whisper_adapter import WhisperAdapter
from training.stage2_grpo_trainer import Stage2GRPOTrainer
from training.reward_model import RewardModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/stage2_grpo.yaml')
    parser.add_argument('--base_config', type=str, default='configs/base.yaml')
    parser.add_argument('--stage1_checkpoint', type=str, required=True)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    
    # Load configs
    base_config = OmegaConf.load(args.base_config)
    stage_config = OmegaConf.load(args.config)
    config = OmegaConf.merge(base_config, stage_config)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load adapter from stage 1
    adapter = WhisperAdapter(
        audio_dim=1280,
        dit_dim=2048,
        adapter_dim=config.model.get('adapter_dim', 512),
        num_layers=config.model.get('num_adapter_layers', 4),
        use_film=True
    )
    
    checkpoint = torch.load(args.stage1_checkpoint, map_location=device)
    adapter.load_state_dict(checkpoint['adapter_state_dict'])
    
    # Create reward model
    reward_model = RewardModel()
    
    # Load reward model if exists
    if hasattr(config.model, 'reward_model_path') and config.model.reward_model_path:
        reward_ckpt = torch.load(config.model.reward_model_path, map_location=device)
        reward_model.load_state_dict(reward_ckpt)
    
    # Placeholder for LTX
    ltx_model = torch.nn.Linear(10, 10).to(device)
    
    # Dummy data loader
    from train_stage1 import DummyDataset
    train_dataset = DummyDataset(num_samples=500)
    val_dataset = DummyDataset(num_samples=50)
    
    train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False)
    
    # Create trainer
    trainer = Stage2GRPOTrainer(
        config=OmegaConf.to_container(config),
        ltx_model=ltx_model,
        adapter=adapter,
        reward_model=reward_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()
    
    print("Stage 2 training complete!")


if __name__ == '__main__':
    main()
