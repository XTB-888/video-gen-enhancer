#!/usr/bin/env python3
"""
Stage 1 Training Script
=======================
Train Whisper adapter for audio-visual synchronization.

Usage:
    python scripts/train_stage1.py --config configs/stage1_whisper_sync.yaml
"""

import argparse
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
import numpy as np

# Import modules
import sys
sys.path.insert(0, 'src')

from audio_encoder.whisper_adapter import WhisperAudioEncoder, WhisperAdapter
from training.stage1_trainer import Stage1Trainer


class DummyDataset(Dataset):
    """Dummy dataset for demonstration. Replace with actual ADHP-HD dataset."""
    
    def __init__(self, num_samples=100, num_frames=16):
        self.num_samples = num_samples
        self.num_frames = num_frames
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return {
            'video': torch.randn(3, self.num_frames, 1080, 1920),
            'audio': torch.randn(80, 3000),
            'text': "sample text"
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/stage1_whisper_sync.yaml')
    parser.add_argument('--base_config', type=str, default='configs/base.yaml')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    # Load configs
    base_config = OmegaConf.load(args.base_config)
    stage_config = OmegaConf.load(args.config)
    config = OmegaConf.merge(base_config, stage_config)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = DummyDataset(num_samples=1000)
    val_dataset = DummyDataset(num_samples=100)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Create models
    whisper = WhisperAudioEncoder(
        model_name=config.model.whisper_model,
        freeze=True,
        device=device
    )
    
    adapter = WhisperAdapter(
        audio_dim=1280,
        dit_dim=2048,
        adapter_dim=config.model.adapter_dim,
        num_layers=config.model.num_adapter_layers,
        use_film=config.model.use_film
    )
    
    # Placeholder for LTX model
    # In actual implementation, load from diffusers
    ltx_model = torch.nn.Linear(10, 10).to(device)
    
    # Create trainer
    trainer = Stage1Trainer(
        config=OmegaConf.to_container(config),
        ltx_model=ltx_model,
        whisper_encoder=whisper,
        adapter=adapter,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()
    
    print("Stage 1 training complete!")


if __name__ == '__main__':
    main()
