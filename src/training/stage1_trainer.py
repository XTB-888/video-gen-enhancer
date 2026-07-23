"""
Stage 1 Trainer: Whisper Audio Sync Calibration
===============================================
Trains the lightweight adapter network to align Whisper audio features
with LTX 2.3 DiT for precise lip synchronization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from transformers import get_cosine_schedule_with_warmup
import os
from typing import Dict, Optional
from tqdm import tqdm
import json
from omegaconf import OmegaConf

from ..audio_encoder.whisper_adapter import WhisperAudioEncoder, WhisperAdapter
from ..models.sync_loss import TotalLoss


class Stage1Trainer:
    """
    Trainer for Stage 1: Audio-Visual Synchronization.
    Frozen LTX + Frozen Whisper + Trainable Adapter.
    """
    
    def __init__(
        self,
        config: Dict,
        ltx_model: nn.Module,
        whisper_encoder: WhisperAudioEncoder,
        adapter: WhisperAdapter,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str = "cuda"
    ):
        self.config = config
        self.device = device
        
        # Models
        self.ltx = ltx_model.to(device)
        self.whisper = whisper_encoder.to(device)
        self.adapter = adapter.to(device)
        
        # Freeze base models
        if config['model'].get('freeze_ltx', True):
            for param in self.ltx.parameters():
                param.requires_grad = False
            self.ltx.eval()
            
        if config['model'].get('freeze_whisper', True):
            for param in self.whisper.parameters():
                param.requires_grad = False
            self.whisper.eval()
        
        # Only adapter is trainable
        self.model = self.adapter
        
        # Loss
        self.criterion = TotalLoss(
            sync_weight=config['training'].get('sync_loss_weight', 1.0),
            recon_weight=config['training'].get('recon_loss_weight', 0.5),
            perceptual_weight=config['training'].get('perceptual_loss_weight', 0.3),
            temporal_weight=config['training'].get('temporal_loss_weight', 0.2)
        ).to(device)
        
        # Optimizer
        self.optimizer = AdamW(
            self.adapter.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Scheduler
        num_training_steps = len(train_loader) * config['training']['num_epochs']
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config['training']['warmup_steps'],
            num_training_steps=num_training_steps
        )
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Checkpoint directory
        self.save_dir = config['checkpoint']['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.adapter.train()
        epoch_losses = {
            'total': 0.0,
            'recon': 0.0,
            'sync': 0.0,
            'perceptual': 0.0,
            'temporal': 0.0
        }
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            video = batch['video'].to(self.device)
            audio = batch['audio'].to(self.device)
            
            # Extract audio features with Whisper
            with torch.no_grad():
                audio_features = self.whisper(audio)
                audio_embed = audio_features['last_hidden_state']
                
            # Forward through adapter
            timesteps = torch.randint(
                0, 1000, (video.size(0),), device=self.device
            )
            adapter_out = self.adapter(audio_embed, timesteps)
            
            # Generate video with LTX (frozen)
            with torch.no_grad():
                # This is simplified - actual implementation depends on LTX API
                noise = torch.randn_like(video)
                noisy_video = video + noise * 0.1
                pred = self.ltx(noisy_video, timesteps, adapter_out['audio_embed'])
            
            # Compute loss
            losses = self.criterion(pred, noise, audio_embed)
            loss = losses['total']
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.adapter.parameters(),
                self.config['training']['max_grad_norm']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Accumulate losses
            for key in epoch_losses:
                if key in losses:
                    epoch_losses[key] += losses[key].item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.scheduler.get_last_lr()[0]
            })
            
            self.global_step += 1
            
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= len(self.train_loader)
            
        return epoch_losses
    
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        if self.val_loader is None:
            return {}
            
        self.adapter.eval()
        val_losses = {
            'total': 0.0,
            'recon': 0.0,
            'sync': 0.0,
            'perceptual': 0.0,
            'temporal': 0.0
        }
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                video = batch['video'].to(self.device)
                audio = batch['audio'].to(self.device)
                
                audio_features = self.whisper(audio)
                audio_embed = audio_features['last_hidden_state']
                
                timesteps = torch.randint(0, 1000, (video.size(0),), device=self.device)
                adapter_out = self.adapter(audio_embed, timesteps)
                
                noise = torch.randn_like(video)
                noisy_video = video + noise * 0.1
                pred = self.ltx(noisy_video, timesteps, adapter_out['audio_embed'])
                
                losses = self.criterion(pred, noise, audio_embed)
                
                for key in val_losses:
                    if key in losses:
                        val_losses[key] += losses[key].item()
        
        for key in val_losses:
            val_losses[key] /= len(self.val_loader)
            
        return val_losses
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'adapter_state_dict': self.adapter.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'config': self.config
        }
        
        # Save latest
        latest_path = os.path.join(self.save_dir, 'latest_checkpoint.pt')
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            
        # Save periodic
        if self.current_epoch % 5 == 0:
            periodic_path = os.path.join(
                self.save_dir, f'checkpoint_epoch_{self.current_epoch}.pt'
            )
            torch.save(checkpoint, periodic_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.adapter.load_state_dict(checkpoint['adapter_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        
    def train(self):
        """Main training loop."""
        print(f"Starting Stage 1 training for {self.config['training']['num_epochs']} epochs")
        
        for epoch in range(self.current_epoch, self.config['training']['num_epochs']):
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch()
            
            # Validate
            val_losses = self.validate()
            
            # Log
            print(f"\nEpoch {epoch} Results:")
            print(f"  Train Loss: {train_losses['total']:.4f}")
            if val_losses:
                print(f"  Val Loss: {val_losses['total']:.4f}")
            
            # Save checkpoint
            is_best = val_losses.get('total', train_losses['total']) < self.best_loss
            if is_best:
                self.best_loss = val_losses.get('total', train_losses['total'])
            
            self.save_checkpoint(is_best=is_best)
            
        print("Stage 1 training complete!")
