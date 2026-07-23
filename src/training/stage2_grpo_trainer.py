"""
Stage 2 Trainer: GRPO Fine-tuning
=================================
Uses Group Relative Policy Optimization to align
generated videos with human preferences for motion naturalness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_constant_schedule_with_warmup
from typing import Dict, List, Optional
from tqdm import tqdm
import os

from ..models.dit_adapter import DiTAdapter
from .reward_model import RewardModel


class Stage2GRPOTrainer:
    """
    GRPO Trainer for Stage 2: Motion Naturalness Optimization.
    Uses reward model to fine-tune DiT with LoRA.
    """
    
    def __init__(
        self,
        config: Dict,
        ltx_model: nn.Module,
        adapter: nn.Module,
        reward_model: RewardModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str = "cuda"
    ):
        self.config = config
        self.device = device
        
        # Models
        self.ltx = ltx_model.to(device)
        self.adapter = adapter.to(device)
        self.reward_model = reward_model.to(device)
        
        # Freeze reward model
        for param in self.reward_model.parameters():
            param.requires_grad = False
        self.reward_model.eval()
        
        # Setup LoRA if enabled
        if config['model'].get('use_lora', True):
            self._setup_lora()
        
        # Unfreeze specified DiT blocks
        self._unfreeze_blocks(config['model'].get('unfreeze_dit_blocks', []))
        
        # Collect trainable parameters
        trainable_params = []
        for name, param in self.ltx.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
        trainable_params.extend(list(self.adapter.parameters()))
        
        # Optimizer
        self.optimizer = AdamW(
            trainable_params,
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Scheduler
        num_training_steps = len(train_loader) * config['training']['num_epochs']
        self.scheduler = get_constant_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config['training']['warmup_steps']
        )
        
        # GRPO hyperparameters
        self.grpo_config = config['grpo']
        self.num_candidates = self.grpo_config['num_candidates']
        self.epsilon = self.grpo_config['epsilon']
        self.beta = self.grpo_config['beta']
        self.clip_range = config['training'].get('clip_range', 0.2)
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # State
        self.current_epoch = 0
        self.global_step = 0
        self.best_reward = float('-inf')
        
        # Checkpoint dir
        self.save_dir = config['checkpoint']['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        
    def _setup_lora(self):
        """Setup LoRA for efficient fine-tuning."""
        try:
            from peft import LoraConfig, get_peft_model
            
            lora_config = LoraConfig(
                r=self.config['model']['lora_rank'],
                lora_alpha=self.config['model']['lora_alpha'],
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=0.1,
                bias="none"
            )
            
            self.ltx = get_peft_model(self.ltx, lora_config)
            print("LoRA setup complete")
            
        except ImportError:
            print("peft not installed, skipping LoRA setup")
            
    def _unfreeze_blocks(self, block_indices: List[int]):
        """Unfreeze specific DiT blocks for fine-tuning."""
        # Implementation depends on LTX structure
        # This is a placeholder
        print(f"Unfreezing DiT blocks: {block_indices}")
        
    def generate_candidates(
        self,
        audio_features: torch.Tensor,
        num_candidates: int
    ) -> List[torch.Tensor]:
        """
        Generate multiple candidate videos for GRPO.
        
        Args:
            audio_features: [B, T, D] audio conditioning
            num_candidates: Number of candidates to generate
            
        Returns:
            List of candidate videos
        """
        candidates = []
        
        for _ in range(num_candidates):
            # Sample noise
            noise = torch.randn(
                audio_features.size(0), 3, 16, 1080, 1920,
                device=self.device
            )
            
            # Generate with current policy
            with torch.no_grad():
                # Simplified - actual LTX generation
                video = self.ltx(noise, audio_features)
            
            candidates.append(video)
        
        return candidates
    
    def compute_grpo_loss(
        self,
        candidates: List[torch.Tensor],
        audio_features: torch.Tensor,
        old_log_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute GRPO loss.
        
        Args:
            candidates: List of generated videos
            audio_features: Audio conditioning
            old_log_probs: Log probabilities from old policy
            
        Returns:
            GRPO loss
        """
        # Compute rewards for all candidates
        rewards = []
        for video in candidates:
            reward_dict = self.reward_model(video)
            weighted_reward = self.reward_model.compute_weighted_reward(
                video,
                self.grpo_config['reward_weights']
            )
            rewards.append(weighted_reward)
        
        rewards = torch.stack(rewards, dim=1)  # [B, num_candidates]
        
        # Compute advantages (relative to group mean)
        mean_reward = rewards.mean(dim=1, keepdim=True)
        std_reward = rewards.std(dim=1, keepdim=True) + 1e-8
        advantages = (rewards - mean_reward) / std_reward
        
        # Compute new log probabilities (simplified)
        # In practice, this requires tracking log prob during generation
        new_log_probs = old_log_probs  # Placeholder
        
        # PPO-style clipped objective
        ratio = torch.exp(new_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
        
        policy_loss = -torch.min(
            ratio * advantages,
            clipped_ratio * advantages
        ).mean()
        
        # KL penalty
        kl_penalty = self.beta * (new_log_probs - old_log_probs).pow(2).mean()
        
        total_loss = policy_loss + kl_penalty
        
        return total_loss
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.ltx.train()
        self.adapter.train()
        
        epoch_metrics = {
            'grpo_loss': 0.0,
            'mean_reward': 0.0,
            'max_reward': 0.0
        }
        
        pbar = tqdm(self.train_loader, desc=f"GRPO Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            audio = batch['audio'].to(self.device)
            
            # Generate candidates
            candidates = self.generate_candidates(audio, self.num_candidates)
            
            # Compute old log probs (placeholder)
            old_log_probs = torch.zeros(
                audio.size(0), self.num_candidates,
                device=self.device
            )
            
            # Compute GRPO loss
            loss = self.compute_grpo_loss(candidates, audio, old_log_probs)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.ltx.parameters() if p.requires_grad],
                self.config['training']['max_grad_norm']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Metrics
            with torch.no_grad():
                rewards = []
                for video in candidates:
                    r = self.reward_model.compute_weighted_reward(
                        video, self.grpo_config['reward_weights']
                    )
                    rewards.append(r.mean().item())
            
            epoch_metrics['grpo_loss'] += loss.item()
            epoch_metrics['mean_reward'] += sum(rewards) / len(rewards)
            epoch_metrics['max_reward'] += max(rewards)
            
            pbar.set_postfix({
                'loss': loss.item(),
                'reward': sum(rewards) / len(rewards)
            })
            
            self.global_step += 1
        
        for key in epoch_metrics:
            epoch_metrics[key] /= len(self.train_loader)
        
        return epoch_metrics
    
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        if self.val_loader is None:
            return {}
        
        self.ltx.eval()
        val_metrics = {'mean_reward': 0.0}
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                audio = batch['audio'].to(self.device)
                
                # Generate single candidate
                candidates = self.generate_candidates(audio, 1)
                video = candidates[0]
                
                reward = self.reward_model.compute_weighted_reward(
                    video, self.grpo_config['reward_weights']
                )
                val_metrics['mean_reward'] += reward.mean().item()
        
        val_metrics['mean_reward'] /= len(self.val_loader)
        return val_metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """Save checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'ltx_state_dict': self.ltx.state_dict(),
            'adapter_state_dict': self.adapter.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_reward': self.best_reward,
            'config': self.config
        }
        
        latest_path = os.path.join(self.save_dir, 'latest_checkpoint.pt')
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
    
    def train(self):
        """Main training loop."""
        print(f"Starting Stage 2 GRPO training")
        
        for epoch in range(self.current_epoch, self.config['training']['num_epochs']):
            self.current_epoch = epoch
            
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            
            print(f"\nEpoch {epoch} Results:")
            print(f"  GRPO Loss: {train_metrics['grpo_loss']:.4f}")
            print(f"  Mean Reward: {train_metrics['mean_reward']:.4f}")
            
            is_best = val_metrics.get('mean_reward', train_metrics['mean_reward']) > self.best_reward
            if is_best:
                self.best_reward = val_metrics.get('mean_reward', train_metrics['mean_reward'])
            
            self.save_checkpoint(is_best=is_best)
        
        print("Stage 2 training complete!")
