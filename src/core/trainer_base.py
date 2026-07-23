"""
Generic Trainer Base
===================
Template training loop that works with any registered model adapter,
audio encoder, and conditioning module via the plugin registry.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from typing import Dict, List, Optional, Any
from pathlib import Path
import os
from tqdm import tqdm

from .base import BaseModelAdapter, BaseAudioEncoder, BaseTrainer
from .config import StageConfig


class GenericTrainer(BaseTrainer):
    """
    Universal trainer supporting multiple stage types:
    - 'sync': Audio-visual synchronization (adapter only)
    - 'grpo': Reinforcement learning with reward model
    - 'distill': Knowledge distillation from teacher
    - 'sft': Supervised fine-tuning
    - 'dpo': Direct preference optimization
    """

    STAGE_TYPES = {"sync", "grpo", "distill", "sft", "dpo"}

    def __init__(
        self,
        stage_config: StageConfig,
        model_adapter: BaseModelAdapter,
        audio_encoder: BaseAudioEncoder,
        device: str = "cuda",
        reward_model: Optional[nn.Module] = None,
        teacher_adapter: Optional[BaseModelAdapter] = None,
    ):
        self.stage_config = stage_config
        self.model_adapter = model_adapter.to(device)
        self.audio_encoder = audio_encoder.to(device)
        self.device = device
        self.reward_model = reward_model
        self.teacher_adapter = teacher_adapter

        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('inf') if stage_config.stage_type == "sync" else float('-inf')

        # Collect trainable parameters based on stage type
        self.trainable_params = self._collect_trainable_params()

        # Optimizer
        self.optimizer = AdamW(
            self.trainable_params,
            lr=stage_config.learning_rate,
            weight_decay=stage_config.weight_decay,
        )

        # Scheduler placeholder
        self.scheduler = None

        # Loss functions
        self.criterion = nn.MSELoss()

    def _collect_trainable_params(self) -> List[torch.nn.Parameter]:
        """Determine which parameters to train based on stage config."""
        params = []
        sc = self.stage_config

        if sc.freeze_base:
            self.model_adapter.freeze_base()
        else:
            for p in self.model_adapter.parameters():
                p.requires_grad = True

        if sc.unfreeze_layers is not None:
            self.model_adapter.unfreeze_layers(sc.unfreeze_layers)

        if sc.freeze_encoder:
            for p in self.audio_encoder.parameters():
                p.requires_grad = False
            self.audio_encoder.eval()

        # Collect all parameters that require grad
        for name, param in self.model_adapter.named_parameters():
            if param.requires_grad:
                params.append(param)

        # Audio encoder adapter layers may be trainable
        for name, param in self.audio_encoder.named_parameters():
            if param.requires_grad:
                params.append(param)

        return params

    def setup_scheduler(self, num_training_steps: int):
        """Initialize learning rate scheduler."""
        sc = self.stage_config
        if sc.lr_scheduler == "cosine_with_warmup":
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=sc.warmup_steps,
                num_training_steps=num_training_steps,
            )

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Route to stage-specific training step."""
        stage_type = self.stage_config.stage_type
        if stage_type == "sync":
            return self._sync_step(batch)
        elif stage_type == "grpo":
            return self._grpo_step(batch)
        elif stage_type == "distill":
            return self._distill_step(batch)
        elif stage_type == "sft":
            return self._sft_step(batch)
        elif stage_type == "dpo":
            return self._dpo_step(batch)
        else:
            raise ValueError(f"Unknown stage type: {stage_type}")

    def _sync_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Audio-visual synchronization training step."""
        video = batch['video'].to(self.device)
        audio = batch['audio'].to(self.device)

        # Extract audio features
        with torch.no_grad() if self.audio_encoder.freeze else torch.enable_grad():
            audio_out = self.audio_encoder(audio)
            audio_feats = audio_out.get("frame_aligned", audio_out["last_hidden_state"])

        # Forward through model adapter
        timesteps = torch.randint(0, 1000, (video.size(0),), device=self.device)
        pred = self.model_adapter(video, audio_feats, timesteps)

        # Compute losses
        recon_loss = self.criterion(pred, video)

        # Lip sync loss (if available)
        sync_loss = torch.tensor(0.0, device=self.device)
        if hasattr(self.model_adapter, 'compute_sync_loss'):
            sync_loss = self.model_adapter.compute_sync_loss(pred, video, audio_feats)

        weights = self.stage_config.loss_weights
        loss = (
            weights.get("recon", 1.0) * recon_loss +
            weights.get("sync", 0.0) * sync_loss
        )

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.trainable_params, self.stage_config.max_grad_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "loss": loss.item(),
            "recon": recon_loss.item(),
            "sync": sync_loss.item(),
        }

    def _grpo_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """GRPO reinforcement learning step."""
        audio = batch['audio'].to(self.device)

        # Extract audio features
        with torch.no_grad():
            audio_out = self.audio_encoder(audio)
            audio_feats = audio_out.get("frame_aligned", audio_out["last_hidden_state"])

        # Generate candidates
        num_candidates = self.stage_config.loss_weights.get("num_candidates", 4)
        candidates = []
        for _ in range(num_candidates):
            noise = torch.randn_like(audio_feats[:, :1, :1])  # Placeholder
            # Actual generation would go here
            candidates.append(noise)

        # Score with reward model
        rewards = []
        if self.reward_model is not None:
            for cand in candidates:
                r = self.reward_model.compute_weighted_reward(cand)
                rewards.append(r)

        # Compute GRPO loss (simplified)
        loss = torch.stack([r.mean() for r in rewards]).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"grpo_loss": loss.item(), "mean_reward": loss.item()}

    def _distill_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Knowledge distillation step."""
        video = batch['video'].to(self.device)
        audio = batch['audio'].to(self.device)

        audio_out = self.audio_encoder(audio)
        audio_feats = audio_out.get("frame_aligned", audio_out["last_hidden_state"])
        timesteps = torch.randint(0, 1000, (video.size(0),), device=self.device)

        # Student prediction
        student_pred = self.model_adapter(video, audio_feats, timesteps)

        # Teacher prediction
        with torch.no_grad():
            teacher_pred = self.teacher_adapter(video, audio_feats, timesteps)

        loss = self.criterion(student_pred, teacher_pred)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"distill_loss": loss.item()}

    def _sft_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Supervised fine-tuning step."""
        video = batch['video'].to(self.device)
        audio = batch['audio'].to(self.device)
        target = batch.get('target', video).to(self.device)

        audio_out = self.audio_encoder(audio)
        audio_feats = audio_out.get("frame_aligned", audio_out["last_hidden_state"])
        timesteps = torch.randint(0, 1000, (video.size(0),), device=self.device)

        pred = self.model_adapter(video, audio_feats, timesteps)
        loss = self.criterion(pred, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"sft_loss": loss.item()}

    def _dpo_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Direct preference optimization step."""
        # Placeholder for DPO implementation
        return {"dpo_loss": 0.0}

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Run validation."""
        self.model_adapter.eval()
        metrics = {}
        total = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                step_metrics = self.train_step(batch)
                for k, v in step_metrics.items():
                    metrics[k] = metrics.get(k, 0.0) + v
                total += 1

        return {k: v / total for k, v in metrics.items()}

    def save_checkpoint(self, path: Path, is_best: bool = False):
        """Save checkpoint."""
        os.makedirs(path, exist_ok=True)
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "stage_config": self.stage_config.to_dict(),
            "model_adapter": self.model_adapter.state_dict(),
            "audio_encoder": self.audio_encoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            checkpoint["scheduler"] = self.scheduler.state_dict()

        save_path = Path(path) / f"checkpoint_epoch_{self.current_epoch}.pt"
        torch.save(checkpoint, save_path)

        if is_best:
            best_path = Path(path) / "best_model.pt"
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, path: Path):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.model_adapter.load_state_dict(checkpoint["model_adapter"])
        self.audio_encoder.load_state_dict(checkpoint["audio_encoder"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        save_dir: str = "./checkpoints",
    ):
        """Main training loop."""
        num_steps = len(train_dataloader) * self.stage_config.num_epochs
        self.setup_scheduler(num_steps)

        for epoch in range(self.current_epoch, self.stage_config.num_epochs):
            self.current_epoch = epoch
            self.model_adapter.train()

            epoch_metrics = {}
            pbar = tqdm(train_dataloader, desc=f"Epoch {epoch}")

            for batch in pbar:
                step_metrics = self.train_step(batch)
                for k, v in step_metrics.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v

                self.global_step += 1
                pbar.set_postfix({k: f"{v:.4f}" for k, v in step_metrics.items()})

            # Average metrics
            epoch_metrics = {k: v / len(train_dataloader) for k, v in epoch_metrics.items()}

            # Validation
            if val_dataloader is not None:
                val_metrics = self.validate(val_dataloader)
                print(f"Validation: {val_metrics}")

            # Save checkpoint
            is_best = self._is_best(epoch_metrics)
            self.save_checkpoint(save_dir, is_best=is_best)

            print(f"Epoch {epoch} complete: {epoch_metrics}")

    def _is_best(self, metrics: Dict[str, float]) -> bool:
        """Determine if current checkpoint is the best."""
        primary_metric = "loss" if "loss" in metrics else list(metrics.keys())[0]
        value = metrics[primary_metric]

        if self.stage_config.stage_type in {"sync", "distill", "sft"}:
            is_best = value < self.best_metric
        else:
            is_best = value > self.best_metric

        if is_best:
            self.best_metric = value
        return is_best
