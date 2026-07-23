"""
Configuration Management and Model Cards
========================================
Provides unified configuration system and model metadata cards.
"""

from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass, field, asdict
import yaml
import json
from omegaconf import OmegaConf, DictConfig


@dataclass
class ModelCard:
    """
    Metadata card for a video generation model.
    Similar to HuggingFace model cards but specialized for avatar generation.
    """

    # Identity
    name: str
    version: str = "1.0.0"
    author: str = ""
    description: str = ""

    # Model specs
    architecture: str = ""  # "dit", "unet", "transformer"
    base_model: str = ""    # Original model identifier
    num_parameters: str = "" # e.g. "13.6B"
    hidden_dim: int = 2048
    num_layers: int = 24

    # Capabilities
    supported_resolutions: List[str] = field(default_factory=lambda: ["1080p"])
    supported_fps: List[int] = field(default_factory=lambda: [24])
    max_duration_seconds: int = 10
    supports_audio: bool = True
    supports_text: bool = True
    supports_image: bool = True
    supports_continuation: bool = False

    # Training info
    training_stages: List[str] = field(default_factory=list)
    recommended_batch_size: int = 4
    mixed_precision: str = "fp16"

    # Inference info
    default_steps: int = 8
    default_guidance_scale: float = 2.5
    quantization_support: List[str] = field(default_factory=list)

    # Registry info
    plugin_module: str = ""  # Python module path for plugin
    adapter_class: str = ""   # Adapter class name

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return yaml.dump(self.to_dict(), default_flow_style=False)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelCard":
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "ModelCard":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ModelCard":
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class StageConfig:
    """Configuration for a single training stage."""

    stage_name: str
    stage_type: str  # "sync", "grpo", "distill", "sft", "dpo"
    num_epochs: int = 10
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    save_interval: int = 1000
    eval_interval: int = 500
    log_interval: int = 100

    # Stage-specific
    freeze_base: bool = True
    freeze_encoder: bool = True
    unfreeze_layers: Optional[List[int]] = None
    use_lora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 128

    # Loss weights
    loss_weights: Dict[str, float] = field(default_factory=dict)

    # Optimizer
    optimizer: str = "AdamW"
    lr_scheduler: str = "cosine_with_warmup"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameworkConfig:
    """
    Unified configuration for the entire framework.
    Combines model, training, data, and inference settings.
    """

    # Project
    project_name: str = "video-avatar-enhancer"
    seed: int = 42

    # Model selection (registry names)
    model_name: str = ""           # Registered in ModelRegistry
    audio_encoder_name: str = ""   # Registered in AudioEncoderRegistry
    conditioning_name: str = ""    # Registered in ConditioningRegistry
    reward_model_name: str = ""    # Registered in RewardRegistry

    # Model card
    model_card: Optional[ModelCard] = None

    # Data
    train_data_path: str = "data/train"
    val_data_path: str = "data/val"
    video_resolution: List[int] = field(default_factory=lambda: [1080, 1920])
    fps: int = 24
    max_duration: int = 10
    audio_sample_rate: int = 16000

    # Training stages (ordered)
    stages: List[StageConfig] = field(default_factory=list)

    # Inference
    inference_config: Dict[str, Any] = field(default_factory=dict)

    # Paths
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"

    # Hardware
    device: str = "cuda"
    num_gpus: int = 1
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "FrameworkConfig":
        """Load from YAML file with OmegaConf merging."""
        conf = OmegaConf.load(path)
        return cls.from_dict(OmegaConf.to_container(conf, resolve=True))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameworkConfig":
        """Create from dictionary, handling nested dataclasses."""
        # Handle model_card
        if "model_card" in data and isinstance(data["model_card"], dict):
            data["model_card"] = ModelCard.from_dict(data["model_card"])

        # Handle stages
        if "stages" in data and isinstance(data["stages"], list):
            data["stages"] = [
                StageConfig(**s) if isinstance(s, dict) else s
                for s in data["stages"]
            ]

        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]):
        """Save to YAML file."""
        OmegaConf.save(
            OmegaConf.create(self.to_dict()),
            str(path)
        )

    def get_stage_config(self, stage_name: str) -> Optional[StageConfig]:
        """Get configuration for a specific training stage."""
        for stage in self.stages:
            if stage.stage_name == stage_name:
                return stage
        return None

    def add_stage(self, stage: StageConfig):
        """Add a training stage."""
        self.stages.append(stage)
