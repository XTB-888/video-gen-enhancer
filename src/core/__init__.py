"""
Video Avatar Enhancer - Core Framework
======================================
Generic plugin-based framework for enhancing any video generation model
with audio-driven digital human capabilities.
"""

from .base import (
    BaseAudioEncoder,
    BaseModelAdapter,
    BaseConditioningModule,
    BaseTrainer,
    BaseInferencePipeline,
    BaseRewardModel,
)
from .registry import ModelRegistry, PluginRegistry
from .config import FrameworkConfig, ModelCard
from .trainer_base import GenericTrainer
from .pipeline_base import GenericInferencePipeline

__all__ = [
    "BaseAudioEncoder",
    "BaseModelAdapter",
    "BaseConditioningModule",
    "BaseTrainer",
    "BaseInferencePipeline",
    "BaseRewardModel",
    "ModelRegistry",
    "PluginRegistry",
    "FrameworkConfig",
    "ModelCard",
    "GenericTrainer",
    "GenericInferencePipeline",
]
