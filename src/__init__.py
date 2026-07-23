"""
Video Avatar Enhancer - Plugin-Based Framework
==============================================
Generic framework for enhancing ANY video generation model
with audio-driven digital human capabilities.

Usage:
    from core.registry import PluginRegistry
    from core.config import FrameworkConfig

    # Load config
    config = FrameworkConfig.from_yaml("configs/generic_template.yaml")

    # Discover plugins
    PluginRegistry.discover_plugins("src.plugins")

    # Create components
    model = PluginRegistry.create_component("model", config.model_name, {})
    encoder = PluginRegistry.create_component("audio_encoder", config.audio_encoder_name, {})
"""

__version__ = "0.2.0"
__all__ = ["core", "plugins", "audio_encoder", "models", "training", "inference", "comfyui"]
