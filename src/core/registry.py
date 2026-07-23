"""
Plugin Registry System
======================
Enables dynamic discovery and registration of models, encoders,
adapters, and conditioning mechanisms.
"""

from typing import Dict, Type, Any, Callable, Optional
import importlib
import pkgutil
import inspect
from pathlib import Path

from .base import (
    BaseAudioEncoder,
    BaseModelAdapter,
    BaseConditioningModule,
    BaseRewardModel,
    BaseTrainer,
    BaseInferencePipeline,
)


class Registry:
    """Generic registry for plugin components."""

    def __init__(self, name: str, base_class: Type):
        self.name = name
        self.base_class = base_class
        self._registry: Dict[str, Type] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        cls: Optional[Type] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Callable:
        """
        Register a component class.

        Can be used as decorator or direct call:
            @registry.register("my_model")
            class MyModel(BaseModelAdapter): ...

            registry.register("my_model", MyModel)
        """
        def decorator(cls: Type) -> Type:
            if not issubclass(cls, self.base_class):
                raise TypeError(
                    f"{cls.__name__} must inherit from {self.base_class.__name__}"
                )
            self._registry[name] = cls
            self._metadata[name] = metadata or {}
            return cls

        if cls is not None:
            return decorator(cls)
        return decorator

    def get(self, name: str) -> Type:
        """Get registered class by name."""
        if name not in self._registry:
            raise KeyError(
                f"'{name}' not found in {self.name} registry. "
                f"Available: {list(self._registry.keys())}"
            )
        return self._registry[name]

    def create(self, name: str, config: Dict[str, Any], **kwargs) -> Any:
        """Instantiate a registered component."""
        cls = self.get(name)
        return cls(config, **kwargs)

    def list(self) -> Dict[str, Dict[str, Any]]:
        """List all registered components with metadata."""
        return {
            name: {
                "class": cls.__name__,
                "module": cls.__module__,
                **self._metadata.get(name, {})
            }
            for name, cls in self._registry.items()
        }

    def has(self, name: str) -> bool:
        """Check if name is registered."""
        return name in self._registry

    def unregister(self, name: str):
        """Remove a registered component."""
        if name in self._registry:
            del self._registry[name]
            del self._metadata[name]

    def __contains__(self, name: str) -> bool:
        return self.has(name)

    def __repr__(self) -> str:
        items = ", ".join(self._registry.keys())
        return f"{self.name}Registry({items})"


# Global registries
ModelRegistry = Registry("Model", BaseModelAdapter)
AudioEncoderRegistry = Registry("AudioEncoder", BaseAudioEncoder)
ConditioningRegistry = Registry("Conditioning", BaseConditioningModule)
RewardRegistry = Registry("Reward", BaseRewardModel)
TrainerRegistry = Registry("Trainer", BaseTrainer)
PipelineRegistry = Registry("Pipeline", BaseInferencePipeline)


class PluginRegistry:
    """
    Central plugin manager that coordinates all component registries
    and handles plugin discovery/loading.
    """

    REGISTRIES = {
        "model": ModelRegistry,
        "audio_encoder": AudioEncoderRegistry,
        "conditioning": ConditioningRegistry,
        "reward": RewardRegistry,
        "trainer": TrainerRegistry,
        "pipeline": PipelineRegistry,
    }

    @classmethod
    def discover_plugins(cls, plugin_package: str = "src.plugins"):
        """
        Auto-discover plugins from a package path.

        Args:
            plugin_package: Python package path containing plugin modules
        """
        try:
            package = importlib.import_module(plugin_package)
            prefix = package.__name__ + "."

            for _, modname, ispkg in pkgutil.iter_modules(
                package.__path__, prefix
            ):
                if not ispkg:
                    try:
                        importlib.import_module(modname)
                    except Exception as e:
                        print(f"Warning: Could not load plugin {modname}: {e}")
        except ImportError:
            print(f"Plugin package '{plugin_package}' not found")

    @classmethod
    def load_plugin_from_path(cls, path: Path):
        """Load a single plugin module from filesystem path."""
        spec = importlib.util.spec_from_file_location(
            path.stem, path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @classmethod
    def get_registry(cls, component_type: str) -> Registry:
        """Get registry by component type name."""
        if component_type not in cls.REGISTRIES:
            raise KeyError(
                f"Unknown component type '{component_type}'. "
                f"Available: {list(cls.REGISTRIES.keys())}"
            )
        return cls.REGISTRIES[component_type]

    @classmethod
    def create_component(
        cls,
        component_type: str,
        name: str,
        config: Dict[str, Any],
        **kwargs
    ) -> Any:
        """Create any registered component by type and name."""
        registry = cls.get_registry(component_type)
        return registry.create(name, config, **kwargs)

    @classmethod
    def list_all(cls) -> Dict[str, Dict[str, Any]]:
        """List all registered components across all registries."""
        return {
            reg_name: registry.list()
            for reg_name, registry in cls.REGISTRIES.items()
        }
