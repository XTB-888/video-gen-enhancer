# Plugin Development Guide

This guide shows you how to add support for **ANY video generation model** to the VideoGen Enhancer framework. Whether you're working with DiT, UNet, or Transformer-based architectures, the plugin system makes integration straightforward.

## Quick Start: Add a New Model in 5 Steps

### Step 1: Create Your Plugin File

Create `src/plugins/my_model_plugin.py`:

```python
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any

from core.base import BaseModelAdapter
from core.registry import ModelRegistry


@ModelRegistry.register(
    "my-awesome-model",
    metadata={
        "author": "Your Name",
        "parameters": "7B",
        "architecture": "dit",  # or "unet", "transformer"
    }
)
class MyModelAdapter(BaseModelAdapter):
    """Adapter for your video generation model."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._base_model = None
        self._num_layers = config.get("num_layers", 24)

    def load_base_model(self, device: str = "cuda") -> nn.Module:
        """Load your model here."""
        # Example: from diffusers import YourPipeline
        # self._base_model = YourPipeline.from_pretrained(...)
        self._base_model = nn.Identity()
        return self._base_model

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def model_type(self) -> str:
        return "dit"  # or "unet", "transformer"

    def get_inject_layers(self) -> List[int]:
        # Which layers should receive audio conditioning?
        return list(range(self._num_layers // 2, self._num_layers, 2))

    def inject_conditioning(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        audio_features: torch.Tensor,
        timestep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Inject audio into a specific layer."""
        # Your custom conditioning logic here
        return hidden_states

    def forward(self, latent, audio_features, timestep, **kwargs):
        if self._base_model is None:
            self.load_base_model()
        return latent

    def freeze_base(self):
        if self._base_model is not None:
            for p in self._base_model.parameters():
                p.requires_grad = False

    def unfreeze_layers(self, layer_indices: Optional[List[int]] = None):
        if layer_indices is None:
            layer_indices = list(range(self._num_layers - 5, self._num_layers))
        print(f"Unfreezing layers: {layer_indices}")
```

### Step 2: Register Your Plugin

No additional registration needed! The `@ModelRegistry.register` decorator automatically registers your model.

### Step 3: Update Config

Edit `configs/generic_template.yaml`:

```yaml
model_name: "my-awesome-model"
```

### Step 4: Train

```bash
python scripts/train_generic.py --config configs/generic_template.yaml
```

### Step 5: Infer

```bash
python scripts/inference_generic.py --config configs/generic_template.yaml --audio input.wav
```

---

## Adding a New Audio Encoder

Create `src/audio_encoder/my_encoder.py`:

```python
import torch
from typing import Dict
from core.base import BaseAudioEncoder
from core.registry import AudioEncoderRegistry


@AudioEncoderRegistry.register("my-encoder")
class MyAudioEncoder(BaseAudioEncoder):
    def preprocess(self, audio_input, sample_rate=16000):
        # Your preprocessing logic
        return torch.randn(1, 80, 3000)

    def extract_features(self, processed_audio, return_all_layers=False):
        # Your feature extraction
        return {"last_hidden_state": torch.randn(1, 150, 768)}

    def align_to_frames(self, audio_features, num_frames, fps=24.0):
        # Temporal alignment
        return torch.randn(1, num_frames, 768)
```

---

## Adding a New Training Stage Type

Extend `GenericTrainer` in `src/core/trainer_base.py`:

1. Add your stage type to `STAGE_TYPES`
2. Implement `_your_type_step(self, batch)` method
3. Configure in YAML:

```yaml
stages:
  - stage_name: "my_custom_stage"
    stage_type: "your_type"
    ...
```

---

## Architecture Comparison

| Aspect | Original (LTX-only) | Generic Framework |
|--------|-------------------|-------------------|
| Model support | Hardcoded LTX | Any via plugin |
| Audio encoder | Whisper only | Any via registry |
| Training | Fixed 2 stages | Configurable N stages |
| Conditioning | FiLM only | Any via BaseConditioningModule |
| Config | Model-specific YAML | Universal template |
| Switch model | Edit code | Change one line in YAML |

---

## Available Hooks

The framework provides hooks at every step:

| Hook | Method | When Called |
|------|--------|-------------|
| Pre-training | `setup_scheduler()` | Before training starts |
| Per-step | `train_step()` | Every batch |
| Validation | `validate()` | Every eval interval |
| Checkpoint | `save_checkpoint()` | Every save interval |
| Load | `load_checkpoint()` | On resume |

Override any hook in your custom trainer by subclassing `GenericTrainer`.
