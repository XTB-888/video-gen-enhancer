# VideoGen Enhancer

<p align="center">
  <img src="docs/assets/logo.png" alt="VideoGen Enhancer Logo" width="200"/>
</p>

<p align="center">
  <strong>Universal Plugin-Based Video Generation Enhancement Framework</strong><br>
  <sub>Enhance ANY video generation model with audio conditioning, RL fine-tuning, and deployment optimizations</sub>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#training">Training</a> •
  <a href="#inference">Inference</a> •
  <a href="#comfyui">ComfyUI</a>
</p>

---

## Overview

VideoGen Enhancer is a **universal, plugin-based framework** for enhancing ANY video generation model with audio-driven conditioning capabilities. While it includes built-in support for [LTX 2.3](https://github.com/Lightricks/LTX-Video), [LongCat-Video-Avatar 1.5](https://github.com/meituan/LongCat-Video-Avatar), and [CogVideo 5B](https://github.com/THUDM/CogVideo), its architecture is designed to be **model-agnostic**.

**Key capabilities:**

- **Universal Model Support**: Plugin architecture allows easy integration of any DiT/UNet/Transformer-based video model
- **Whisper-Large-v3 Audio Encoding**: Rich phonetic and semantic audio features for conditioning
- **FiLM Conditioning**: Precise audio-visual synchronization via feature modulation
- **GRPO Fine-tuning**: Human preference-aligned generation quality
- **Multi-stage Training**: Progressive calibration for optimal quality (sync → RL → distill)
- **Production Optimizations**: FP8/GGUF quantization, spatial/temporal upscaling
- **ComfyUI Integration**: Visual workflow for content creators

### Use Cases (Digital Human is Just One Option)

| Use Case | Description | Example Model |
|----------|-------------|---------------|
| **Digital Human / Lip Sync** | Audio-driven facial generation | LTX 2.3, LongCat 1.5 |
| **Animated Character Driving** | Voice-driven 2D/3D character animation | Any model + custom adapter |
| **Style Transfer** | Audio rhythm guides visual style | CogVideo 5B |
| **Video Editing & Continuation** | Audio-aligned video completion | Any model |
| **Music Visualization** | Beat-synchronized generative visuals | Custom adapters |
| **Ad & Educational Content** | Automated video generation from audio | Any model |

## Features

### 🎯 High-Fidelity Audio-Visual Synchronization
- Whisper-based audio feature extraction for precise sync (lip, motion, or rhythm)
- Frame-aligned temporal features for smooth generation
- Contrastive learning for audio-visual alignment

### 🎨 Quality Enhancement via RL
- GRPO reinforcement learning for generation quality improvement
- Multi-dimensional reward model (smoothness, physics, consistency, style)
- LoRA-based efficient fine-tuning for any model

### ⚡ Optimized Inference
- FP8 and GGUF quantization support
- Block swapping for low VRAM (8GB+)
- 8-step DMD-distilled generation (~1 min for 10s video)

### 📐 Resolution Enhancement
- Spatial upscaling: 1080p → 4K
- Temporal upscaling: 24fps → 48fps
- Progressive enhancement pipeline

### 🔧 ComfyUI Integration
- Custom nodes for audio conditioning analysis
- Visual workflow construction
- One-click video generation and upscaling

## Installation

### Requirements

- Python 3.9+
- CUDA 11.8+ (for GPU)
- 24GB+ VRAM recommended (8GB+ with optimizations)

### Setup

```bash
# Clone repository
git clone https://github.com/XTB-888/video-gen-enhancer.git
cd video-gen-enhancer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

### Optional: ComfyUI Support

```bash
pip install -e ".[comfyui]"
```

## Quick Start

### 1. Prepare Data

Organize your training data:
```
data/
  adhp-hd/
    train/
      video_001.mp4
      video_001.wav
      ...
    val/
      ...
```

### 2. Stage 1: Train Whisper Adapter

```bash
python scripts/train_stage1.py \
  --config configs/stage1_whisper_sync.yaml \
  --base_config configs/base.yaml
```

### 3. Stage 2: GRPO Fine-tuning

```bash
python scripts/train_stage2.py \
  --config configs/stage2_grpo.yaml \
  --base_config configs/base.yaml \
  --stage1_checkpoint checkpoints/stage1/best_model.pt
```

### 4. Generate Videos

```bash
python scripts/inference.py \
  --config configs/inference.yaml \
  --audio input.wav \
  --output output.mp4 \
  --reference face.jpg \
  --prompt "Professional news anchor speaking"
```

## Training

### Configuration

All training parameters are controlled via YAML configs:

| Config | Purpose | Key Parameters |
|--------|---------|----------------|
| `base.yaml` | Shared settings | Model paths, data dirs |
| `stage1_whisper_sync.yaml` | Sync calibration | Adapter dim, loss weights |
| `stage2_grpo.yaml` | Motion tuning | LoRA rank, GRPO params |

### Stage 1: Synchronization

Trains the adapter network while keeping LTX and Whisper frozen:

```yaml
model:
  freeze_ltx: true
  freeze_whisper: true
  adapter_dim: 512
  use_film: true

training:
  batch_size: 4
  learning_rate: 1.0e-4
  sync_loss_weight: 1.0
  recon_loss_weight: 0.5
```

**Expected Results:**
- Training time: ~40 hours on 8x A100
- Loss convergence: ~0.15 total loss
- Lip sync accuracy: >90%

### Stage 2: Motion Naturalness

Fine-tunes DiT with GRPO using reward model:

```yaml
model:
  use_lora: true
  lora_rank: 64
  unfreeze_dit_blocks: [8, 9, 10, 11, 12]

grpo:
  num_candidates: 4
  epsilon: 0.2
  beta: 0.1
```

**Expected Results:**
- Training time: ~40 hours on 8x A100
- Mean reward improvement: +35%
- Motion naturalness: Comparable to LongCat 1.5

## Inference

### Basic Usage

```python
from src.inference.pipeline import AvatarGenerationPipeline

# Initialize pipeline (works with ANY registered model)
pipeline = AvatarGenerationPipeline(
    config_path="configs/inference.yaml",
    device="cuda"
)

# Generate video from audio conditioning
video = pipeline.generate(
    audio_input="speech.wav",          # Audio for conditioning
    reference_image=reference_image,    # Optional: visual reference
    text_prompt="Scene description",    # Optional: text guidance
    num_frames=121,
    fps=24
)

# Save
pipeline.save_video(video, "output.mp4", fps=24)
```

### Video Continuation

For long videos without ID drift:

```python
# Generate in segments
segment1 = pipeline.generate(audio_segment1)
segment2 = pipeline.video_continuation(
    segment1,
    audio_segment2,
    overlap_frames=5
)
```

### Quantization

For low VRAM GPUs:

```python
from src.inference.quantizer import ModelQuantizer

# Get optimal config for your GPU
config = ModelQuantizer.get_optimal_config(gpu_memory_gb=12)

# Apply FP8 quantization
quantizer = ModelQuantizer(model)
model = quantizer.quantize_fp8(model)
```

## ComfyUI

### Installation

1. Copy `src/comfyui/nodes` to your ComfyUI custom nodes directory
2. Restart ComfyUI

### Available Nodes

| Node | Input | Output | Description |
|------|-------|--------|-------------|
| `WhisperSyncNode` | Audio file | Features, Score | Extract audio features |
| `VideoGenNode` | Features, Config | Video, Preview | Generate video from audio conditioning |
| `UpscalerNode` | Video, Scale | Video | Upscale resolution/fps |

### Example Workflow

```
[Audio File] ──▶ [WhisperSyncNode] ──▶ [VideoGenNode] ──▶ [UpscalerNode] ──▶ [Video Output]
                                                    │
[Reference Image] ──────────────────────────────────┤
                                                    │
[Config/Checkpoint] ────────────────────────────────┘
```

## Project Structure

```
video-gen-enhancer/
├── configs/                 # Configuration files (YAML-driven, model-agnostic)
│   ├── base.yaml
│   ├── generic_template.yaml   # Universal template for ANY model
│   ├── stage1_whisper_sync.yaml
│   ├── stage2_grpo.yaml
│   └── inference.yaml
├── src/                     # Source code
│   ├── core/                # Abstract base classes & registries (NEW)
│   │   ├── base.py          # 6 abstract base classes
│   │   ├── registry.py      # Plugin registration system
│   │   ├── config.py        # FrameworkConfig & ModelCard
│   │   ├── trainer_base.py  # GenericTrainer (5 stage types)
│   │   └── pipeline_base.py # GenericInferencePipeline
│   ├── plugins/             # Model plugins (EXTENSIBLE)
│   │   ├── ltx_plugin.py
│   │   ├── longcat_plugin.py
│   │   └── cogvideo_plugin.py
│   ├── audio_encoder/       # Audio encoders (Whisper, extensible)
│   ├── models/              # DiT adapter, FiLM, losses
│   ├── training/            # Stage 1 & 2 trainers
│   ├── inference/           # Pipeline, quantization, upscaling
│   └── comfyui/             # ComfyUI nodes
├── scripts/                 # Training & inference scripts
│   ├── train_generic.py     # Universal training script
│   └── inference_generic.py # Universal inference script
├── docs/                    # Documentation
├── requirements.txt         # Dependencies
└── setup.py                # Package setup
```

## Performance

### Training (8x A100)

| Stage | Epochs | Time | Memory |
|-------|--------|------|--------|
| Stage 1 | 20 | ~40h | ~40GB |
| Stage 2 | 10 | ~40h | ~48GB |

### Inference

| Resolution | GPU | Steps | Time | Memory |
|-----------|-----|-------|------|--------|
| 1080p | A100 | 8 | ~60s | 24GB |
| 1080p | RTX 4090 | 8 | ~90s | 20GB |
| 1080p + FP8 | RTX 3090 | 8 | ~80s | 12GB |
| 4K + Upscale | A100 | 8 | ~120s | 32GB |

## Architecture

For detailed architecture documentation, see [docs/architecture.md](docs/architecture.md).

Key components:
- **WhisperAudioEncoder**: Frozen feature extraction
- **WhisperAdapter**: Trainable audio-to-DiT mapping
- **FiLMLayer**: Feature-wise linear modulation
- **DiTAdapter**: DiT wrapper with audio injection
- **RewardModel**: Multi-dimensional quality assessment
- **Stage2GRPOTrainer**: Policy optimization

## Contributing

We welcome contributions! Areas of interest:

- Additional audio encoders (Wav2Vec2, HuBERT)
- New reward dimensions
- Improved upscaling networks
- Additional ComfyUI nodes
- Documentation improvements

Please read our [Contributing Guide](CONTRIBUTING.md) for details.

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

## Acknowledgments

- [LongCat-Video-Avatar 1.5](https://github.com/meituan/LongCat-Video-Avatar) by Meituan
- [LTX-Video 2.3](https://github.com/Lightricks/LTX-Video) by Lightricks
- [OpenAI Whisper](https://github.com/openai/whisper) for audio encoding
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) for workflow integration

## Citation

```bibtex
@software{video_gen_enhancer,
  title = {VideoGen Enhancer: Universal Plugin-Based Video Generation Enhancement},
  author = {XTB-888},
  year = {2026},
  url = {https://github.com/XTB-888/video-gen-enhancer}
}
```

## Roadmap

- [ ] More built-in model plugins (Wan, HunyuanVideo, etc.)
- [ ] Real-time inference optimization
- [ ] Multi-condition support (audio + pose + text)
- [ ] Emotion and style control interface
- [ ] Mobile deployment (CoreML/ONNX)
- [ ] Web UI for easy interaction
- [ ] Distributed training support

## Support

- 📖 [Documentation](docs/)
- 🐛 [Issue Tracker](../../issues)
- 💬 [Discussions](../../discussions)

---

<p align="center">
  Built with ❤️ by the VideoGen Enhancer Team
</p>
