# VideoGen Enhancer

<p align="center">
  <img src="docs/assets/logo.png" alt="VideoGen Enhancer Logo" width="200"/>
</p>

<p align="center">
  <strong>通用插件式视频生成增强框架</strong><br>
  <sub>为任意视频生成模型注入音频条件、强化学习微调、知识蒸馏与部署优化能力</sub>
</p>

<p align="center">
  <a href="#特性">特性</a> •
  <a href="#安装">安装</a> •
  <a href="#快速开始">快速开始</a> •
  <a href="#训练">训练</a> •
  <a href="#推理">推理</a> •
  <a href="#comfyui">ComfyUI</a>
</p>

---

## 概述

VideoGen Enhancer 是一个**通用、插件式框架**，用于为任意视频生成模型添加音频驱动条件生成能力。框架内置支持 [LTX 2.3](https://github.com/Lightricks/LTX-Video)、[LongCat-Video-Avatar 1.5](https://github.com/meituan/LongCat-Video-Avatar) 和 [CogVideo 5B](https://github.com/THUDM/CogVideo)，但其架构设计是**模型无关的**。

**核心能力：**

- **通用模型支持**：插件架构可轻松集成任意 DiT / UNet / Transformer 视频模型
- **Whisper-Large-v3 音频编码**：提取丰富的语音学和语义音频特征用于条件生成
- **FiLM 条件调制**：通过特征调制实现精确的音画同步
- **GRPO 强化学习微调**：基于人类偏好的生成质量优化
- **多阶段训练**：渐进式校准达到最优质量（同步 → 强化学习 → 蒸馏）
- **生产级优化**：FP8/GGUF 量化、空间/时序超分辨率
- **ComfyUI 集成**：可视化工作流，降低使用门槛

### 应用场景（数字人只是其中之一）

| 应用场景 | 说明 | 示例模型 |
|----------|------|----------|
| **数字人 / 口型同步** | 音频驱动面部生成 | LTX 2.3, LongCat 1.5 |
| **动画角色驱动** | 语音驱动 2D/3D 角色动画 | 任意模型 + 自定义适配器 |
| **风格迁移** | 音频节奏引导画面风格 | CogVideo 5B |
| **视频编辑与续写** | 音频对齐的视频补全 | 任意模型 |
| **音乐可视化** | 节拍同步的生成式视觉效果 | 自定义适配器 |
| **广告与教育内容** | 从音频自动生成视频 | 任意模型 |

## 特性

### 🎯 高保真音画同步
- 基于 Whisper 的音频特征提取，支持口型、动作、节奏等多种同步模式
- 帧级时序特征对齐，生成流畅自然
- 对比学习实现音画深度对齐

### 🎨 强化学习质量增强
- GRPO 强化学习优化生成质量
- 多维奖励模型（平滑度、物理合理性、一致性、风格）
- 基于 LoRA 的高效微调，适用于任意模型

### ⚡ 推理优化
- 支持 FP8 和 GGUF 量化
- 显存不足时自动块交换（8GB+ 可用）
- 8 步 DMD 蒸馏生成（10 秒视频约 1 分钟）

### 📐 分辨率增强
- 空间超分：1080p → 4K
- 时序插帧：24fps → 48fps
- 渐进式增强管线

### 🔧 ComfyUI 集成
- 音频条件分析自定义节点
- 可视化工作流搭建
- 一键生成视频与超分

## 安装

### 环境要求

- Python 3.9+
- CUDA 11.8+（GPU 环境）
- 推荐 24GB+ 显存（优化后 8GB+ 可用）

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/XTB-888/video-gen-enhancer.git
cd video-gen-enhancer

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或: venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 安装包
pip install -e .
```

### 可选：ComfyUI 支持

```bash
pip install -e ".[comfyui]"
```

## 快速开始

### 1. 准备数据

按以下结构组织训练数据：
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

### 2. 第一阶段：训练同步适配器

```bash
python scripts/train_stage1.py \
  --config configs/stage1_whisper_sync.yaml \
  --base_config configs/base.yaml
```

### 3. 第二阶段：GRPO 强化学习微调

```bash
python scripts/train_stage2.py \
  --config configs/stage2_grpo.yaml \
  --base_config configs/base.yaml \
  --stage1_checkpoint checkpoints/stage1/best_model.pt
```

### 4. 生成视频

```bash
python scripts/inference.py \
  --config configs/inference.yaml \
  --audio input.wav \
  --output output.mp4 \
  --reference face.jpg \
  --prompt "专业新闻主播正在播报"
```

## 训练

### 配置说明

所有训练参数通过 YAML 配置文件控制：

| 配置文件 | 用途 | 关键参数 |
|----------|------|----------|
| `base.yaml` | 共享设置 | 模型路径、数据目录 |
| `stage1_whisper_sync.yaml` | 同步校准 | 适配器维度、损失权重 |
| `stage2_grpo.yaml` | 动作微调 | LoRA 秩、GRPO 参数 |

### 第一阶段：同步校准

冻结基座模型和 Whisper，仅训练适配器网络：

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

**预期效果：**
- 训练时间：8x A100 约 40 小时
- 损失收敛：总损失约 0.15
- 口型同步准确率：>90%

### 第二阶段：动作自然度优化

使用奖励模型通过 GRPO 微调 DiT：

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

**预期效果：**
- 训练时间：8x A100 约 40 小时
- 平均奖励提升：+35%
- 动作自然度：媲美 LongCat 1.5

## 推理

### 基础用法

```python
from src.inference.pipeline import AvatarGenerationPipeline

# 初始化管线（支持任意已注册模型）
pipeline = AvatarGenerationPipeline(
    config_path="configs/inference.yaml",
    device="cuda"
)

# 基于音频条件生成视频
video = pipeline.generate(
    audio_input="speech.wav",          # 用于条件的音频
    reference_image=reference_image,    # 可选：视觉参考图
    text_prompt="场景描述",             # 可选：文本引导
    num_frames=121,
    fps=24
)

# 保存
pipeline.save_video(video, "output.mp4", fps=24)
```

### 视频续写

长视频分段生成，避免身份漂移：

```python
# 分段生成
segment1 = pipeline.generate(audio_segment1)
segment2 = pipeline.video_continuation(
    segment1,
    audio_segment2,
    overlap_frames=5
)
```

### 量化推理

低显存 GPU 优化：

```python
from src.inference.quantizer import ModelQuantizer

# 根据你的 GPU 获取最优配置
config = ModelQuantizer.get_optimal_config(gpu_memory_gb=12)

# 应用 FP8 量化
quantizer = ModelQuantizer(model)
model = quantizer.quantize_fp8(model)
```

## ComfyUI

### 安装

1. 将 `src/comfyui/nodes` 复制到你的 ComfyUI 自定义节点目录
2. 重启 ComfyUI

### 可用节点

| 节点 | 输入 | 输出 | 说明 |
|------|------|------|------|
| `WhisperSyncNode` | 音频文件 | 特征、分数 | 提取音频特征 |
| `VideoGenNode` | 特征、配置 | 视频、预览 | 基于音频条件生成视频 |
| `UpscalerNode` | 视频、缩放系数 | 视频 | 超分辨率/插帧 |

### 示例工作流

```
[音频文件] ──▶ [WhisperSyncNode] ──▶ [VideoGenNode] ──▶ [UpscalerNode] ──▶ [视频输出]
                                                  │
[参考图像] ────────────────────────────────────────┤
                                                  │
[配置/检查点] ─────────────────────────────────────┘
```

## 项目结构

```
video-gen-enhancer/
├── configs/                 # 配置文件（YAML 驱动，模型无关）
│   ├── base.yaml
│   ├── generic_template.yaml   # 任意模型的通用模板
│   ├── stage1_whisper_sync.yaml
│   ├── stage2_grpo.yaml
│   └── inference.yaml
├── src/                     # 源代码
│   ├── core/                # 抽象基类与注册中心（新增）
│   │   ├── base.py          # 6 个抽象基类
│   │   ├── registry.py      # 插件注册系统
│   │   ├── config.py        # FrameworkConfig & ModelCard
│   │   ├── trainer_base.py  # GenericTrainer（5 种阶段类型）
│   │   └── pipeline_base.py # GenericInferencePipeline
│   ├── plugins/             # 模型插件（可扩展）
│   │   ├── ltx_plugin.py
│   │   ├── longcat_plugin.py
│   │   └── cogvideo_plugin.py
│   ├── audio_encoder/       # 音频编码器（Whisper，可扩展）
│   ├── models/              # DiT 适配器、FiLM、损失函数
│   ├── training/            # 第一/二阶段训练器
│   ├── inference/           # 管线、量化、超分
│   └── comfyui/             # ComfyUI 节点
├── scripts/                 # 训练与推理脚本
│   ├── train_generic.py     # 通用训练脚本
│   └── inference_generic.py # 通用推理脚本
├── docs/                    # 文档
├── requirements.txt         # 依赖
└── setup.py                # 包安装
```

## 性能

### 训练（8x A100）

| 阶段 | 轮数 | 时间 | 显存 |
|------|------|------|------|
| 第一阶段 | 20 | ~40h | ~40GB |
| 第二阶段 | 10 | ~40h | ~48GB |

### 推理

| 分辨率 | GPU | 步数 | 时间 | 显存 |
|--------|-----|------|------|------|
| 1080p | A100 | 8 | ~60s | 24GB |
| 1080p | RTX 4090 | 8 | ~90s | 20GB |
| 1080p + FP8 | RTX 3090 | 8 | ~80s | 12GB |
| 4K + 超分 | A100 | 8 | ~120s | 32GB |

## 架构

详细架构文档请参阅 [docs/architecture.md](docs/architecture.md)。

核心组件：
- **WhisperAudioEncoder**：冻结特征提取
- **WhisperAdapter**：可训练的音频到 DiT 映射
- **FiLMLayer**：特征级线性调制
- **DiTAdapter**：带音频注入的 DiT 包装器
- **RewardModel**：多维质量评估
- **Stage2GRPOTrainer**：策略优化

## 贡献

欢迎贡献！以下领域特别需要：

- 更多音频编码器（Wav2Vec2、HuBERT）
- 新的奖励维度
- 改进的超分网络
- 更多 ComfyUI 节点
- 文档改进

详情请阅读 [贡献指南](CONTRIBUTING.md)。

## 许可

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。

## 致谢

- [LongCat-Video-Avatar 1.5](https://github.com/meituan/LongCat-Video-Avatar) by 美团
- [LTX-Video 2.3](https://github.com/Lightricks/LTX-Video) by Lightricks
- [OpenAI Whisper](https://github.com/openai/whisper) 音频编码
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 工作流集成

## 引用

```bibtex
@software{video_gen_enhancer,
  title = {VideoGen Enhancer: Universal Plugin-Based Video Generation Enhancement},
  author = {XTB-888},
  year = {2026},
  url = {https://github.com/XTB-888/video-gen-enhancer}
}
```

## 路线图

- [ ] 更多内置模型插件（Wan、HunyuanVideo 等）
- [ ] 实时推理优化
- [ ] 多条件支持（音频 + 姿态 + 文本）
- [ ] 情绪与风格控制界面
- [ ] 移动端部署（CoreML/ONNX）
- [ ] Web UI 交互界面
- [ ] 分布式训练支持

## 支持

- 📖 [文档](docs/)
- 🐛 [问题追踪](../../issues)
- 💬 [讨论区](../../discussions)

---

<p align="center">
  用 ❤️ 构建 — VideoGen Enhancer 团队
</p>
