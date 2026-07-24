import { useState } from 'react';
import {
  Play,
  Pause,
  Square,
  Plus,
  Trash2,
  Cpu,
  MemoryStick,
  Gauge,
  TrendingDown,
} from 'lucide-react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { cn } from '../lib/utils';

// ---------- Training Config Types ----------

interface TrainingStage {
  id: string;
  type: 'sync' | 'grpo' | 'distill' | 'sft' | 'dpo';
  epochs: number;
  learningRate: number;
}

const stageLabels: Record<TrainingStage['type'], string> = {
  sync: '同步预训练',
  grpo: 'GRPO 强化学习',
  distill: '蒸馏',
  sft: '监督微调',
  dpo: 'DPO 偏好优化',
};

const stageDescriptions: Record<TrainingStage['type'], string> = {
  sync: '音频-视频对齐同步训练',
  grpo: '基于奖励模型的强化学习优化',
  distill: '大模型到小模型的知识蒸馏',
  sft: '高质量数据上的监督微调',
  dpo: '直接偏好优化对齐',
};

// ---------- Mock Loss Data ----------

const lossData = [
  { step: 0, loss: 2.85, val_loss: 2.91 },
  { step: 100, loss: 2.31, val_loss: 2.38 },
  { step: 200, loss: 1.89, val_loss: 1.95 },
  { step: 300, loss: 1.52, val_loss: 1.61 },
  { step: 400, loss: 1.21, val_loss: 1.34 },
  { step: 500, loss: 0.98, val_loss: 1.12 },
  { step: 600, loss: 0.82, val_loss: 0.95 },
  { step: 700, loss: 0.71, val_loss: 0.84 },
  { step: 800, loss: 0.63, val_loss: 0.76 },
  { step: 900, loss: 0.57, val_loss: 0.71 },
];

// ---------- Pipeline Data ----------

const pipelineStages = [
  { name: 'sync', label: '同步预训练', progress: 100 },
  { name: 'grpo', label: 'GRPO 强化', progress: 67 },
  { name: 'distill', label: '蒸馏', progress: 0 },
];

// ---------- Tab Button ----------

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      className={cn(
        'rounded-lg px-4 py-2 text-sm font-medium transition-colors',
        active
          ? 'bg-accent/10 text-accent'
          : 'text-muted hover:bg-dark-card hover:text-foreground'
      )}
    >
      {children}
    </button>
  );
}

// ---------- Stage Card ----------

function StageCard({
  stage,
  onRemove,
}: {
  stage: TrainingStage;
  onRemove: () => void;
}) {
  return (
    <div className="rounded-lg border border-dark-border bg-dark-bg-secondary p-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="h-2 w-2 rounded-full bg-accent" />
          <span className="text-sm font-medium text-foreground">
            {stageLabels[stage.type]}
          </span>
        </div>
        <button
          onClick={onRemove}
          className="rounded p-1 text-muted transition-colors hover:bg-error/10 hover:text-error"
        >
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      </div>
      <p className="mt-1.5 text-xs text-muted">{stageDescriptions[stage.type]}</p>
      <div className="mt-3 grid grid-cols-2 gap-3">
        <div>
          <label className="text-xs text-muted">Epochs</label>
          <input
            type="number"
            value={stage.epochs}
            readOnly
            className="mt-1 w-full rounded border border-dark-border bg-dark-card px-3 py-1.5 text-sm text-foreground"
          />
        </div>
        <div>
          <label className="text-xs text-muted">学习率</label>
          <input
            type="text"
            value={stage.learningRate.toExponential(1)}
            readOnly
            className="mt-1 w-full rounded border border-dark-border bg-dark-card px-3 py-1.5 text-sm font-mono text-foreground"
          />
        </div>
      </div>
    </div>
  );
}

// ---------- Training Page ----------

export default function Training() {
  const [activeTab, setActiveTab] = useState<'config' | 'monitor'>('config');
  const [baseModel, setBaseModel] = useState('ltx-2.3');
  const [audioEncoder, setAudioEncoder] = useState('whisper-large-v3');
  const [conditionModule, setConditionModule] = useState('film');
  const [trainDataPath, setTrainDataPath] = useState('/data/training');
  const [valDataPath, setValDataPath] = useState('/data/validation');
  const [resolution, setResolution] = useState(768);
  const [frameRate, setFrameRate] = useState(24);
  const [gpuCount, setGpuCount] = useState(4);
  const [mixedPrecision, setMixedPrecision] = useState('bf16');
  const [gradientCheckpointing, setGradientCheckpointing] = useState(true);
  const [rewardModel, setRewardModel] = useState('reward-v1');

  const [stages, setStages] = useState<TrainingStage[]>([
    { id: '1', type: 'sync', epochs: 10, learningRate: 1e-4 },
    { id: '2', type: 'grpo', epochs: 5, learningRate: 5e-6 },
    { id: '3', type: 'distill', epochs: 8, learningRate: 1e-5 },
  ]);

  const hasRewardBased = stages.some(
    (s) => s.type === 'grpo' || s.type === 'dpo'
  );

  const addStage = () => {
    const id = Date.now().toString();
    setStages([
      ...stages,
      { id, type: 'sft', epochs: 3, learningRate: 2e-5 },
    ]);
  };

  const removeStage = (id: string) => {
    setStages(stages.filter((s) => s.id !== id));
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-foreground">训练管理</h1>
          <p className="mt-1 text-sm text-muted">配置和监控模型训练任务</p>
        </div>
        <div className="flex gap-2">
          <TabButton
            active={activeTab === 'config'}
            onClick={() => setActiveTab('config')}
          >
            训练配置
          </TabButton>
          <TabButton
            active={activeTab === 'monitor'}
            onClick={() => setActiveTab('monitor')}
          >
            训练监控
          </TabButton>
        </div>
      </div>

      {/* Tab 1: Config */}
      {activeTab === 'config' && (
        <div className="space-y-6">
          {/* Model Config */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">模型配置</h2>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div>
                <label className="mb-1.5 block text-sm text-muted">基础模型</label>
                <select
                  value={baseModel}
                  onChange={(e) => setBaseModel(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="ltx-2.3">LTX 2.3 (22B)</option>
                  <option value="longcat-1.5">LongCat 1.5 (13.6B)</option>
                  <option value="cogvideo-5b">CogVideo 5B</option>
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">音频编码器</label>
                <select
                  value={audioEncoder}
                  onChange={(e) => setAudioEncoder(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="whisper-large-v3">Whisper-Large-v3</option>
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">条件注入模块</label>
                <select
                  value={conditionModule}
                  onChange={(e) => setConditionModule(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="film">FiLM</option>
                  <option value="cross-attention">Cross-Attention</option>
                  <option value="adain">AdaIN</option>
                </select>
              </div>
            </div>
          </section>

          {/* Data Config */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">数据配置</h2>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
              <div className="md:col-span-2">
                <label className="mb-1.5 block text-sm text-muted">训练集路径</label>
                <input
                  type="text"
                  value={trainDataPath}
                  onChange={(e) => setTrainDataPath(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm font-mono text-foreground outline-none focus:border-accent"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">验证集路径</label>
                <input
                  type="text"
                  value={valDataPath}
                  onChange={(e) => setValDataPath(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm font-mono text-foreground outline-none focus:border-accent"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1.5 block text-sm text-muted">分辨率</label>
                  <select
                    value={resolution}
                    onChange={(e) => setResolution(Number(e.target.value))}
                    className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                  >
                    <option value={512}>512</option>
                    <option value={768}>768</option>
                    <option value={1024}>1024</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1.5 block text-sm text-muted">帧率</label>
                  <select
                    value={frameRate}
                    onChange={(e) => setFrameRate(Number(e.target.value))}
                    className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                  >
                    <option value={24}>24 fps</option>
                    <option value={30}>30 fps</option>
                    <option value={60}>60 fps</option>
                  </select>
                </div>
              </div>
            </div>
          </section>

          {/* Training Stages */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-base font-semibold text-foreground">训练阶段</h2>
              <button
                onClick={addStage}
                className="inline-flex items-center gap-1.5 rounded-lg border border-dark-border px-3 py-1.5 text-sm text-muted transition-colors hover:border-accent hover:text-accent"
              >
                <Plus className="h-3.5 w-3.5" />
                添加阶段
              </button>
            </div>
            <div className="space-y-3">
              {stages.map((stage) => (
                <StageCard
                  key={stage.id}
                  stage={stage}
                  onRemove={() => removeStage(stage.id)}
                />
              ))}
            </div>
          </section>

          {/* Reward Model (conditional) */}
          {hasRewardBased && (
            <section className="rounded-xl border border-dark-border bg-dark-card p-5">
              <h2 className="mb-4 text-base font-semibold text-foreground">奖励模型</h2>
              <div className="max-w-xs">
                <label className="mb-1.5 block text-sm text-muted">选择奖励模型</label>
                <select
                  value={rewardModel}
                  onChange={(e) => setRewardModel(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="reward-v1">Reward Model v1</option>
                  <option value="reward-v2">Reward Model v2</option>
                </select>
              </div>
            </section>
          )}

          {/* Hardware */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">硬件配置</h2>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div>
                <label className="mb-1.5 block text-sm text-muted">GPU 数量</label>
                <select
                  value={gpuCount}
                  onChange={(e) => setGpuCount(Number(e.target.value))}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={4}>4</option>
                  <option value={8}>8</option>
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">混合精度</label>
                <select
                  value={mixedPrecision}
                  onChange={(e) => setMixedPrecision(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="fp16">FP16</option>
                  <option value="bf16">BF16</option>
                  <option value="fp32">FP32</option>
                </select>
              </div>
              <div className="flex items-end">
                <label className="flex cursor-pointer items-center gap-3">
                  <div
                    className={cn(
                      'relative h-5 w-9 rounded-full transition-colors',
                      gradientCheckpointing ? 'bg-accent' : 'bg-dark-border'
                    )}
                    onClick={() => setGradientCheckpointing(!gradientCheckpointing)}
                  >
                    <div
                      className={cn(
                        'absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform',
                        gradientCheckpointing ? 'left-[18px]' : 'left-0.5'
                      )}
                    />
                  </div>
                  <span className="text-sm text-foreground">梯度检查点</span>
                </label>
              </div>
            </div>
          </section>

          {/* Submit */}
          <div className="flex justify-end">
            <button className="inline-flex items-center gap-2 rounded-lg bg-accent px-6 py-2.5 text-sm font-medium text-white transition-colors hover:bg-accent/90">
              <Play className="h-4 w-4" />
              创建训练任务
            </button>
          </div>
        </div>
      )}

      {/* Tab 2: Monitor */}
      {activeTab === 'monitor' && (
        <div className="space-y-6">
          {/* Pipeline Progress */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">
              Pipeline 进度
            </h2>
            <div className="flex items-center gap-2">
              {pipelineStages.map((stage, idx) => (
                <div key={stage.name} className="flex items-center gap-2">
                  <div className="flex flex-col items-center gap-1.5">
                    <div
                      className={cn(
                        'flex h-16 w-28 items-center justify-center rounded-lg border text-sm font-medium',
                        stage.progress === 100
                          ? 'border-success/30 bg-success/10 text-success'
                          : stage.progress > 0
                            ? 'border-accent/30 bg-accent/10 text-accent'
                            : 'border-dark-border bg-dark-bg-secondary text-muted'
                      )}
                    >
                      <div className="text-center">
                        <div className="text-xs">{stage.label}</div>
                        <div className="text-lg font-bold">{stage.progress}%</div>
                      </div>
                    </div>
                  </div>
                  {idx < pipelineStages.length - 1 && (
                    <div className="flex items-center text-muted">
                      <svg
                        className="h-5 w-5"
                        fill="none"
                        viewBox="0 0 24 24"
                        stroke="currentColor"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M9 5l7 7-7 7"
                        />
                      </svg>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>

          {/* Control Buttons */}
          <section className="flex gap-3">
            <button className="inline-flex items-center gap-2 rounded-lg bg-warning/10 px-4 py-2 text-sm font-medium text-warning transition-colors hover:bg-warning/20">
              <Pause className="h-4 w-4" />
              暂停
            </button>
            <button className="inline-flex items-center gap-2 rounded-lg bg-accent/10 px-4 py-2 text-sm font-medium text-accent transition-colors hover:bg-accent/20">
              <Play className="h-4 w-4" />
              恢复
            </button>
            <button className="inline-flex items-center gap-2 rounded-lg bg-error/10 px-4 py-2 text-sm font-medium text-error transition-colors hover:bg-error/20">
              <Square className="h-4 w-4" />
              停止
            </button>
          </section>

          {/* Loss Chart */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">
              Loss 曲线
            </h2>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={lossData}>
                  <defs>
                    <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#10b981" stopOpacity={0.3} />
                      <stop offset="100%" stopColor="#10b981" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="valGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#3b82f6" stopOpacity={0.3} />
                      <stop offset="100%" stopColor="#3b82f6" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <XAxis
                    dataKey="step"
                    stroke="#262626"
                    tick={{ fill: '#9ca3af', fontSize: 12 }}
                  />
                  <YAxis
                    stroke="#262626"
                    tick={{ fill: '#9ca3af', fontSize: 12 }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#141414',
                      border: '1px solid #262626',
                      borderRadius: '8px',
                      color: '#f9fafb',
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="loss"
                    stroke="#10b981"
                    fill="url(#lossGrad)"
                    strokeWidth={2}
                  />
                  <Area
                    type="monotone"
                    dataKey="val_loss"
                    stroke="#3b82f6"
                    fill="url(#valGrad)"
                    strokeWidth={2}
                    strokeDasharray="4 4"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <div className="mt-3 flex items-center gap-6 text-xs text-muted">
              <div className="flex items-center gap-2">
                <div className="h-0.5 w-4 bg-accent" />
                <span>训练 Loss</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="h-0.5 w-4 bg-info" />
                <span>验证 Loss</span>
              </div>
            </div>
          </section>

          {/* Live Metric Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-dark-border bg-dark-card p-4">
              <div className="flex items-center gap-2 text-sm text-muted">
                <TrendingDown className="h-4 w-4 text-error" />
                Loss
              </div>
              <p className="mt-2 text-2xl font-bold text-foreground">0.571</p>
              <p className="mt-1 text-xs text-success">-12.3% vs 100 steps ago</p>
            </div>
            <div className="rounded-xl border border-dark-border bg-dark-card p-4">
              <div className="flex items-center gap-2 text-sm text-muted">
                <Gauge className="h-4 w-4 text-info" />
                Learning Rate
              </div>
              <p className="mt-2 text-2xl font-bold font-mono text-foreground">
                5.0e-6
              </p>
              <p className="mt-1 text-xs text-muted">Cosine annealing</p>
            </div>
            <div className="rounded-xl border border-dark-border bg-dark-card p-4">
              <div className="flex items-center gap-2 text-sm text-muted">
                <MemoryStick className="h-4 w-4 text-warning" />
                GPU Memory
              </div>
              <p className="mt-2 text-2xl font-bold text-foreground">38.4 GB</p>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-dark-border">
                <div
                  className="h-full rounded-full bg-warning"
                  style={{ width: '80%' }}
                />
              </div>
            </div>
            <div className="rounded-xl border border-dark-border bg-dark-card p-4">
              <div className="flex items-center gap-2 text-sm text-muted">
                <Cpu className="h-4 w-4 text-accent" />
                Throughput
              </div>
              <p className="mt-2 text-2xl font-bold text-foreground">
                2.4 <span className="text-sm font-normal text-muted">samples/s</span>
              </p>
              <p className="mt-1 text-xs text-accent">+5.2% vs last hour</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
