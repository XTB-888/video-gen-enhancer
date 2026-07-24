import { useState, useCallback } from 'react';
import { Upload, Cpu, CheckCircle2 } from 'lucide-react';
import { cn } from '../lib/utils';

interface ModelCard {
  id: string;
  name: string;
  parameters: string;
  description: string;
  status: 'loaded' | 'available' | 'downloading';
}

interface ConditionModule {
  id: string;
  name: string;
  description: string;
  mechanism: string;
}

interface RewardModelCard {
  id: string;
  name: string;
  type: string;
  description: string;
  accuracy: string;
}

const models: ModelCard[] = [
  {
    id: 'ltx-2.3',
    name: 'LTX 2.3',
    parameters: '22B',
    description: '大规模文本到视频生成模型，支持长视频序列生成，多模态条件输入',
    status: 'loaded',
  },
  {
    id: 'longcat-1.5',
    name: 'LongCat 1.5',
    parameters: '13.6B',
    description: '长上下文视频生成模型，优化时序一致性和长序列建模',
    status: 'available',
  },
  {
    id: 'cogvideo-5b',
    name: 'CogVideo 5B',
    parameters: '5B',
    description: '高效轻量视频生成模型，支持快速推理，适合部署场景',
    status: 'available',
  },
];

const conditionModules: ConditionModule[] = [
  {
    id: 'film',
    name: 'FiLM',
    description:
      '特征级线性调制，通过仿射变换将条件特征注入到目标层',
    mechanism: '仿射变换 (gamma * x + beta)',
  },
  {
    id: 'cross-attention',
    name: 'Cross-Attention',
    description:
      '交叉注意力机制，通过注意力权重动态融合条件信息',
    mechanism: 'Q-K-V 注意力',
  },
  {
    id: 'adain',
    name: 'AdaIN',
    description:
      '自适应实例归一化，对齐条件特征的统计量到目标特征',
    mechanism: '自适应归一化',
  },
];

const rewardModels: RewardModelCard[] = [
  {
    id: 'rm-v1',
    name: 'Reward Model v1',
    type: '视频质量评估',
    description: '基于人类偏好训练的视频质量评估模型',
    accuracy: '92.3%',
  },
  {
    id: 'rm-v2',
    name: 'Reward Model v2',
    type: '多维度评估',
    description: '支持视觉质量、时序一致性、音频同步多维度评估',
    accuracy: '94.7%',
  },
];

const modelStatusConfig: Record<ModelCard['status'], { label: string; className: string; dotClass: string }> = {
  loaded: {
    label: '已加载',
    className: 'bg-success/10 text-success border-success/20',
    dotClass: 'bg-success',
  },
  available: {
    label: '可用',
    className: 'bg-info/10 text-info border-info/20',
    dotClass: 'bg-info',
  },
  downloading: {
    label: '下载中',
    className: 'bg-warning/10 text-warning border-warning/20',
    dotClass: 'bg-warning animate-pulse',
  },
};

export default function Models() {
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback(() => {
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-foreground">模型与插件</h1>
        <p className="mt-1 text-sm text-muted">管理生成模型、条件模块和插件</p>
      </div>

      {/* Models Grid */}
      <section>
        <h2 className="mb-4 text-base font-semibold text-foreground">生成模型</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {models.map((model) => {
            const statusConf = modelStatusConfig[model.status];
            return (
              <div
                key={model.id}
                className="rounded-xl border border-dark-border bg-dark-card p-5 transition-colors hover:border-dark-border/80"
              >
                <div className="flex items-start justify-between">
                  <div className="flex items-center gap-2">
                    <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent/10">
                      <Cpu className="h-4 w-4 text-accent" />
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold text-foreground">
                        {model.name}
                      </h3>
                      <p className="text-xs text-muted">{model.parameters} 参数</p>
                    </div>
                  </div>
                  <span
                    className={cn(
                      'inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium',
                      statusConf.className
                    )}
                  >
                    <span className={cn('h-1.5 w-1.5 rounded-full', statusConf.dotClass)} />
                    {statusConf.label}
                  </span>
                </div>
                <p className="mt-3 text-sm text-muted">{model.description}</p>
                <div className="mt-4 flex gap-2">
                  <button className="flex-1 rounded-lg border border-dark-border px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-dark-bg-secondary">
                    详情
                  </button>
                  <button
                    className={cn(
                      'flex-1 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors',
                      model.status === 'loaded'
                        ? 'bg-dark-bg-secondary text-muted'
                        : 'bg-accent/10 text-accent hover:bg-accent/20'
                    )}
                    disabled={model.status === 'loaded'}
                  >
                    {model.status === 'loaded' ? '当前使用' : '加载'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Condition Modules */}
      <section>
        <h2 className="mb-4 text-base font-semibold text-foreground">
          条件注入模块
        </h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {conditionModules.map((mod) => (
            <div
              key={mod.id}
              className="rounded-xl border border-dark-border bg-dark-card p-5 transition-colors hover:border-dark-border/80"
            >
              <div className="flex items-center gap-2">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-info/10">
                  <CheckCircle2 className="h-4 w-4 text-info" />
                </div>
                <h3 className="text-sm font-semibold text-foreground">
                  {mod.name}
                </h3>
              </div>
              <p className="mt-3 text-sm text-muted">{mod.description}</p>
              <div className="mt-3 rounded-lg bg-dark-bg-secondary px-3 py-2">
                <p className="text-xs font-mono text-accent">{mod.mechanism}</p>
              </div>
              <button className="mt-4 w-full rounded-lg border border-dark-border px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-dark-bg-secondary">
                查看配置
              </button>
            </div>
          ))}
        </div>
      </section>

      {/* Reward Models */}
      <section>
        <h2 className="mb-4 text-base font-semibold text-foreground">奖励模型</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {rewardModels.map((rm) => (
            <div
              key={rm.id}
              className="rounded-xl border border-dark-border bg-dark-card p-5 transition-colors hover:border-dark-border/80"
            >
              <div className="flex items-start justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-foreground">
                    {rm.name}
                  </h3>
                  <p className="text-xs text-muted">{rm.type}</p>
                </div>
                <div className="rounded-full bg-success/10 px-2.5 py-0.5 text-xs font-medium text-success">
                  {rm.accuracy}
                </div>
              </div>
              <p className="mt-3 text-sm text-muted">{rm.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Plugin Upload */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <h2 className="mb-4 text-base font-semibold text-foreground">插件上传</h2>
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={cn(
            'flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-10 transition-colors',
            isDragging
              ? 'border-accent bg-accent/5'
              : 'border-dark-border hover:border-muted'
          )}
        >
          <Upload className="h-10 w-10 text-muted" />
          <p className="mt-3 text-sm font-medium text-foreground">
            拖拽插件文件到此处，或点击上传
          </p>
          <p className="mt-1 text-xs text-muted">支持 .whl, .zip 格式</p>
        </div>
      </section>
    </div>
  );
}
