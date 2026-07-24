import { useState, useCallback } from 'react';
import {
  Upload,
  Sparkles,
  MonitorPlay,
  Clock,
  SlidersHorizontal,
} from 'lucide-react';
import { cn } from '../lib/utils';
import StatusBadge from '../components/StatusBadge';

interface InferenceTask {
  id: string;
  model: string;
  status: 'running' | 'completed' | 'failed' | 'pending';
  steps: number;
  cfgScale: number;
  outputFrames: number;
  createdAt: string;
}

const recentTasks: InferenceTask[] = [
  {
    id: '1',
    model: 'LTX 2.3',
    status: 'running',
    steps: 30,
    cfgScale: 4.5,
    outputFrames: 120,
    createdAt: '2024-01-15 14:30',
  },
  {
    id: '2',
    model: 'LongCat 1.5',
    status: 'completed',
    steps: 25,
    cfgScale: 3.0,
    outputFrames: 90,
    createdAt: '2024-01-15 13:15',
  },
  {
    id: '3',
    model: 'CogVideo 5B',
    status: 'completed',
    steps: 40,
    cfgScale: 5.0,
    outputFrames: 150,
    createdAt: '2024-01-15 11:20',
  },
  {
    id: '4',
    model: 'LTX 2.3',
    status: 'failed',
    steps: 50,
    cfgScale: 7.0,
    outputFrames: 200,
    createdAt: '2024-01-15 09:45',
  },
];

export default function Inference() {
  const [isDragging, setIsDragging] = useState(false);
  const [audioFile, setAudioFile] = useState<string | null>(null);
  const [model, setModel] = useState('ltx-2.3');
  const [steps, setSteps] = useState(25);
  const [cfgScale, setCfgScale] = useState(4.5);
  const [outputFrames, setOutputFrames] = useState(120);
  const [frameRate, setFrameRate] = useState(24);
  const [quantization, setQuantization] = useState('none');
  const [spatialSR, setSpatialSR] = useState(false);
  const [temporalSR, setTemporalSR] = useState(false);
  const [vaeSlicing, setVaeSlicing] = useState(false);
  const [blockSwap, setBlockSwap] = useState(false);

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
    const file = e.dataTransfer.files[0];
    if (file) {
      setAudioFile(file.name);
    }
  }, []);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-foreground">推理生成</h1>
        <p className="mt-1 text-sm text-muted">配置参数并启动视频生成任务</p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        {/* Left Column: Config */}
        <div className="space-y-6 xl:col-span-2">
          {/* Audio Upload */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">
              音频上传
            </h2>
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={cn(
                'flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 transition-colors',
                isDragging
                  ? 'border-accent bg-accent/5'
                  : audioFile
                    ? 'border-success/30 bg-success/5'
                    : 'border-dark-border hover:border-muted'
              )}
            >
              <Upload
                className={cn(
                  'h-10 w-10',
                  audioFile ? 'text-success' : 'text-muted'
                )}
              />
              <p className="mt-3 text-sm font-medium text-foreground">
                {audioFile ?? '拖拽音频文件到此处，或点击上传'}
              </p>
              <p className="mt-1 text-xs text-muted">
                支持 WAV, MP3, FLAC 格式
              </p>
              {audioFile && (
                <p className="mt-2 text-sm text-success">{audioFile}</p>
              )}
            </div>
          </section>

          {/* Model & Params */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">
              模型与参数
            </h2>
            <div className="space-y-5">
              <div>
                <label className="mb-1.5 block text-sm text-muted">模型</label>
                <select
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="ltx-2.3">LTX 2.3 (22B)</option>
                  <option value="longcat-1.5">LongCat 1.5 (13.6B)</option>
                  <option value="cogvideo-5b">CogVideo 5B</option>
                </select>
              </div>

              {/* Sliders */}
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <label className="text-sm text-muted">推理步数</label>
                    <span className="text-sm font-mono text-accent">{steps}</span>
                  </div>
                  <input
                    type="range"
                    min={10}
                    max={50}
                    value={steps}
                    onChange={(e) => setSteps(Number(e.target.value))}
                    className="w-full accent-accent"
                  />
                  <div className="flex justify-between text-xs text-muted">
                    <span>10</span>
                    <span>50</span>
                  </div>
                </div>
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <label className="text-sm text-muted">CFG Scale</label>
                    <span className="text-sm font-mono text-accent">
                      {cfgScale.toFixed(1)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={10}
                    step={0.5}
                    value={cfgScale}
                    onChange={(e) => setCfgScale(Number(e.target.value))}
                    className="w-full accent-accent"
                  />
                  <div className="flex justify-between text-xs text-muted">
                    <span>1</span>
                    <span>10</span>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-sm text-muted">
                    输出帧数
                  </label>
                  <input
                    type="number"
                    value={outputFrames}
                    onChange={(e) => setOutputFrames(Number(e.target.value))}
                    className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                  />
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

          {/* Optimization */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 flex items-center gap-2 text-base font-semibold text-foreground">
              <SlidersHorizontal className="h-4 w-4" />
              优化选项
            </h2>
            <div className="space-y-4">
              <div>
                <label className="mb-1.5 block text-sm text-muted">量化</label>
                <select
                  value={quantization}
                  onChange={(e) => setQuantization(e.target.value)}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                >
                  <option value="none">None</option>
                  <option value="fp8">FP8</option>
                  <option value="gguf">GGUF</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-3">
                <ToggleOption
                  label="空间超分"
                  enabled={spatialSR}
                  onToggle={() => setSpatialSR(!spatialSR)}
                />
                <ToggleOption
                  label="时序超分"
                  enabled={temporalSR}
                  onToggle={() => setTemporalSR(!temporalSR)}
                />
                <ToggleOption
                  label="VAE Slicing"
                  enabled={vaeSlicing}
                  onToggle={() => setVaeSlicing(!vaeSlicing)}
                />
              </div>
              <ToggleOption
                label="Block Swap"
                enabled={blockSwap}
                onToggle={() => setBlockSwap(!blockSwap)}
              />
            </div>
          </section>

          {/* Generate Button */}
          <button className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-accent py-3 text-sm font-medium text-white transition-colors hover:bg-accent/90 xl:w-auto xl:px-8">
            <Sparkles className="h-4 w-4" />
            开始生成
          </button>
        </div>

        {/* Right Column: Preview & Recent */}
        <div className="space-y-6">
          {/* Output Preview */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">
              输出预览
            </h2>
            <div className="flex aspect-video items-center justify-center rounded-lg border-2 border-dashed border-dark-border bg-dark-bg-secondary">
              <div className="text-center">
                <MonitorPlay className="mx-auto h-10 w-10 text-muted" />
                <p className="mt-2 text-sm text-muted">等待生成...</p>
              </div>
            </div>
          </section>

          {/* Recent Tasks */}
          <section className="rounded-xl border border-dark-border bg-dark-card">
            <div className="border-b border-dark-border px-5 py-4">
              <h2 className="text-base font-semibold text-foreground">
                最近推理任务
              </h2>
            </div>
            <div className="divide-y divide-dark-border">
              {recentTasks.map((task) => (
                <div key={task.id} className="px-5 py-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-foreground">
                      {task.model}
                    </span>
                    <StatusBadge status={task.status} />
                  </div>
                  <div className="mt-1.5 flex items-center gap-3 text-xs text-muted">
                    <span className="flex items-center gap-1">
                      <Sparkles className="h-3 w-3" />
                      {task.steps} 步
                    </span>
                    <span>CFG {task.cfgScale}</span>
                    <span>{task.outputFrames} 帧</span>
                  </div>
                  <div className="mt-1 flex items-center gap-1 text-xs text-muted">
                    <Clock className="h-3 w-3" />
                    {task.createdAt}
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

function ToggleOption({
  label,
  enabled,
  onToggle,
}: {
  label: string;
  enabled: boolean;
  onToggle: () => void;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-3 rounded-lg border border-dark-border bg-dark-bg-secondary p-3 transition-colors hover:border-muted">
      <div
        className={cn(
          'relative h-5 w-9 flex-shrink-0 rounded-full transition-colors',
          enabled ? 'bg-accent' : 'bg-dark-border'
        )}
        onClick={onToggle}
      >
        <div
          className={cn(
            'absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform',
            enabled ? 'left-[18px]' : 'left-0.5'
          )}
        />
      </div>
      <span className="text-sm text-foreground">{label}</span>
    </label>
  );
}
