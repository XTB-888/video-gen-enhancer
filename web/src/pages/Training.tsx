import { useState, useEffect, useCallback, useRef } from 'react';
import {
  Play,
  Square,
  Terminal,
  Loader2,
  AlertCircle,
  CheckCircle2,
  Clock,
  Cpu,
  RefreshCw,
} from 'lucide-react';
import { cn } from '../lib/utils';

// ---------- Types ----------

interface ModelItem {
  id: string;
  name: string;
}

interface TrainingTask {
  id: string;
  model: string;
  model_id: string;
  status: 'pending' | 'downloading' | 'running' | 'paused' | 'completed' | 'failed';
  progress: number;
  created_at: string;
  epochs: number;
  learning_rate: number;
  batch_size: number;
  stages: string[];
}

interface TrainingFormData {
  model_id: string;
  data_path: string;
  epochs: number;
  learning_rate: number;
  batch_size: number;
  stages: string[];
}

const STAGE_OPTIONS = [
  { value: 'sync', label: '同步预训练' },
  { value: 'grpo', label: 'GRPO 强化学习' },
  { value: 'distill', label: '蒸馏' },
  { value: 'sft', label: '监督微调' },
  { value: 'dpo', label: 'DPO 偏好优化' },
];

const statusConfig: Record<string, { label: string; color: string; bg: string; border: string; dot: string }> = {
  pending: { label: '等待中', color: 'text-[#9ca3af]', bg: 'bg-[rgba(156,163,175,0.1)]', border: 'border-[rgba(156,163,175,0.2)]', dot: 'bg-[#9ca3af]' },
  downloading: { label: '下载中', color: 'text-[#eab308]', bg: 'bg-[rgba(234,179,8,0.1)]', border: 'border-[rgba(234,179,8,0.2)]', dot: 'bg-[#eab308] animate-pulse' },
  running: { label: '运行中', color: 'text-[#10b981]', bg: 'bg-[rgba(16,185,129,0.1)]', border: 'border-[rgba(16,185,129,0.2)]', dot: 'bg-[#10b981] animate-pulse' },
  paused: { label: '已暂停', color: 'text-[#3b82f6]', bg: 'bg-[rgba(59,130,246,0.1)]', border: 'border-[rgba(59,130,246,0.2)]', dot: 'bg-[#3b82f6]' },
  completed: { label: '已完成', color: 'text-[#22c55e]', bg: 'bg-[rgba(34,197,94,0.1)]', border: 'border-[rgba(34,197,94,0.2)]', dot: 'bg-[#22c55e]' },
  failed: { label: '失败', color: 'text-[#ef4444]', bg: 'bg-[rgba(239,68,68,0.1)]', border: 'border-[rgba(239,68,68,0.2)]', dot: 'bg-[#ef4444]' },
};

function StatusBadge({ status }: { status: string }) {
  const cfg = statusConfig[status] || statusConfig.pending;
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${cfg.bg} ${cfg.color} ${cfg.border}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${cfg.dot}`} />
      {cfg.label}
    </span>
  );
}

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

// ---------- Main Page ----------

export default function Training() {
  const [activeTab, setActiveTab] = useState<'config' | 'monitor'>('config');

  // Form state
  const [models, setModels] = useState<ModelItem[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [form, setForm] = useState<TrainingFormData>({
    model_id: '',
    data_path: '/data/training',
    epochs: 10,
    learning_rate: 0.0001,
    batch_size: 4,
    stages: ['sync'],
  });
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState('');

  // Monitor state
  const [tasks, setTasks] = useState<TrainingTask[]>([]);
  const [tasksLoading, setTasksLoading] = useState(false);
  const [tasksError, setTasksError] = useState('');
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [logs, setLogs] = useState<string>('');
  const logsRef = useRef<HTMLTextAreaElement>(null);

  // Fetch models for dropdown
  const fetchModels = useCallback(async () => {
    setModelsLoading(true);
    try {
      const res = await fetch('/api/models');
      if (!res.ok) throw new Error('获取模型列表失败');
      const data = await res.json();
      const list = Array.isArray(data) ? data : data.models || [];
      setModels(list);
      if (list.length > 0 && !form.model_id) {
        setForm((f) => ({ ...f, model_id: list[0].id }));
      }
    } catch (e: any) {
      setFormError(e.message);
    } finally {
      setModelsLoading(false);
    }
  }, [form.model_id]);

  // Fetch training tasks
  const fetchTasks = useCallback(async () => {
    setTasksLoading(true);
    try {
      const res = await fetch('/api/trainings');
      if (!res.ok) throw new Error('获取训练任务失败');
      const data = await res.json();
      const list = Array.isArray(data) ? data : data.trainings || [];
      setTasks(list);
      setTasksError('');
      // Auto-select first running task if none selected
      if (!selectedTaskId && list.length > 0) {
        const running = list.find((t: TrainingTask) => t.status === 'running');
        setSelectedTaskId(running ? running.id : list[0].id);
      }
    } catch (e: any) {
      setTasksError(e.message);
    } finally {
      setTasksLoading(false);
    }
  }, [selectedTaskId]);

  // Fetch logs for selected task
  const fetchLogs = useCallback(async () => {
    if (!selectedTaskId) return;
    try {
      const res = await fetch(`/api/trainings/${selectedTaskId}/logs`);
      if (!res.ok) return;
      const data = await res.json();
      const text = typeof data === 'string' ? data : data.logs || '';
      setLogs(text);
      // Auto-scroll
      if (logsRef.current) {
        logsRef.current.scrollTop = logsRef.current.scrollHeight;
      }
    } catch {
      // silently ignore log fetch errors
    }
  }, [selectedTaskId]);

  // Initial loads and polling
  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  useEffect(() => {
    if (activeTab === 'monitor') {
      fetchTasks();
      const interval = setInterval(fetchTasks, 3000);
      return () => clearInterval(interval);
    }
  }, [activeTab, fetchTasks]);

  useEffect(() => {
    if (activeTab === 'monitor' && selectedTaskId) {
      fetchLogs();
      const interval = setInterval(fetchLogs, 2000);
      return () => clearInterval(interval);
    }
  }, [activeTab, selectedTaskId, fetchLogs]);

  const handleStageToggle = (stage: string) => {
    setForm((prev) => {
      const stages = prev.stages.includes(stage)
        ? prev.stages.filter((s) => s !== stage)
        : [...prev.stages, stage];
      return { ...prev, stages };
    });
  };

  const handleSubmit = async () => {
    if (!form.model_id) {
      setFormError('请选择模型');
      return;
    }
    if (!form.data_path.trim()) {
      setFormError('请输入数据路径');
      return;
    }
    if (form.stages.length === 0) {
      setFormError('请至少选择一个训练阶段');
      return;
    }
    setFormError('');
    setSubmitting(true);
    try {
      const res = await fetch('/api/trainings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `创建失败: ${res.status}`);
      }
      setActiveTab('monitor');
      fetchTasks();
    } catch (e: any) {
      setFormError(e.message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleStop = async (id: string) => {
    try {
      const res = await fetch(`/api/trainings/${id}/stop`, { method: 'POST' });
      if (!res.ok) throw new Error('停止失败');
      fetchTasks();
    } catch (e: any) {
      alert(e.message);
    }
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
          <TabButton active={activeTab === 'config'} onClick={() => setActiveTab('config')}>
            训练配置
          </TabButton>
          <TabButton active={activeTab === 'monitor'} onClick={() => setActiveTab('monitor')}>
            训练监控
          </TabButton>
        </div>
      </div>

      {/* Tab 1: Config */}
      {activeTab === 'config' && (
        <div className="space-y-6">
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">训练参数</h2>
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-sm text-muted">模型</label>
                <select
                  value={form.model_id}
                  onChange={(e) => setForm({ ...form, model_id: e.target.value })}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                  disabled={modelsLoading}
                >
                  <option value="">{modelsLoading ? '加载中...' : '请选择模型'}</option>
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">数据路径</label>
                <input
                  type="text"
                  value={form.data_path}
                  onChange={(e) => setForm({ ...form, data_path: e.target.value })}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm font-mono text-foreground outline-none focus:border-accent"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">Epochs</label>
                <input
                  type="number"
                  min={1}
                  value={form.epochs}
                  onChange={(e) => setForm({ ...form, epochs: Number(e.target.value) })}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">学习率</label>
                <input
                  type="number"
                  step="0.0001"
                  value={form.learning_rate}
                  onChange={(e) => setForm({ ...form, learning_rate: Number(e.target.value) })}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm font-mono text-foreground outline-none focus:border-accent"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-sm text-muted">批次大小</label>
                <input
                  type="number"
                  min={1}
                  value={form.batch_size}
                  onChange={(e) => setForm({ ...form, batch_size: Number(e.target.value) })}
                  className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
                />
              </div>
            </div>

            <div className="mt-5">
              <label className="mb-2 block text-sm text-muted">训练阶段</label>
              <div className="flex flex-wrap gap-3">
                {STAGE_OPTIONS.map((opt) => (
                  <label
                    key={opt.value}
                    className={cn(
                      'flex cursor-pointer items-center gap-2 rounded-lg border px-4 py-2.5 text-sm transition-colors',
                      form.stages.includes(opt.value)
                        ? 'border-accent bg-accent/10 text-accent'
                        : 'border-dark-border bg-dark-bg-secondary text-muted hover:border-muted hover:text-foreground'
                    )}
                  >
                    <input
                      type="checkbox"
                      className="hidden"
                      checked={form.stages.includes(opt.value)}
                      onChange={() => handleStageToggle(opt.value)}
                    />
                    <div
                      className={cn(
                        'flex h-4 w-4 items-center justify-center rounded border transition-colors',
                        form.stages.includes(opt.value)
                          ? 'border-accent bg-accent'
                          : 'border-muted bg-transparent'
                      )}
                    >
                      {form.stages.includes(opt.value) && (
                        <CheckCircle2 size={12} className="text-white" />
                      )}
                    </div>
                    {opt.label}
                  </label>
                ))}
              </div>
            </div>

            {formError && (
              <div className="mt-4 flex items-center gap-2 rounded-lg border border-error/20 bg-error/10 px-3 py-2 text-sm text-error">
                <AlertCircle size={16} />
                {formError}
              </div>
            )}

            <div className="mt-5 flex justify-end">
              <button
                onClick={handleSubmit}
                disabled={submitting}
                className="inline-flex items-center gap-2 rounded-lg bg-accent px-6 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#059669] disabled:opacity-50"
              >
                {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                创建训练任务
              </button>
            </div>
          </section>
        </div>
      )}

      {/* Tab 2: Monitor */}
      {activeTab === 'monitor' && (
        <div className="space-y-6">
          {tasksError && (
            <div className="flex items-center gap-2 rounded-lg border border-error/20 bg-error/10 px-4 py-3 text-sm text-error">
              <AlertCircle size={16} />
              {tasksError}
              <button onClick={fetchTasks} className="ml-auto text-xs underline hover:no-underline">
                重试
              </button>
            </div>
          )}

          {/* Tasks Table */}
          <section className="rounded-xl border border-dark-border bg-dark-card">
            <div className="flex items-center justify-between border-b border-dark-border px-5 py-4">
              <h2 className="text-base font-semibold text-foreground">任务列表</h2>
              <button
                onClick={fetchTasks}
                className="rounded p-1.5 text-muted transition-colors hover:bg-dark-bg-secondary hover:text-foreground"
                title="刷新"
              >
                <RefreshCw size={16} />
              </button>
            </div>
            {tasksLoading && tasks.length === 0 ? (
              <div className="flex items-center justify-center py-12 text-muted">
                <Loader2 size={24} className="mr-2 animate-spin" />
                加载任务列表...
              </div>
            ) : tasks.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-12 text-muted">
                <Cpu size={32} className="mb-2" />
                <p className="text-sm">暂无训练任务</p>
                <button
                  onClick={() => setActiveTab('config')}
                  className="mt-3 text-sm text-accent hover:underline"
                >
                  创建新任务
                </button>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-dark-bg-secondary text-xs uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-5 py-3 font-medium">ID</th>
                      <th className="px-5 py-3 font-medium">模型</th>
                      <th className="px-5 py-3 font-medium">状态</th>
                      <th className="px-5 py-3 font-medium">进度</th>
                      <th className="px-5 py-3 font-medium">阶段</th>
                      <th className="px-5 py-3 font-medium">创建时间</th>
                      <th className="px-5 py-3 font-medium">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-dark-border">
                    {tasks.map((task) => (
                      <tr
                        key={task.id}
                        onClick={() => setSelectedTaskId(task.id)}
                        className={cn(
                          'cursor-pointer transition-colors',
                          selectedTaskId === task.id ? 'bg-accent/5' : 'hover:bg-dark-bg-secondary'
                        )}
                      >
                        <td className="px-5 py-3.5 font-mono text-xs text-accent">
                          {task.id.slice(0, 8)}
                        </td>
                        <td className="px-5 py-3.5 text-foreground">{task.model}</td>
                        <td className="px-5 py-3.5">
                          <StatusBadge status={task.status} />
                        </td>
                        <td className="px-5 py-3.5">
                          <div className="flex items-center gap-2">
                            <div className="h-1.5 w-20 overflow-hidden rounded-full bg-dark-border">
                              <div
                                className={cn(
                                  'h-full rounded-full transition-all',
                                  task.status === 'failed'
                                    ? 'bg-error'
                                    : task.status === 'completed'
                                      ? 'bg-success'
                                      : 'bg-accent'
                                )}
                                style={{ width: `${Math.min(100, Math.max(0, task.progress || 0))}%` }}
                              />
                            </div>
                            <span className="text-xs text-muted">{task.progress || 0}%</span>
                          </div>
                        </td>
                        <td className="px-5 py-3.5">
                          <span className="text-xs text-muted">
                            {task.stages?.join(', ') || '-'}
                          </span>
                        </td>
                        <td className="px-5 py-3.5">
                          <span className="flex items-center gap-1 text-xs text-muted">
                            <Clock size={12} />
                            {task.created_at ? new Date(task.created_at).toLocaleString('zh-CN') : '-'}
                          </span>
                        </td>
                        <td className="px-5 py-3.5">
                          {task.status === 'running' || task.status === 'downloading' || task.status === 'pending' ? (
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                handleStop(task.id);
                              }}
                              className="inline-flex items-center gap-1 rounded-lg border border-error/20 bg-error/10 px-2.5 py-1 text-xs font-medium text-error transition-colors hover:bg-error/20"
                            >
                              <Square size={12} />
                              停止
                            </button>
                          ) : (
                            <span className="text-xs text-muted">-</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Logs Terminal */}
          {selectedTaskId && (
            <section className="rounded-xl border border-dark-border bg-dark-card">
              <div className="flex items-center gap-2 border-b border-dark-border px-5 py-3">
                <Terminal size={16} className="text-accent" />
                <h2 className="text-sm font-semibold text-foreground">训练日志</h2>
                <span className="ml-2 rounded bg-dark-bg-secondary px-2 py-0.5 text-xs font-mono text-muted">
                  {selectedTaskId.slice(0, 8)}
                </span>
              </div>
              <div className="p-4">
                <textarea
                  ref={logsRef}
                  readOnly
                  value={logs || '等待日志输出...'}
                  className="h-64 w-full resize-none rounded-lg border border-dark-border bg-[#0a0a0a] p-3 font-mono text-xs leading-5 text-[#9ca3af] outline-none"
                  spellCheck={false}
                />
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
