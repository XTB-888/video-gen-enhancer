import { useNavigate } from 'react-router-dom';
import { Cpu, PlayCircle, CheckCircle2, HardDrive } from 'lucide-react';
import MetricCard from '../components/MetricCard';
import StatusBadge from '../components/StatusBadge';
import { cn } from '../lib/utils';

const metrics = [
  {
    label: 'GPU利用率',
    value: '87%',
    icon: Cpu,
    trend: { value: 2.3, isPositive: true },
  },
  {
    label: '运行任务',
    value: '3',
    icon: PlayCircle,
  },
  {
    label: '已完成',
    value: '12',
    icon: CheckCircle2,
  },
  {
    label: '磁盘剩余',
    value: '256GB',
    icon: HardDrive,
    trend: { value: 5.1, isPositive: false },
  },
];

const recentTasks = [
  {
    id: '1',
    name: 'LTX-2.3-GRPO-训练',
    type: '训练',
    status: 'running' as const,
    progress: 67,
    gpu: 'GPU 0,1',
    duration: '2h 34m',
  },
  {
    id: '2',
    name: 'LongCat-SFT-微调',
    type: '训练',
    status: 'running' as const,
    progress: 34,
    gpu: 'GPU 2',
    duration: '1h 12m',
  },
  {
    id: '3',
    name: '音频驱动推理-001',
    type: '推理',
    status: 'running' as const,
    progress: 82,
    gpu: 'GPU 3',
    duration: '0h 45m',
  },
  {
    id: '4',
    name: 'CogVideo-DPO-对齐',
    type: '训练',
    status: 'pending' as const,
    progress: 0,
    gpu: '--',
    duration: '--',
  },
  {
    id: '5',
    name: 'LTX-2.3-Sync-预训练',
    type: '训练',
    status: 'completed' as const,
    progress: 100,
    gpu: 'GPU 0,1',
    duration: '8h 21m',
  },
  {
    id: '6',
    name: '测试推理-快速验证',
    type: '推理',
    status: 'failed' as const,
    progress: 45,
    gpu: 'GPU 0',
    duration: '0h 15m',
  },
];

export default function Dashboard() {
  const navigate = useNavigate();

  return (
    <div className="space-y-6">
      {/* Page Title */}
      <div>
        <h1 className="text-2xl font-bold text-foreground">仪表盘</h1>
        <p className="mt-1 text-sm text-muted">VideoGen Enhancer 训练与推理管理平台</p>
      </div>

      {/* Metric Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {metrics.map((metric) => (
          <MetricCard key={metric.label} {...metric} />
        ))}
      </div>

      {/* Quick Actions */}
      <div className="flex gap-3">
        <button
          onClick={() => navigate('/training')}
          className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-accent/90"
        >
          <PlayCircle className="h-4 w-4" />
          新建训练
        </button>
        <button
          onClick={() => navigate('/inference')}
          className="inline-flex items-center gap-2 rounded-lg border border-dark-border bg-dark-card px-4 py-2.5 text-sm font-medium text-foreground transition-colors hover:bg-dark-bg-secondary"
        >
          <PlayCircle className="h-4 w-4" />
          新建推理
        </button>
      </div>

      {/* Recent Tasks */}
      <div className="rounded-xl border border-dark-border bg-dark-card">
        <div className="flex items-center justify-between border-b border-dark-border px-5 py-4">
          <h2 className="text-base font-semibold text-foreground">最近任务</h2>
          <button className="text-sm text-accent hover:text-accent/80">
            查看全部
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-dark-border text-left text-xs font-medium uppercase tracking-wider text-muted">
                <th className="px-5 py-3">任务名</th>
                <th className="px-5 py-3">类型</th>
                <th className="px-5 py-3">状态</th>
                <th className="px-5 py-3">进度</th>
                <th className="px-5 py-3">GPU</th>
                <th className="px-5 py-3">耗时</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-dark-border">
              {recentTasks.map((task) => (
                <tr
                  key={task.id}
                  className="transition-colors hover:bg-dark-bg-secondary"
                >
                  <td className="px-5 py-3.5 text-sm font-medium text-foreground">
                    {task.name}
                  </td>
                  <td className="px-5 py-3.5 text-sm text-muted">{task.type}</td>
                  <td className="px-5 py-3.5">
                    <StatusBadge status={task.status} />
                  </td>
                  <td className="px-5 py-3.5">
                    <div className="flex items-center gap-2">
                      <div className="h-2 w-24 overflow-hidden rounded-full bg-dark-border">
                        <div
                          className={cn(
                            'h-full rounded-full transition-all',
                            task.status === 'failed'
                              ? 'bg-error'
                              : task.progress === 100
                                ? 'bg-success'
                                : 'bg-accent'
                          )}
                          style={{ width: `${task.progress}%` }}
                        />
                      </div>
                      <span className="text-xs text-muted">
                        {task.progress}%
                      </span>
                    </div>
                  </td>
                  <td className="px-5 py-3.5 text-sm font-mono text-muted">
                    {task.gpu}
                  </td>
                  <td className="px-5 py-3.5 text-sm text-muted">
                    {task.duration}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
