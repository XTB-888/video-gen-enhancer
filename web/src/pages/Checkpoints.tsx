import { useState } from 'react';
import {
  Search,
  Download,
  Star,
  Trash2,
  Clock,
  HardDrive,
} from 'lucide-react';
import { cn } from '../lib/utils';

interface Checkpoint {
  id: string;
  name: string;
  model: string;
  stage: string;
  epoch: number;
  size: string;
  createdAt: string;
  isDefault: boolean;
}

const checkpoints: Checkpoint[] = [
  {
    id: '1',
    name: 'ltx-2.3-sync-epoch10',
    model: 'LTX 2.3',
    stage: 'sync',
    epoch: 10,
    size: '42.6 GB',
    createdAt: '2024-01-15 08:30',
    isDefault: true,
  },
  {
    id: '2',
    name: 'ltx-2.3-grpo-epoch5',
    model: 'LTX 2.3',
    stage: 'grpo',
    epoch: 5,
    size: '42.6 GB',
    createdAt: '2024-01-15 06:15',
    isDefault: false,
  },
  {
    id: '3',
    name: 'longcat-1.5-sft-epoch3',
    model: 'LongCat 1.5',
    stage: 'sft',
    epoch: 3,
    size: '27.3 GB',
    createdAt: '2024-01-14 22:10',
    isDefault: false,
  },
  {
    id: '4',
    name: 'cogvideo-5b-distill-epoch8',
    model: 'CogVideo 5B',
    stage: 'distill',
    epoch: 8,
    size: '10.2 GB',
    createdAt: '2024-01-14 18:45',
    isDefault: false,
  },
  {
    id: '5',
    name: 'ltx-2.3-dpo-epoch3',
    model: 'LTX 2.3',
    stage: 'dpo',
    epoch: 3,
    size: '42.6 GB',
    createdAt: '2024-01-14 14:20',
    isDefault: false,
  },
];

const stageLabels: Record<string, string> = {
  sync: '同步预训练',
  grpo: 'GRPO',
  distill: '蒸馏',
  sft: 'SFT',
  dpo: 'DPO',
};

export default function Checkpoints() {
  const [search, setSearch] = useState('');

  const filtered = checkpoints.filter(
    (cp) =>
      cp.name.toLowerCase().includes(search.toLowerCase()) ||
      cp.model.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-foreground">检查点管理</h1>
        <p className="mt-1 text-sm text-muted">浏览、下载和管理模型检查点</p>
      </div>

      {/* Search */}
      <div className="relative max-w-md">
        <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="搜索检查点..."
          className="w-full rounded-lg border border-dark-border bg-dark-card py-2.5 pl-10 pr-4 text-sm text-foreground outline-none placeholder:text-muted focus:border-accent"
        />
      </div>

      {/* Table */}
      <div className="rounded-xl border border-dark-border bg-dark-card">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-dark-border text-left text-xs font-medium uppercase tracking-wider text-muted">
                <th className="px-5 py-3">名称</th>
                <th className="px-5 py-3">模型</th>
                <th className="px-5 py-3">阶段</th>
                <th className="px-5 py-3">Epoch</th>
                <th className="px-5 py-3">大小</th>
                <th className="px-5 py-3">时间</th>
                <th className="px-5 py-3">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-dark-border">
              {filtered.map((cp) => (
                <tr
                  key={cp.id}
                  className="transition-colors hover:bg-dark-bg-secondary"
                >
                  <td className="px-5 py-3.5">
                    <div className="flex items-center gap-2">
                      <HardDrive className="h-4 w-4 text-muted" />
                      <span className="text-sm font-medium text-foreground">
                        {cp.name}
                      </span>
                      {cp.isDefault && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-accent/10 px-2 py-0.5 text-xs font-medium text-accent">
                          <Star className="h-3 w-3" />
                          默认
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="px-5 py-3.5 text-sm text-muted">
                    {cp.model}
                  </td>
                  <td className="px-5 py-3.5">
                    <span className="inline-flex rounded-full bg-dark-bg-secondary px-2.5 py-0.5 text-xs font-medium text-foreground">
                      {stageLabels[cp.stage] ?? cp.stage}
                    </span>
                  </td>
                  <td className="px-5 py-3.5 text-sm font-mono text-muted">
                    {cp.epoch}
                  </td>
                  <td className="px-5 py-3.5 text-sm text-muted">{cp.size}</td>
                  <td className="px-5 py-3.5">
                    <span className="flex items-center gap-1 text-sm text-muted">
                      <Clock className="h-3 w-3" />
                      {cp.createdAt}
                    </span>
                  </td>
                  <td className="px-5 py-3.5">
                    <div className="flex items-center gap-1">
                      <button
                        className={cn(
                          'rounded p-1.5 transition-colors hover:bg-dark-bg-secondary',
                          cp.isDefault ? 'text-accent' : 'text-muted hover:text-foreground'
                        )}
                        title={cp.isDefault ? '当前默认' : '设为默认'}
                      >
                        <Star className="h-4 w-4" />
                      </button>
                      <button
                        className="rounded p-1.5 text-muted transition-colors hover:bg-dark-bg-secondary hover:text-foreground"
                        title="下载"
                      >
                        <Download className="h-4 w-4" />
                      </button>
                      <button
                        className="rounded p-1.5 text-muted transition-colors hover:bg-error/10 hover:text-error"
                        title="删除"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {filtered.length === 0 && (
          <div className="flex flex-col items-center justify-center py-12">
            <HardDrive className="h-10 w-10 text-muted" />
            <p className="mt-3 text-sm text-muted">没有找到匹配的检查点</p>
          </div>
        )}
      </div>
    </div>
  );
}
