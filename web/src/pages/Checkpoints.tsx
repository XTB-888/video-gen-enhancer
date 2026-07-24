import { useState, useEffect, useCallback } from 'react';
import {
  Search,
  Star,
  Trash2,
  Clock,
  HardDrive,
  Loader2,
  AlertCircle,
  RefreshCw,
} from 'lucide-react';
import { cn } from '../lib/utils';

// ---------- Types ----------

interface Checkpoint {
  id: string;
  name: string;
  model: string;
  stage: string;
  epoch: number;
  size: string;
  created_at: string;
  is_default: boolean;
}

const stageLabels: Record<string, string> = {
  sync: '同步预训练',
  grpo: 'GRPO',
  distill: '蒸馏',
  sft: 'SFT',
  dpo: 'DPO',
};

export default function Checkpoints() {
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [actionId, setActionId] = useState<string | null>(null);

  const fetchCheckpoints = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/checkpoints');
      if (!res.ok) throw new Error('获取检查点失败');
      const data = await res.json();
      const list: Checkpoint[] = Array.isArray(data) ? data : data.checkpoints || [];
      setCheckpoints(list);
      setError('');
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchCheckpoints();
  }, [fetchCheckpoints]);

  const handleSetDefault = async (id: string) => {
    setActionId(id);
    try {
      const res = await fetch(`/api/checkpoints/${id}/default`, { method: 'POST' });
      if (!res.ok) throw new Error('设置默认失败');
      setCheckpoints((prev) =>
        prev.map((cp) => ({ ...cp, is_default: cp.id === id }))
      );
    } catch (e: any) {
      alert(e.message);
    } finally {
      setActionId(null);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm('确定要删除此检查点吗？此操作不可恢复。')) return;
    setActionId(id);
    try {
      const res = await fetch(`/api/checkpoints/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error('删除失败');
      setCheckpoints((prev) => prev.filter((cp) => cp.id !== id));
    } catch (e: any) {
      alert(e.message);
    } finally {
      setActionId(null);
    }
  };

  const filtered = checkpoints.filter(
    (cp) =>
      cp.name.toLowerCase().includes(search.toLowerCase()) ||
      cp.model.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-foreground">检查点管理</h1>
          <p className="mt-1 text-sm text-muted">浏览、下载和管理模型检查点</p>
        </div>
        <button
          onClick={fetchCheckpoints}
          className="rounded p-1.5 text-muted transition-colors hover:bg-dark-bg-secondary hover:text-foreground"
          title="刷新"
        >
          <RefreshCw size={16} />
        </button>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-error/20 bg-error/10 px-4 py-3 text-sm text-error">
          <AlertCircle size={16} />
          {error}
          <button onClick={fetchCheckpoints} className="ml-auto text-xs underline hover:no-underline">
            重试
          </button>
        </div>
      )}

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
        {loading && checkpoints.length === 0 ? (
          <div className="flex items-center justify-center py-12 text-muted">
            <Loader2 size={24} className="mr-2 animate-spin" />
            加载检查点...
          </div>
        ) : (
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
                        {cp.is_default && (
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
                        {cp.created_at ? new Date(cp.created_at).toLocaleString('zh-CN') : '-'}
                      </span>
                    </td>
                    <td className="px-5 py-3.5">
                      <div className="flex items-center gap-1">
                        <button
                          onClick={() => handleSetDefault(cp.id)}
                          disabled={cp.is_default || actionId === cp.id}
                          className={cn(
                            'rounded p-1.5 transition-colors hover:bg-dark-bg-secondary',
                            cp.is_default ? 'text-accent' : 'text-muted hover:text-foreground'
                          )}
                          title={cp.is_default ? '当前默认' : '设为默认'}
                        >
                          {actionId === cp.id ? (
                            <Loader2 size={16} className="animate-spin" />
                          ) : (
                            <Star size={16} />
                          )}
                        </button>
                        <button
                          onClick={() => handleDelete(cp.id)}
                          disabled={actionId === cp.id}
                          className="rounded p-1.5 text-muted transition-colors hover:bg-error/10 hover:text-error"
                          title="删除"
                        >
                          <Trash2 size={16} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {filtered.length === 0 && !loading && (
          <div className="flex flex-col items-center justify-center py-12">
            <HardDrive className="h-10 w-10 text-muted" />
            <p className="mt-3 text-sm text-muted">
              {search ? '没有找到匹配的检查点' : '暂无检查点'}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
