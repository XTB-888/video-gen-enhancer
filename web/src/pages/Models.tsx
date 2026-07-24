import { useState, useEffect, useCallback } from 'react';
import {
  Cpu,
  Download,
  ExternalLink,
  X,
  Loader2,
  AlertCircle,
  RefreshCw,
  CheckCircle2,
  HardDrive,
} from 'lucide-react';
import { cn } from '../lib/utils';

// ---------- Types ----------

interface ModelItem {
  id: string;
  name: string;
  params: string;
  size: string;
  hf_repo?: string;
  status: 'not_downloaded' | 'downloading' | 'downloaded';
  progress?: number;
}

export default function Models() {
  const [models, setModels] = useState<ModelItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [downloadingIds, setDownloadingIds] = useState<Set<string>>(new Set());

  const fetchModels = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/models');
      if (!res.ok) throw new Error('获取模型列表失败');
      const data = await res.json();
      const list: ModelItem[] = Array.isArray(data) ? data : data.models || [];
      setModels(list);
      // Track downloading models
      const downloading = new Set(list.filter((m) => m.status === 'downloading').map((m) => m.id));
      setDownloadingIds(downloading);
      setError('');
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  // Poll download progress for downloading models
  const pollProgress = useCallback(async () => {
    const ids = Array.from(downloadingIds);
    if (ids.length === 0) return;
    for (const id of ids) {
      try {
        const res = await fetch(`/api/models/download/${id}/progress`);
        if (!res.ok) continue;
        const data = await res.json();
        setModels((prev) =>
          prev.map((m) =>
            m.id === id
              ? { ...m, status: data.status || m.status, progress: data.progress ?? m.progress }
              : m
          )
        );
        if (data.status === 'downloaded' || data.status === 'not_downloaded') {
          setDownloadingIds((prev) => {
            const next = new Set(prev);
            next.delete(id);
            return next;
          });
        }
      } catch {
        // ignore
      }
    }
  }, [downloadingIds]);

  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  useEffect(() => {
    if (downloadingIds.size > 0) {
      const interval = setInterval(pollProgress, 1000);
      return () => clearInterval(interval);
    }
  }, [downloadingIds, pollProgress]);

  const handleDownload = async (id: string) => {
    try {
      const res = await fetch(`/api/models/download`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: id }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `下载失败: ${res.status}`);
      }
      setModels((prev) =>
        prev.map((m) => (m.id === id ? { ...m, status: 'downloading', progress: 0 } : m))
      );
      setDownloadingIds((prev) => new Set(prev).add(id));
    } catch (e: any) {
      alert(e.message);
    }
  };

  const handleCancel = async (id: string) => {
    try {
      const res = await fetch(`/api/models/download/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error('取消下载失败');
      setModels((prev) =>
        prev.map((m) => (m.id === id ? { ...m, status: 'not_downloaded', progress: 0 } : m))
      );
      setDownloadingIds((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
    } catch (e: any) {
      alert(e.message);
    }
  };

  const statusLabel: Record<string, string> = {
    not_downloaded: '未下载',
    downloading: '下载中',
    downloaded: '已下载',
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-foreground">模型与插件</h1>
          <p className="mt-1 text-sm text-muted">管理和下载可用模型</p>
        </div>
        <button
          onClick={fetchModels}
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
          <button onClick={fetchModels} className="ml-auto text-xs underline hover:no-underline">
            重试
          </button>
        </div>
      )}

      {loading && models.length === 0 ? (
        <div className="flex items-center justify-center py-12 text-muted">
          <Loader2 size={24} className="mr-2 animate-spin" />
          加载模型列表...
        </div>
      ) : models.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-12 text-muted">
          <HardDrive size={32} className="mb-2" />
          <p className="text-sm">暂无可用模型</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {models.map((model) => (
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
                    <h3 className="text-sm font-semibold text-foreground">{model.name}</h3>
                    <p className="text-xs text-muted">{model.params} 参数</p>
                  </div>
                </div>
                <span
                  className={cn(
                    'inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium',
                    model.status === 'downloaded'
                      ? 'border-success/20 bg-success/10 text-success'
                      : model.status === 'downloading'
                        ? 'border-warning/20 bg-warning/10 text-warning'
                        : 'border-[rgba(156,163,175,0.2)] bg-[rgba(156,163,175,0.1)] text-[#9ca3af]'
                  )}
                >
                  {model.status === 'downloaded' && <CheckCircle2 size={12} />}
                  {model.status === 'downloading' && <Loader2 size={12} className="animate-spin" />}
                  {statusLabel[model.status] || model.status}
                </span>
              </div>

              <div className="mt-3 space-y-1 text-xs text-muted">
                <p>模型大小: {model.size}</p>
                {model.hf_repo && (
                  <p className="flex items-center gap-1">
                    HuggingFace:
                    <a
                      href={`https://huggingface.co/${model.hf_repo}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-0.5 text-accent hover:underline"
                      onClick={(e) => e.stopPropagation()}
                    >
                      {model.hf_repo}
                      <ExternalLink size={10} />
                    </a>
                  </p>
                )}
              </div>

              {/* Progress bar */}
              {model.status === 'downloading' && (
                <div className="mt-3">
                  <div className="mb-1 flex justify-between text-[10px] text-muted">
                    <span>下载进度</span>
                    <span>{model.progress ?? 0}%</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-dark-border">
                    <div
                      className="h-full rounded-full bg-accent transition-all"
                      style={{ width: `${Math.min(100, Math.max(0, model.progress ?? 0))}%` }}
                    />
                  </div>
                </div>
              )}

              <div className="mt-4 flex gap-2">
                {model.status === 'not_downloaded' && (
                  <button
                    onClick={() => handleDownload(model.id)}
                    className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[#059669]"
                  >
                    <Download size={14} />
                    下载
                  </button>
                )}
                {model.status === 'downloading' && (
                  <button
                    onClick={() => handleCancel(model.id)}
                    className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-error/20 bg-error/10 px-3 py-1.5 text-xs font-medium text-error transition-colors hover:bg-error/20"
                  >
                    <X size={14} />
                    取消
                  </button>
                )}
                {model.status === 'downloaded' && (
                  <button
                    disabled
                    className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-dark-bg-secondary px-3 py-1.5 text-xs font-medium text-muted"
                  >
                    <CheckCircle2 size={14} />
                    已下载
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
