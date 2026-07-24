import { useState, useEffect, useCallback, useRef } from 'react';
import {
  BarChart3,
  Loader2,
  AlertCircle,
  Clock,
  Film,
  RefreshCw,
} from 'lucide-react';
import { cn } from '../lib/utils';

// ---------- Types ----------

interface EvaluationResult {
  id: string;
  original_video: string;
  generated_video: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  psnr?: number;
  ssim?: number;
  lpips?: number;
  fid?: number;
  created_at: string;
}

export default function Evaluation() {
  const [originalFile, setOriginalFile] = useState<File | null>(null);
  const [generatedFile, setGeneratedFile] = useState<File | null>(null);
  const [isDraggingOriginal, setIsDraggingOriginal] = useState(false);
  const [isDraggingGenerated, setIsDraggingGenerated] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');

  const [evaluations, setEvaluations] = useState<EvaluationResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const originalInputRef = useRef<HTMLInputElement>(null);
  const generatedInputRef = useRef<HTMLInputElement>(null);

  const fetchEvaluations = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/evaluations');
      if (!res.ok) throw new Error('获取评估记录失败');
      const data = await res.json();
      const list: EvaluationResult[] = Array.isArray(data) ? data : data.evaluations || [];
      setEvaluations(list);
      setError('');
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchEvaluations();
  }, [fetchEvaluations]);

  const handleSubmit = async () => {
    if (!originalFile || !generatedFile) {
      setSubmitError('请上传原始视频和生成视频');
      return;
    }
    setSubmitError('');
    setSubmitting(true);

    const formData = new FormData();
    formData.append('original_video', originalFile);
    formData.append('generated_video', generatedFile);

    try {
      const res = await fetch('/api/evaluations', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `提交失败: ${res.status}`);
      }
      await fetchEvaluations();
      setOriginalFile(null);
      setGeneratedFile(null);
    } catch (e: any) {
      setSubmitError(e.message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleDrop = (
    e: React.DragEvent,
    setter: (f: File | null) => void,
    setDragging: (v: boolean) => void
  ) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) {
      setter(file);
      setSubmitError('');
    }
  };

  const ScoreBar = ({
    label,
    value,
    max,
    color,
  }: {
    label: string;
    value: number;
    max: number;
    color: string;
  }) => {
    const pct = Math.min(100, Math.max(0, (value / max) * 100));
    return (
      <div className="space-y-1">
        <div className="flex items-center justify-between text-xs">
          <span className="text-muted">{label}</span>
          <span className="font-mono font-medium text-foreground">{value.toFixed(4)}</span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-dark-border">
          <div
            className={cn('h-full rounded-full transition-all', color)}
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>
    );
  };

  const statusConfig: Record<string, { label: string; color: string; bg: string; border: string; dot: string }> = {
    pending: { label: '等待中', color: 'text-[#9ca3af]', bg: 'bg-[rgba(156,163,175,0.1)]', border: 'border-[rgba(156,163,175,0.2)]', dot: 'bg-[#9ca3af]' },
    running: { label: '评估中', color: 'text-[#10b981]', bg: 'bg-[rgba(16,185,129,0.1)]', border: 'border-[rgba(16,185,129,0.2)]', dot: 'bg-[#10b981] animate-pulse' },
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

  const UploadZone = ({
    label,
    file,
    setFile,
    isDragging,
    setIsDragging,
    inputRef,
  }: {
    label: string;
    file: File | null;
    setFile: (f: File | null) => void;
    isDragging: boolean;
    setIsDragging: (v: boolean) => void;
    inputRef: React.RefObject<HTMLInputElement | null>;
  }) => (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => handleDrop(e, setFile, setIsDragging)}
      onClick={() => inputRef.current?.click()}
      className={cn(
        'flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-6 transition-colors',
        isDragging
          ? 'border-accent bg-accent/5'
          : file
            ? 'border-success/30 bg-success/5'
            : 'border-dark-border hover:border-muted'
      )}
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            setFile(f);
            setSubmitError('');
          }
        }}
      />
      <Film
        className={cn(
          'h-8 w-8',
          file ? 'text-success' : 'text-muted'
        )}
      />
      <p className="mt-2 text-sm font-medium text-foreground">
        {file ? file.name : label}
      </p>
      <p className="mt-0.5 text-xs text-muted">点击或拖拽上传视频</p>
    </div>
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-foreground">效果验证</h1>
          <p className="mt-1 text-sm text-muted">上传视频并评估生成质量</p>
        </div>
        <button
          onClick={fetchEvaluations}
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
          <button onClick={fetchEvaluations} className="ml-auto text-xs underline hover:no-underline">
            重试
          </button>
        </div>
      )}

      {/* Upload Section */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <h2 className="mb-4 text-base font-semibold text-foreground">视频上传</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <UploadZone
            label="原始视频"
            file={originalFile}
            setFile={setOriginalFile}
            isDragging={isDraggingOriginal}
            setIsDragging={setIsDraggingOriginal}
            inputRef={originalInputRef}
          />
          <UploadZone
            label="生成视频"
            file={generatedFile}
            setFile={setGeneratedFile}
            isDragging={isDraggingGenerated}
            setIsDragging={setIsDraggingGenerated}
            inputRef={generatedInputRef}
          />
        </div>

        {submitError && (
          <div className="mt-4 flex items-center gap-2 rounded-lg border border-error/20 bg-error/10 px-3 py-2 text-sm text-error">
            <AlertCircle size={16} />
            {submitError}
          </div>
        )}

        <div className="mt-4">
          <button
            onClick={handleSubmit}
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-lg bg-accent px-6 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#059669] disabled:opacity-50"
          >
            {submitting ? <Loader2 size={16} className="animate-spin" /> : <BarChart3 size={16} />}
            开始评估
          </button>
        </div>
      </section>

      {/* Evaluation History */}
      <section className="rounded-xl border border-dark-border bg-dark-card">
        <div className="border-b border-dark-border px-5 py-4">
          <h2 className="text-base font-semibold text-foreground">评估记录</h2>
        </div>

        {loading && evaluations.length === 0 ? (
          <div className="flex items-center justify-center py-12 text-muted">
            <Loader2 size={24} className="mr-2 animate-spin" />
            加载评估记录...
          </div>
        ) : evaluations.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-muted">
            <BarChart3 size={32} className="mb-2" />
            <p className="text-sm">暂无评估记录</p>
          </div>
        ) : (
          <div className="divide-y divide-dark-border">
            {evaluations.map((ev) => (
              <div key={ev.id} className="px-5 py-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium text-foreground">
                      评估 {ev.id.slice(0, 8)}
                    </span>
                    <StatusBadge status={ev.status} />
                  </div>
                  <span className="flex items-center gap-1 text-xs text-muted">
                    <Clock size={12} />
                    {ev.created_at ? new Date(ev.created_at).toLocaleString('zh-CN') : '-'}
                  </span>
                </div>

                {ev.status === 'completed' && (
                  <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <ScoreBar label="PSNR" value={ev.psnr ?? 0} max={50} color="bg-[#10b981]" />
                    <ScoreBar label="SSIM" value={ev.ssim ?? 0} max={1} color="bg-[#3b82f6]" />
                    <ScoreBar label="LPIPS" value={Math.max(0, 1 - (ev.lpips ?? 0))} max={1} color="bg-[#eab308]" />
                    <ScoreBar label="FID" value={Math.max(0, 100 - (ev.fid ?? 0))} max={100} color="bg-[#a855f7]" />
                  </div>
                )}

                {ev.status === 'completed' && (
                  <div className="mt-2 flex gap-4 text-xs text-muted">
                    <span>PSNR: <span className="font-mono text-foreground">{(ev.psnr ?? 0).toFixed(4)}</span></span>
                    <span>SSIM: <span className="font-mono text-foreground">{(ev.ssim ?? 0).toFixed(4)}</span></span>
                    <span>LPIPS: <span className="font-mono text-foreground">{(ev.lpips ?? 0).toFixed(4)}</span></span>
                    <span>FID: <span className="font-mono text-foreground">{(ev.fid ?? 0).toFixed(4)}</span></span>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
