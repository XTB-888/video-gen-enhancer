import { useState, useEffect, useCallback, useRef } from 'react';
import {
  Upload,
  MonitorPlay,
  Loader2,
  AlertCircle,
  Clock,
  FileVideo,
  ChevronRight,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import { cn } from '../lib/utils';

// ---------- Types ----------

interface InferenceTask {
  id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  input_file: string;
  output_url?: string;
  created_at: string;
  updated_at?: string;
}

export default function Inference() {
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState('');

  const [currentTask, setCurrentTask] = useState<InferenceTask | null>(null);
  const [runningInference, setRunningInference] = useState(false);
  const [inferenceError, setInferenceError] = useState('');

  const [tasks, setTasks] = useState<InferenceTask[]>([]);
  const [tasksLoading, setTasksLoading] = useState(false);
  const [tasksError, setTasksError] = useState('');

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Fetch inference tasks
  const fetchTasks = useCallback(async () => {
    setTasksLoading(true);
    try {
      const res = await fetch('/api/inferences');
      if (!res.ok) throw new Error('获取推理任务失败');
      const data = await res.json();
      const list = Array.isArray(data) ? data : data.inferences || [];
      setTasks(list);
      setTasksError('');
    } catch (e: any) {
      setTasksError(e.message);
    } finally {
      setTasksLoading(false);
    }
  }, []);

  // Poll current task status
  const pollStatus = useCallback(async () => {
    if (!currentTask || currentTask.status === 'completed' || currentTask.status === 'failed') return;
    try {
      const res = await fetch(`/api/inferences/${currentTask.id}/status`);
      if (!res.ok) return;
      const data = await res.json();
      setCurrentTask((prev) => (prev ? { ...prev, ...data } : null));
      // Update in list too
      setTasks((prev) => prev.map((t) => (t.id === data.id ? { ...t, ...data } : t)));
    } catch {
      // ignore
    }
  }, [currentTask]);

  useEffect(() => {
    fetchTasks();
  }, [fetchTasks]);

  useEffect(() => {
    if (currentTask && currentTask.status !== 'completed' && currentTask.status !== 'failed') {
      const interval = setInterval(pollStatus, 2000);
      return () => clearInterval(interval);
    }
  }, [currentTask, pollStatus]);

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
      setSelectedFile(file);
      setUploadError('');
    }
  }, []);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setUploadError('');
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setUploadProgress(0);
    setUploadError('');

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      // Simulate progress since fetch doesn't support upload progress natively without XMLHttpRequest
      const progressInterval = setInterval(() => {
        setUploadProgress((prev) => {
          if (prev >= 90) {
            clearInterval(progressInterval);
            return 90;
          }
          return prev + 10;
        });
      }, 200);

      const res = await fetch('/api/inferences', {
        method: 'POST',
        body: formData,
      });
      clearInterval(progressInterval);

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `上传失败: ${res.status}`);
      }
      const data = await res.json();
      setUploadProgress(100);
      setCurrentTask(data);
      setTimeout(() => {
        setUploading(false);
        setUploadProgress(0);
      }, 500);
    } catch (e: any) {
      setUploadError(e.message);
      setUploading(false);
      setUploadProgress(0);
    }
  };

  const handleRunInference = async () => {
    if (!currentTask) return;
    setRunningInference(true);
    setInferenceError('');
    try {
      const res = await fetch(`/api/inferences/${currentTask.id}/run`, {
        method: 'POST',
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `启动失败: ${res.status}`);
      }
      const data = await res.json();
      setCurrentTask((prev) => (prev ? { ...prev, ...data } : null));
      fetchTasks();
    } catch (e: any) {
      setInferenceError(e.message);
    } finally {
      setRunningInference(false);
    }
  };

  const statusConfig: Record<string, { label: string; color: string; bg: string; border: string; dot: string }> = {
    pending: { label: '等待中', color: 'text-[#9ca3af]', bg: 'bg-[rgba(156,163,175,0.1)]', border: 'border-[rgba(156,163,175,0.2)]', dot: 'bg-[#9ca3af]' },
    running: { label: '推理中', color: 'text-[#10b981]', bg: 'bg-[rgba(16,185,129,0.1)]', border: 'border-[rgba(16,185,129,0.2)]', dot: 'bg-[#10b981] animate-pulse' },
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

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-foreground">推理生成</h1>
        <p className="mt-1 text-sm text-muted">上传音频并生成同步视频</p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        {/* Left Column: Upload & Control */}
        <div className="space-y-6 xl:col-span-2">
          {/* File Upload */}
          <section className="rounded-xl border border-dark-border bg-dark-card p-5">
            <h2 className="mb-4 text-base font-semibold text-foreground">音频上传</h2>
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={cn(
                'flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 transition-colors',
                isDragging
                  ? 'border-accent bg-accent/5'
                  : selectedFile
                    ? 'border-success/30 bg-success/5'
                    : 'border-dark-border hover:border-muted'
              )}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*,video/*"
                className="hidden"
                onChange={handleFileSelect}
              />
              <Upload
                className={cn(
                  'h-10 w-10',
                  selectedFile ? 'text-success' : 'text-muted'
                )}
              />
              <p className="mt-3 text-sm font-medium text-foreground">
                {selectedFile ? selectedFile.name : '拖拽文件到此处，或点击上传'}
              </p>
              <p className="mt-1 text-xs text-muted">
                支持 WAV, MP3, FLAC, MP4 格式
              </p>
            </div>

            {/* Upload Progress */}
            {uploading && (
              <div className="mt-4">
                <div className="mb-1 flex justify-between text-xs text-muted">
                  <span>上传中...</span>
                  <span>{uploadProgress}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-dark-border">
                  <div
                    className="h-full rounded-full bg-accent transition-all"
                    style={{ width: `${uploadProgress}%` }}
                  />
                </div>
              </div>
            )}

            {uploadError && (
              <div className="mt-3 flex items-center gap-2 rounded-lg border border-error/20 bg-error/10 px-3 py-2 text-sm text-error">
                <AlertCircle size={16} />
                {uploadError}
              </div>
            )}

            <div className="mt-4 flex gap-3">
              <button
                onClick={handleUpload}
                disabled={!selectedFile || uploading}
                className="inline-flex items-center gap-2 rounded-lg bg-accent px-5 py-2 text-sm font-medium text-white transition-colors hover:bg-[#059669] disabled:opacity-50"
              >
                {uploading ? <Loader2 size={16} className="animate-spin" /> : <Upload size={16} />}
                上传文件
              </button>
            </div>
          </section>

          {/* Inference Control */}
          {currentTask && (
            <section className="rounded-xl border border-dark-border bg-dark-card p-5">
              <h2 className="mb-4 text-base font-semibold text-foreground">推理控制</h2>
              <div className="flex items-center justify-between rounded-lg bg-dark-bg-secondary px-4 py-3">
                <div className="flex items-center gap-3">
                  <FileVideo size={20} className="text-accent" />
                  <div>
                    <p className="text-sm font-medium text-foreground">任务 {currentTask.id.slice(0, 8)}</p>
                    <p className="text-xs text-muted">{currentTask.input_file}</p>
                  </div>
                </div>
                <StatusBadge status={currentTask.status} />
              </div>

              {currentTask.status === 'pending' && (
                <div className="mt-4">
                  {inferenceError && (
                    <div className="mb-3 flex items-center gap-2 rounded-lg border border-error/20 bg-error/10 px-3 py-2 text-sm text-error">
                      <AlertCircle size={16} />
                      {inferenceError}
                    </div>
                  )}
                  <button
                    onClick={handleRunInference}
                    disabled={runningInference}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-accent py-3 text-sm font-medium text-white transition-colors hover:bg-[#059669] disabled:opacity-50 xl:w-auto xl:px-8"
                  >
                    {runningInference ? (
                      <Loader2 size={16} className="animate-spin" />
                    ) : (
                      <Sparkles size={16} />
                    )}
                    开始推理
                  </button>
                </div>
              )}

              {currentTask.status === 'running' && (
                <div className="mt-4 flex items-center gap-3 text-sm text-muted">
                  <Loader2 size={18} className="animate-spin text-accent" />
                  推理进行中，请稍候...
                </div>
              )}

              {currentTask.status === 'failed' && (
                <div className="mt-4 rounded-lg border border-error/20 bg-error/10 px-4 py-3 text-sm text-error">
                  推理任务失败
                </div>
              )}
            </section>
          )}

          {/* Output Video */}
          {currentTask?.status === 'completed' && currentTask.output_url && (
            <section className="rounded-xl border border-dark-border bg-dark-card p-5">
              <h2 className="mb-4 text-base font-semibold text-foreground">输出视频</h2>
              <div className="overflow-hidden rounded-lg border border-dark-border bg-[#0a0a0a]">
                <video
                  src={currentTask.output_url}
                  controls
                  className="aspect-video w-full"
                  poster=""
                />
              </div>
            </section>
          )}
        </div>

        {/* Right Column: Task History */}
        <div className="space-y-6">
          <section className="rounded-xl border border-dark-border bg-dark-card">
            <div className="flex items-center justify-between border-b border-dark-border px-5 py-4">
              <h2 className="text-base font-semibold text-foreground">推理历史</h2>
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
                加载中...
              </div>
            ) : tasksError ? (
              <div className="px-5 py-4 text-sm text-error">{tasksError}</div>
            ) : tasks.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-12 text-muted">
                <MonitorPlay size={32} className="mb-2" />
                <p className="text-sm">暂无推理任务</p>
              </div>
            ) : (
              <div className="divide-y divide-dark-border">
                {tasks.map((task) => (
                  <div
                    key={task.id}
                    onClick={() => setCurrentTask(task)}
                    className={cn(
                      'cursor-pointer px-5 py-3 transition-colors',
                      currentTask?.id === task.id ? 'bg-accent/5' : 'hover:bg-dark-bg-secondary'
                    )}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium text-foreground">
                        {task.input_file || `任务 ${task.id.slice(0, 8)}`}
                      </span>
                      <StatusBadge status={task.status} />
                    </div>
                    <div className="mt-1.5 flex items-center gap-1 text-xs text-muted">
                      <Clock size={12} />
                      {task.created_at ? new Date(task.created_at).toLocaleString('zh-CN') : '-'}
                    </div>
                    {task.status === 'completed' && task.output_url && (
                      <div className="mt-2 flex items-center gap-1 text-xs text-accent">
                        <ChevronRight size={12} />
                        点击查看视频
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
