import { useState, useCallback } from 'react';
import { Save, Server, Folder, FileText, BarChart3, Globe, Trash2 } from 'lucide-react';
import { cn } from '../lib/utils';

interface SettingsData {
  apiUrl: string;
  websocketUrl: string;
  trainDataDir: string;
  outputDir: string;
  logLevel: string;
  wandbEnabled: boolean;
  wandbApiKey: string;
  autoCleanup: boolean;
  retentionCount: number;
}

export default function Settings() {
  const [settings, setSettings] = useState<SettingsData>({
    apiUrl: 'http://localhost:8000',
    websocketUrl: 'ws://localhost:8000/ws',
    trainDataDir: '/data/training',
    outputDir: '/data/output',
    logLevel: 'INFO',
    wandbEnabled: true,
    wandbApiKey: '',
    autoCleanup: false,
    retentionCount: 5,
  });

  const [saved, setSaved] = useState(false);

  const update = useCallback(
    <K extends keyof SettingsData>(key: K, value: SettingsData[K]) => {
      setSettings((prev) => ({ ...prev, [key]: value }));
      setSaved(false);
    },
    []
  );

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-foreground">系统设置</h1>
        <p className="mt-1 text-sm text-muted">配置 API、存储、日志和清理策略</p>
      </div>

      {/* API Settings */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <Server className="h-4 w-4 text-accent" />
          <h2 className="text-base font-semibold text-foreground">服务配置</h2>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="mb-1.5 block text-sm text-muted">API 地址</label>
            <div className="relative">
              <Globe className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
              <input
                type="text"
                value={settings.apiUrl}
                onChange={(e) => update('apiUrl', e.target.value)}
                className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary py-2.5 pl-10 pr-4 text-sm font-mono text-foreground outline-none focus:border-accent"
              />
            </div>
          </div>
          <div>
            <label className="mb-1.5 block text-sm text-muted">
              WebSocket 地址
            </label>
            <div className="relative">
              <Globe className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
              <input
                type="text"
                value={settings.websocketUrl}
                onChange={(e) => update('websocketUrl', e.target.value)}
                className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary py-2.5 pl-10 pr-4 text-sm font-mono text-foreground outline-none focus:border-accent"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Data Directories */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <Folder className="h-4 w-4 text-accent" />
          <h2 className="text-base font-semibold text-foreground">数据目录</h2>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="mb-1.5 block text-sm text-muted">训练数据目录</label>
            <div className="relative">
              <Folder className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
              <input
                type="text"
                value={settings.trainDataDir}
                onChange={(e) => update('trainDataDir', e.target.value)}
                className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary py-2.5 pl-10 pr-4 text-sm font-mono text-foreground outline-none focus:border-accent"
              />
            </div>
          </div>
          <div>
            <label className="mb-1.5 block text-sm text-muted">输出目录</label>
            <div className="relative">
              <Folder className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
              <input
                type="text"
                value={settings.outputDir}
                onChange={(e) => update('outputDir', e.target.value)}
                className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary py-2.5 pl-10 pr-4 text-sm font-mono text-foreground outline-none focus:border-accent"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Logging */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <FileText className="h-4 w-4 text-accent" />
          <h2 className="text-base font-semibold text-foreground">日志配置</h2>
        </div>
        <div className="max-w-xs">
          <label className="mb-1.5 block text-sm text-muted">日志级别</label>
          <select
            value={settings.logLevel}
            onChange={(e) => update('logLevel', e.target.value)}
            className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
          >
            <option value="DEBUG">DEBUG</option>
            <option value="INFO">INFO</option>
            <option value="WARNING">WARNING</option>
            <option value="ERROR">ERROR</option>
          </select>
        </div>
      </section>

      {/* WandB */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-accent" />
          <h2 className="text-base font-semibold text-foreground">WandB 集成</h2>
        </div>
        <div className="space-y-4">
          <label className="flex cursor-pointer items-center gap-3">
            <div
              className={cn(
                'relative h-5 w-9 rounded-full transition-colors',
                settings.wandbEnabled ? 'bg-accent' : 'bg-dark-border'
              )}
              onClick={() => update('wandbEnabled', !settings.wandbEnabled)}
            >
              <div
                className={cn(
                  'absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform',
                  settings.wandbEnabled ? 'left-[18px]' : 'left-0.5'
                )}
              />
            </div>
            <span className="text-sm text-foreground">启用 WandB</span>
          </label>
          {settings.wandbEnabled && (
            <div className="max-w-lg">
              <label className="mb-1.5 block text-sm text-muted">API Key</label>
              <input
                type="password"
                value={settings.wandbApiKey}
                onChange={(e) => update('wandbApiKey', e.target.value)}
                placeholder="输入 WandB API Key..."
                className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm font-mono text-foreground outline-none placeholder:text-muted focus:border-accent"
              />
            </div>
          )}
        </div>
      </section>

      {/* Auto Cleanup */}
      <section className="rounded-xl border border-dark-border bg-dark-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <Trash2 className="h-4 w-4 text-accent" />
          <h2 className="text-base font-semibold text-foreground">自动清理</h2>
        </div>
        <div className="space-y-4">
          <label className="flex cursor-pointer items-center gap-3">
            <div
              className={cn(
                'relative h-5 w-9 rounded-full transition-colors',
                settings.autoCleanup ? 'bg-accent' : 'bg-dark-border'
              )}
              onClick={() => update('autoCleanup', !settings.autoCleanup)}
            >
              <div
                className={cn(
                  'absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform',
                  settings.autoCleanup ? 'left-[18px]' : 'left-0.5'
                )}
              />
            </div>
            <span className="text-sm text-foreground">启用自动清理</span>
          </label>
          {settings.autoCleanup && (
            <div className="max-w-xs">
              <label className="mb-1.5 block text-sm text-muted">保留检查点数量</label>
              <input
                type="number"
                min={1}
                max={50}
                value={settings.retentionCount}
                onChange={(e) =>
                  update('retentionCount', Number(e.target.value))
                }
                className="w-full rounded-lg border border-dark-border bg-dark-bg-secondary px-3 py-2.5 text-sm text-foreground outline-none focus:border-accent"
              />
            </div>
          )}
        </div>
      </section>

      {/* Save Button */}
      <div className="flex items-center gap-3">
        <button
          onClick={handleSave}
          className={cn(
            'inline-flex items-center gap-2 rounded-lg px-6 py-2.5 text-sm font-medium transition-colors',
            saved
              ? 'bg-success text-white'
              : 'bg-accent text-white hover:bg-accent/90'
          )}
        >
          <Save className="h-4 w-4" />
          {saved ? '已保存' : '保存设置'}
        </button>
        {saved && (
          <span className="text-sm text-success">设置已成功保存</span>
        )}
      </div>
    </div>
  );
}
