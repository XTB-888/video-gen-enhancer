import { useState, useEffect, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Cpu, HardDrive, MemoryStick, Activity, Thermometer, Fan,
  Zap, Plus, Play, Server, Wifi, Clock
} from 'lucide-react'

interface GPUInfo {
  index: number
  name: string
  available: boolean
  gpu_utilization: number | null
  memory_utilization: number | null
  memory_total_gb: number | null
  memory_used_gb: number | null
  memory_free_gb: number | null
  memory_used_percent: number | null
  temperature_c: number | null
  power_draw_w: number | null
  fan_speed_percent: number | null
  clock_mhz: number | null
  processes: number
}

interface SystemInfo {
  cpu_percent: number
  cpu_count: number
  memory_total_gb: number
  memory_used_gb: number
  memory_percent: number
  disk_total_gb: number
  disk_used_gb: number
  disk_free_gb: number
  disk_percent: number
  network_sent_mb: number
  network_recv_mb: number
  boot_time: string
}

interface TaskInfo {
  id: string
  name: string
  command: string
  pid: number
  started: string
  cpu_percent: number
  memory_mb: number
  status: string
}

interface DashboardData {
  gpus: GPUInfo[]
  gpu_available: boolean
  gpu_count: number
  system: SystemInfo
  running_tasks: number
  timestamp: string
}

export default function Dashboard() {
  const navigate = useNavigate()
  const [data, setData] = useState<DashboardData | null>(null)
  const [tasks, setTasks] = useState<TaskInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const fetchData = useCallback(async () => {
    try {
      const [dashRes, tasksRes] = await Promise.all([
        fetch('/api/dashboard'),
        fetch('/api/tasks'),
      ])
      if (!dashRes.ok) throw new Error(`HTTP ${dashRes.status}`)
      const dash = await dashRes.json()
      const taskList = tasksRes.ok ? await tasksRes.json() : []
      setData(dash)
      setTasks(taskList)
      setError('')
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchData()
    const interval = setInterval(fetchData, 3000)
    return () => clearInterval(interval)
  }, [fetchData])

  if (loading) {
    return (
      <div className="flex h-full items-center justify-center text-[#9ca3af]">
        <Activity size={24} className="mr-2 animate-spin" />
        加载系统监控数据...
      </div>
    )
  }

  if (error) {
    return (
      <div className="flex h-full flex-col items-center justify-center text-[#ef4444]">
        <Server size={32} className="mb-3" />
        <p>监控服务连接失败</p>
        <p className="mt-1 text-xs text-[#9ca3af]">{error}</p>
        <button
          onClick={fetchData}
          className="mt-4 rounded bg-[#10b981] px-4 py-1.5 text-xs text-white hover:bg-[#059669]"
        >
          重试
        </button>
      </div>
    )
  }

  if (!data) return null

  const sys = data.system

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold text-[#f9fafb]">仪表盘</h1>
          <p className="mt-0.5 text-xs text-[#6b7280]">
            最后更新: {new Date(data.timestamp).toLocaleString('zh-CN')}
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => navigate('/training')}
            className="flex items-center gap-1.5 rounded bg-[#10b981] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#059669]"
          >
            <Plus size={14} />
            新建训练
          </button>
          <button
            onClick={() => navigate('/inference')}
            className="flex items-center gap-1.5 rounded border border-[#262626] bg-[#141414] px-3 py-1.5 text-xs text-[#f9fafb] hover:bg-[#1a1a1a]"
          >
            <Play size={14} />
            新建推理
          </button>
        </div>
      </div>

      {/* System Overview Cards */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard
          icon={Cpu}
          label="CPU 使用率"
          value={`${sys.cpu_percent}%`}
          sub={`${sys.cpu_count} 核`}
          bar={sys.cpu_percent}
          barColor="bg-[#10b981]"
        />
        <MetricCard
          icon={MemoryStick}
          label="内存使用"
          value={`${sys.memory_used_gb} / ${sys.memory_total_gb} GB`}
          sub={`${sys.memory_percent}%`}
          bar={sys.memory_percent}
          barColor="bg-[#3b82f6]"
        />
        <MetricCard
          icon={HardDrive}
          label="磁盘使用"
          value={`${sys.disk_used_gb} / ${sys.disk_total_gb} GB`}
          sub={`${sys.disk_percent}%`}
          bar={sys.disk_percent}
          barColor="bg-[#eab308]"
        />
        <MetricCard
          icon={Server}
          label="运行任务"
          value={`${data.running_tasks}`}
          sub="活跃进程"
        />
      </div>

      {/* GPU Section */}
      <div>
        <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-[#f9fafb]">
          <Zap size={16} className="text-[#10b981]" />
          GPU 状态
        </h2>
        {data.gpu_available && data.gpus.length > 0 ? (
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {data.gpus.map((gpu) => (
              <GPUCard key={gpu.index} gpu={gpu} />
            ))}
          </div>
        ) : (
          <div className="rounded-lg border border-[#262626] bg-[#141414] p-6 text-center">
            <Server size={32} className="mx-auto mb-2 text-[#6b7280]" />
            <p className="text-sm text-[#9ca3af]">未检测到 NVIDIA GPU</p>
            <p className="mt-1 text-xs text-[#6b7280]">
              当前环境没有可用的 GPU，系统监控仅显示 CPU/内存/磁盘信息
            </p>
          </div>
        )}
      </div>

      {/* Network & Boot Info */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-[#262626] bg-[#141414] p-4">
          <h3 className="mb-3 flex items-center gap-2 text-xs font-semibold text-[#9ca3af]">
            <Wifi size={14} />
            网络流量
          </h3>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <p className="text-[10px] text-[#6b7280]">发送</p>
              <p className="text-sm font-medium text-[#f9fafb]">{sys.network_sent_mb} MB</p>
            </div>
            <div>
              <p className="text-[10px] text-[#6b7280]">接收</p>
              <p className="text-sm font-medium text-[#f9fafb]">{sys.network_recv_mb} MB</p>
            </div>
          </div>
        </div>
        <div className="rounded-lg border border-[#262626] bg-[#141414] p-4">
          <h3 className="mb-3 flex items-center gap-2 text-xs font-semibold text-[#9ca3af]">
            <Clock size={14} />
            系统信息
          </h3>
          <div className="space-y-1 text-xs text-[#9ca3af]">
            <p>启动时间: {new Date(sys.boot_time).toLocaleString('zh-CN')}</p>
            <p>运行时长: {formatUptime(sys.boot_time)}</p>
            <p>CPU 核心: {sys.cpu_count}</p>
            <p>内存总量: {sys.memory_total_gb} GB</p>
          </div>
        </div>
      </div>

      {/* Tasks Table */}
      <div>
        <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-[#f9fafb]">
          <Activity size={16} className="text-[#10b981]" />
          活跃进程
        </h2>
        {tasks.length === 0 ? (
          <div className="rounded-lg border border-[#262626] bg-[#141414] p-6 text-center text-sm text-[#6b7280]">
            当前没有检测到训练或推理进程
          </div>
        ) : (
          <div className="overflow-hidden rounded-lg border border-[#262626]">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#171717] text-[#9ca3af]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">PID</th>
                  <th className="px-4 py-2.5 font-medium">进程名</th>
                  <th className="px-4 py-2.5 font-medium">命令</th>
                  <th className="px-4 py-2.5 font-medium">CPU</th>
                  <th className="px-4 py-2.5 font-medium">内存</th>
                  <th className="px-4 py-2.5 font-medium">启动时间</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#262626]">
                {tasks.map((t) => (
                  <tr key={t.id} className="hover:bg-[#1a1a1a]">
                    <td className="px-4 py-2.5 font-mono text-[#10b981]">{t.pid}</td>
                    <td className="px-4 py-2.5 text-[#f9fafb]">{t.name}</td>
                    <td className="max-w-xs truncate px-4 py-2.5 text-[#9ca3af]" title={t.command}>
                      {t.command}
                    </td>
                    <td className="px-4 py-2.5">{t.cpu_percent?.toFixed(1)}%</td>
                    <td className="px-4 py-2.5">{t.memory_mb} MB</td>
                    <td className="px-4 py-2.5 text-[#6b7280]">
                      {t.started ? new Date(t.started).toLocaleString('zh-CN') : '-'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}

function MetricCard({
  icon: Icon,
  label,
  value,
  sub,
  bar,
  barColor,
}: {
  icon: React.ElementType
  label: string
  value: string
  sub?: string
  bar?: number
  barColor?: string
}) {
  return (
    <div className="rounded-lg border border-[#262626] bg-[#141414] p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs text-[#9ca3af]">{label}</span>
        <Icon size={16} className="text-[#10b981]" />
      </div>
      <div className="mt-2 text-lg font-semibold text-[#f9fafb]">{value}</div>
      {sub && <div className="mt-0.5 text-[10px] text-[#6b7280]">{sub}</div>}
      {bar !== undefined && (
        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#262626]">
          <div
            className={`h-full rounded-full ${barColor || 'bg-[#10b981]'}`}
            style={{ width: `${Math.min(100, Math.max(0, bar))}%` }}
          />
        </div>
      )}
    </div>
  )
}

function GPUCard({ gpu }: { gpu: GPUInfo }) {
  return (
    <div className="rounded-lg border border-[#262626] bg-[#141414] p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Zap size={16} className="text-[#10b981]" />
          <span className="text-sm font-medium text-[#f9fafb]">
            GPU {gpu.index}
          </span>
        </div>
        <span className="max-w-[160px] truncate text-[10px] text-[#6b7280]">{gpu.name}</span>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <GPUMetric
          icon={Activity}
          label="利用率"
          value={gpu.gpu_utilization !== null ? `${gpu.gpu_utilization}%` : 'N/A'}
        />
        <GPUMetric
          icon={MemoryStick}
          label="显存"
          value={
            gpu.memory_used_gb !== null && gpu.memory_total_gb !== null
              ? `${gpu.memory_used_gb} / ${gpu.memory_total_gb} GB`
              : 'N/A'
          }
        />
        <GPUMetric
          icon={Thermometer}
          label="温度"
          value={gpu.temperature_c !== null ? `${gpu.temperature_c}°C` : 'N/A'}
          warning={gpu.temperature_c !== null && gpu.temperature_c > 80}
        />
        <GPUMetric
          icon={Zap}
          label="功耗"
          value={gpu.power_draw_w !== null ? `${gpu.power_draw_w} W` : 'N/A'}
        />
        <GPUMetric
          icon={Fan}
          label="风扇"
          value={gpu.fan_speed_percent !== null ? `${gpu.fan_speed_percent}%` : 'N/A'}
        />
        <GPUMetric
          icon={Server}
          label="进程"
          value={`${gpu.processes}`}
        />
      </div>

      {gpu.memory_used_percent !== null && (
        <div className="mt-3">
          <div className="mb-1 flex justify-between text-[10px] text-[#6b7280]">
            <span>显存占用</span>
            <span>{gpu.memory_used_percent}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#262626]">
            <div
              className="h-full rounded-full bg-[#10b981]"
              style={{ width: `${gpu.memory_used_percent}%` }}
            />
          </div>
        </div>
      )}
    </div>
  )
}

function GPUMetric({
  icon: Icon,
  label,
  value,
  warning,
}: {
  icon: React.ElementType
  label: string
  value: string
  warning?: boolean
}) {
  return (
    <div className="rounded bg-[#0f0f0f] px-2.5 py-2">
      <div className="flex items-center gap-1 text-[10px] text-[#6b7280]">
        <Icon size={10} />
        {label}
      </div>
      <div className={`mt-0.5 text-sm font-medium ${warning ? 'text-[#ef4444]' : 'text-[#f9fafb]'}`}>
        {value}
      </div>
    </div>
  )
}

function formatUptime(bootTimeIso: string): string {
  const boot = new Date(bootTimeIso).getTime()
  const now = Date.now()
  const diff = now - boot
  const hours = Math.floor(diff / 3600000)
  const mins = Math.floor((diff % 3600000) / 60000)
  if (hours > 24) {
    const days = Math.floor(hours / 24)
    return `${days}天 ${hours % 24}小时`
  }
  return `${hours}小时 ${mins}分钟`
}
