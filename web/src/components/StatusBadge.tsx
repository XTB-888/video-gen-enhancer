export default function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { label: string; dotColor: string; bg: string; textColor: string; borderColor: string }> = {
    running: { label: '运行中', dotColor: 'bg-[#3b82f6] animate-pulse', bg: 'bg-[rgba(59,130,246,0.1)]', textColor: 'text-[#3b82f6]', borderColor: 'border-[rgba(59,130,246,0.2)]' },
    pending: { label: '等待中', dotColor: 'bg-[#eab308]', bg: 'bg-[rgba(234,179,8,0.1)]', textColor: 'text-[#eab308]', borderColor: 'border-[rgba(234,179,8,0.2)]' },
    completed: { label: '已完成', dotColor: 'bg-[#22c55e]', bg: 'bg-[rgba(34,197,94,0.1)]', textColor: 'text-[#22c55e]', borderColor: 'border-[rgba(34,197,94,0.2)]' },
    failed: { label: '失败', dotColor: 'bg-[#ef4444]', bg: 'bg-[rgba(239,68,68,0.1)]', textColor: 'text-[#ef4444]', borderColor: 'border-[rgba(239,68,68,0.2)]' },
    paused: { label: '已暂停', dotColor: 'bg-[#9ca3af]', bg: 'bg-[rgba(156,163,175,0.1)]', textColor: 'text-[#9ca3af]', borderColor: 'border-[rgba(156,163,175,0.2)]' },
  }
  const config = map[status] || map.pending

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${config.bg} ${config.textColor} ${config.borderColor}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${config.dotColor}`} />
      {config.label}
    </span>
  )
}
