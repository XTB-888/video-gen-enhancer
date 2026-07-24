import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Dumbbell,
  Sparkles,
  Box,
  FolderOpen,
  BarChart3,
  Settings,
} from 'lucide-react';
import { cn } from '../lib/utils';

interface NavItem {
  label: string;
  path: string;
  icon: typeof LayoutDashboard;
}

const navItems: NavItem[] = [
  { label: '仪表盘', path: '/', icon: LayoutDashboard },
  { label: '训练管理', path: '/training', icon: Dumbbell },
  { label: '推理生成', path: '/inference', icon: Sparkles },
  { label: '模型与插件', path: '/models', icon: Box },
  { label: '检查点管理', path: '/checkpoints', icon: FolderOpen },
  { label: '效果验证', path: '/evaluation', icon: BarChart3 },
  { label: '系统设置', path: '/settings', icon: Settings },
];

export default function Sidebar() {
  return (
    <aside className="flex w-[200px] flex-shrink-0 flex-col border-r border-dark-border bg-dark-bg-secondary">
      {/* Logo */}
      <div className="flex h-16 items-center gap-2 border-b border-dark-border px-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent">
          <Sparkles className="h-4 w-4 text-white" />
        </div>
        <span className="text-sm font-semibold text-foreground">
          VideoGen
        </span>
      </div>

      {/* Navigation */}
      <nav className="flex-1 space-y-1 px-3 py-4">
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === '/'}
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors',
                  isActive
                    ? 'bg-accent/10 text-accent'
                    : 'text-muted hover:bg-dark-card hover:text-foreground'
                )
              }
            >
              <Icon className="h-4 w-4" />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      {/* Footer */}
      <div className="border-t border-dark-border p-4">
        <div className="flex items-center gap-2">
          <div className="h-2 w-2 rounded-full bg-success animate-pulse" />
          <span className="text-xs text-muted">系统运行中</span>
        </div>
      </div>
    </aside>
  );
}
