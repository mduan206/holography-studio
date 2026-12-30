import React, { useState } from 'react';
import { Activity, BarChart3, Box, Cpu, HardDrive, Layers, RefreshCw, ScanEye, Settings2, Trash2, X } from 'lucide-react';
import { getApiBase, setApiBase } from '../api/client';
import type { TelemetrySnapshot } from '../api/types';

export type MainTab = 'viewer' | 'cloud3d' | 'analytics' | 'suite';

interface TopBarProps {
  activeTab: MainTab;
  onTabChange: (tab: MainTab) => void;
  wsConnected: boolean;
  telemetry: TelemetrySnapshot | null;
  onReleaseVram: () => void;
  onReconnect: () => void;
  releasingVram: boolean;
}

/**
 * MATLAB R2025b style navy tab strip.
 * Brand column is 330px wide so the view tabs sit exactly above the main
 * document area; the active tab is light (#F5F5F5) and merges into the
 * view toolstrip directly below it.
 */
export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onTabChange,
  wsConnected,
  telemetry,
  onReleaseVram,
  onReconnect,
  releasingVram,
}) => {
  const [showConn, setShowConn] = useState(false);
  const [urlInput, setUrlInput] = useState(getApiBase() || 'http://127.0.0.1:8765');

  const vramUsed = telemetry?.vram_reserved_mb ?? 0;
  const vramTotal = telemetry?.vram_total_mb || 24576;
  const vramPct = Math.min(100, (vramUsed / Math.max(1, vramTotal)) * 100);
  const vramState = vramPct > 75 ? 'high' : vramPct < 8 ? 'idle' : 'normal';
  const vramColor = vramState === 'high' ? '#EDB120' : vramState === 'idle' ? '#8FD14F' : '#4DBEEE';
  const vramLabel = vramState === 'high' ? '高负载' : vramState === 'idle' ? '空闲' : '正常';

  const handleSaveApi = () => {
    setApiBase(urlInput);
    setShowConn(false);
    onReconnect();
  };

  const tabs: { id: MainTab; label: string; icon: React.ReactNode }[] = [
    { id: 'viewer', label: '2D 重建与诊断', icon: <ScanEye className="w-3.5 h-3.5" /> },
    { id: 'cloud3d', label: '3D 颗粒云视窗', icon: <Box className="w-3.5 h-3.5" /> },
    { id: 'analytics', label: '多批次统计出图', icon: <BarChart3 className="w-3.5 h-3.5" /> },
    { id: 'suite', label: '批量自动化套件', icon: <Layers className="w-3.5 h-3.5" /> },
  ];

  const backendLabel = (getApiBase() || window.location.host).replace(/^https?:\/\//, '');

  return (
    <header
      className="h-8 shrink-0 flex items-stretch select-none relative z-30 whitespace-nowrap text-white"
      style={{ background: 'var(--ml-navy)' }}
    >
      {/* Brand column (aligned with JobSidebar width) */}
      <div className="w-[330px] shrink-0 flex items-center gap-2 px-2.5 border-r border-white/10">
        <img src="/app-icon.png" alt="" className="w-[18px] h-[18px] shrink-0" draggable={false} />
        <span className="font-semibold text-[13px] tracking-tight">HoloResNet Studio</span>
        <span
          className="text-[10px] font-mono-num px-1.5 h-4 leading-4 text-white shrink-0"
          style={{ background: 'var(--ml-tab-context)' }}
        >
          TRAIN-010 · Plan B
        </span>
      </div>

      {/* MATLAB tabs */}
      <nav className="flex items-stretch shrink-0">
        {tabs.map((t) => {
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              onClick={() => onTabChange(t.id)}
              className={`flex items-center gap-1.5 px-5 text-[12px] cursor-pointer transition-colors ${
                active ? 'font-semibold' : 'text-white/90 hover:bg-white/10'
              }`}
              style={active ? { background: 'var(--ml-toolstrip)', color: 'var(--ml-navy)' } : undefined}
            >
              {t.icon}
              <span>{t.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="flex-1" />

      {/* Telemetry */}
      <div className="flex items-center gap-3 pr-2 text-[11px]">
        {telemetry && (
          <div className="hidden lg:flex items-center gap-3">
            <div className="flex items-center gap-1.5" title={`${telemetry.gpu_name ?? 'GPU'} · 显存${vramLabel}`}>
              <Cpu className="w-3.5 h-3.5 text-white/70 shrink-0" />
              <span className="text-white/85 truncate max-w-[120px]">
                {telemetry.gpu_name?.replace('NVIDIA GeForce ', '') ?? 'No GPU'}
              </span>
              <div className="w-20 h-[6px] bg-white/20 overflow-hidden">
                <div className="h-full transition-all duration-300" style={{ width: `${Math.max(3, vramPct)}%`, background: vramColor }} />
              </div>
              <span className="font-mono-num text-white/90">
                {(vramUsed / 1024).toFixed(1)}/{(vramTotal / 1024).toFixed(0)}G
              </span>
            </div>

            <div className="flex items-center gap-1.5 font-mono-num text-white/85">
              <HardDrive className="w-3.5 h-3.5 text-white/70" />
              RAM {telemetry.ram_used_gb.toFixed(1)}/{telemetry.ram_total_gb.toFixed(0)}G
            </div>

            {telemetry.warm_models.length > 0 && (
              <span
                className="text-[10px] px-1.5 h-4 leading-4 font-mono-num text-white"
                style={{ background: '#2E7D32' }}
                title={`已热缓存模型: ${telemetry.warm_models.join(', ')}`}
              >
                热模型 ×{telemetry.warm_models.length}
              </span>
            )}

            <button
              onClick={onReleaseVram}
              disabled={releasingVram || Boolean(telemetry.active_job_id)}
              title="释放闲置 GPU 模型与频谱缓存"
              className="flex items-center gap-1 px-1.5 h-5 text-white/85 hover:bg-white/15 disabled:opacity-35 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span className="hidden 2xl:inline">释放闲置显存</span>
            </button>
          </div>
        )}

        {/* Connection field (styled like MATLAB search box) */}
        <div className="relative">
          <button
            onClick={() => setShowConn((v) => !v)}
            className="flex items-center gap-1.5 h-[22px] w-[210px] px-2 bg-white text-[11px] cursor-pointer border border-white hover:border-[#4DBEEE]"
            style={{ color: 'var(--ml-text)' }}
            title="后端服务连接设置（支持本机或局域网）"
          >
            <span className={`w-2 h-2 shrink-0 ${wsConnected ? 'bg-[#2E9D3A]' : 'bg-[#C62828]'}`} />
            <span className="shrink-0">{wsConnected ? '已连接' : '离线'}</span>
            <span className="text-[#7a7a7a] font-mono-num truncate flex-1 text-left">{backendLabel}</span>
            <Settings2 className="w-3 h-3 text-[#7a7a7a] shrink-0" />
          </button>

          {showConn && (
            <div
              className="absolute right-0 mt-1 w-80 bg-white border border-[#A0A0A0] shadow-[2px_2px_8px_rgba(0,0,0,0.25)] z-50"
              style={{ color: 'var(--ml-text)' }}
            >
              <div className="ml-panel-title-focus">
                <span className="flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5" /> 后端服务地址 (FastAPI)
                </span>
                <button onClick={() => setShowConn(false)} className="hover:bg-white/15 p-0.5 cursor-pointer">
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="p-3 space-y-2.5">
                <label className="ml-label">服务 URL（支持局域网 IP）</label>
                <input
                  type="text"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  placeholder="http://127.0.0.1:8765"
                  className="ml-input w-full font-mono-num"
                />
                <div className="flex items-center justify-between gap-2 pt-1">
                  <button
                    onClick={() => setUrlInput('http://127.0.0.1:8765')}
                    className="text-[11px] text-[#0072BD] hover:underline cursor-pointer"
                  >
                    恢复本机默认
                  </button>
                  <div className="flex gap-1.5">
                    <button onClick={() => setShowConn(false)} className="ml-btn">
                      取消
                    </button>
                    <button onClick={handleSaveApi} className="ml-btn ml-btn-primary">
                      <RefreshCw className="w-3 h-3" /> 应用重连
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
