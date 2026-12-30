import React, { useCallback, useEffect, useRef, useState } from 'react';
import { api, getWsUrl } from './api/client';
import type { FrameSummary, JobSummary, ParticleRecord, SystemCapabilities, TelemetrySnapshot } from './api/types';
import { TopBar, type MainTab } from './components/TopBar';
import { JobSidebar } from './components/JobSidebar';
import { WebGL2HologramViewer } from './components/WebGL2HologramViewer';
import { FocusCurvePanel } from './components/FocusCurvePanel';
import { ParticleCloud3D } from './components/ParticleCloud3D';
import { AnalyticsPanel } from './components/AnalyticsPanel';
import { BatchSuitePanel } from './components/BatchSuitePanel';

export default function App() {
  const [startupError, setStartupError] = useState<string | null>(
    () => (window as Window & { __STUDIO_STARTUP_ERROR__?: string }).__STUDIO_STARTUP_ERROR__ ?? null,
  );
  const [activeTab, setActiveTab] = useState<MainTab>('viewer');
  const [capabilities, setCapabilities] = useState<SystemCapabilities | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [releasingVram, setReleasingVram] = useState(false);

  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [compareJobIds, setCompareJobIds] = useState<string[]>([]);

  const [frames, setFrames] = useState<FrameSummary[]>([]);
  const [frameIndex, setFrameIndex] = useState<number>(1);
  const [zMm, setZMm] = useState<number>(22.0);
  const [particles, setParticles] = useState<ParticleRecord[]>([]);
  const [selectedParticle, setSelectedParticle] = useState<ParticleRecord | null>(null);
  const [minConfidence, setMinConfidence] = useState<number>(0.0);
  const [particleRefreshTick, setParticleRefreshTick] = useState<number>(0);

  const wsRef = useRef<WebSocket | null>(null);
  const jobsRefreshTimer = useRef<number | undefined>(undefined);
  const selectedJobIdRef = useRef<string | null>(null);
  useEffect(() => {
    selectedJobIdRef.current = selectedJobId;
  }, [selectedJobId]);

  const loadJobsAndCaps = useCallback(async () => {
    const socket = wsRef.current;
    try {
      const [caps, jobList] = await Promise.all([api.capabilities(), api.listJobs()]);
      if (socket !== wsRef.current) return;
      setCapabilities(caps);
      setTelemetry(caps.telemetry);
      setJobs(jobList);
      setSelectedJobId((cur) => jobList.some((j) => j.job_id === cur) ? cur : jobList[0]?.job_id ?? null);
    } catch {
      // backend may still be starting up
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    const socket = wsRef.current;
    try {
      const list = await api.listJobs();
      if (socket !== wsRef.current) return;
      setJobs(list);
    } catch {
      // ignore transient error
    }
  }, []);

  const connectWs = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    const ws = new WebSocket(getWsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      if (wsRef.current !== ws) return;
      setWsConnected(true);
      loadJobsAndCaps();
    };
    ws.onclose = () => {
      if (wsRef.current !== ws) return;
      setWsConnected(false);
      window.setTimeout(() => {
        if (wsRef.current === ws) connectWs();
      }, 2000);
    };
    ws.onmessage = (ev) => {
      if (wsRef.current !== ws) return;
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'telemetry' && msg.data) {
          setTelemetry(msg.data);
        } else if (
          msg.type === 'job_queued' ||
          msg.type === 'job_status' ||
          msg.type === 'job_completed' ||
          msg.type === 'job_cancelled' ||
          msg.type === 'job_failed'
        ) {
          if (jobsRefreshTimer.current === undefined) {
            jobsRefreshTimer.current = window.setTimeout(() => {
              jobsRefreshTimer.current = undefined;
              if (wsRef.current === ws) refreshJobs();
            }, 350);
          }
          const curId = selectedJobIdRef.current;
          if (msg.type === 'job_completed' && curId && msg.job?.job_id === curId) {
            api
              .listFrames(curId)
              .then((list) => {
                if (selectedJobIdRef.current === curId) {
                  setFrames(list);
                }
              })
              .catch(() => {});
          }
        } else if (msg.type === 'job_progress') {
          setJobs((prev) =>
            prev.map((j) =>
              j.job_id === msg.job_id
                ? {
                    ...j,
                    status: j.status === 'queued' ? 'running' : j.status,
                    completed_frames: msg.completed_frames,
                    progress_percent: msg.progress_percent,
                    current_message: msg.message,
                    elapsed_seconds: msg.elapsed_seconds,
                    fps: msg.fps,
                    eta_seconds: msg.eta_seconds,
                  }
                : j
            )
          );
        } else if (msg.type === 'frame_completed') {
          const curId = selectedJobIdRef.current;
          if (curId && msg.job_id === curId) {
            setFrames((prev) => {
              const exists = prev.some((f) => f.frame_index === msg.frame.frame_index);
              if (exists) return prev.map((f) => (f.frame_index === msg.frame.frame_index ? msg.frame : f));
              return [...prev, msg.frame].sort((a, b) => a.frame_index - b.frame_index);
            });
          }
        }
      } catch {
        // ignore malformed ws frame
      }
    };

  }, [loadJobsAndCaps, refreshJobs]);

  // Initial connect & polling fallback
  useEffect(() => {
    if (!startupError) {
      connectWs();
      loadJobsAndCaps();
    }
    return () => {
      const socket = wsRef.current;
      wsRef.current = null;
      socket?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Load frames when selectedJobId changes
  useEffect(() => {
    if (!selectedJobId) {
      setFrames([]);
      setParticles([]);
      setSelectedParticle(null);
      return;
    }
    let cancelled = false;
    api
      .listFrames(selectedJobId)
      .then((list) => {
        if (cancelled) return;
        setFrames(list);
        if (list.length > 0) {
          setFrameIndex(list[0].frame_index);
        } else {
          setFrameIndex(1);
        }
        setSelectedParticle(null);
      })
      .catch(() => {
        if (!cancelled) setFrames([]);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedJobId]);

  // Load frame particles when job or frameIndex changes
  useEffect(() => {
    if (!selectedJobId || frameIndex < 1) {
      setParticles([]);
      return;
    }
    let cancelled = false;
    api
      .queryParticles(selectedJobId, { frame_index: frameIndex, limit: 1000, sort_by: 'confidence', sort_desc: true })
      .then((res) => {
        if (cancelled) return;
        setParticles(res.items);
        // Auto-select top valid particle if none selected in this frame
        setSelectedParticle((prev) => {
          if (prev && prev.frame_index === frameIndex && prev.job_id === selectedJobId) return prev;
          const firstValid = res.items.find((p) => p.measurement_valid) ?? res.items[0] ?? null;
          if (firstValid?.reconstruction_z_mm != null) {
            setZMm(Number(firstValid.reconstruction_z_mm.toFixed(2)));
          }
          return firstValid;
        });
      })
      .catch(() => {
        if (!cancelled) setParticles([]);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedJobId, frameIndex, frames.length, particleRefreshTick]);

  const handleParticlesMutated = useCallback(
    (nextSelect?: ParticleRecord | null) => {
      if (nextSelect !== undefined) {
        setSelectedParticle(nextSelect);
      }
      setParticleRefreshTick((t) => t + 1);
      refreshJobs();
      const curId = selectedJobIdRef.current;
      if (curId) {
        api
          .listFrames(curId)
          .then((list) => {
            if (selectedJobIdRef.current === curId) {
              setFrames(list);
            }
          })
          .catch(() => {});
      }
    },
    [refreshJobs]
  );

  const handleToggleCompare = (jobId: string) => {
    setCompareJobIds((prev) => (prev.includes(jobId) ? prev.filter((id) => id !== jobId) : [...prev, jobId]));
  };

  const handleReleaseVram = async () => {
    setReleasingVram(true);
    try {
      const res = await api.releaseVram();
      setTelemetry(res.telemetry);
    } finally {
      setReleasingVram(false);
    }
  };

  const selectedJob = jobs.find((j) => j.job_id === selectedJobId) ?? null;
  const STATUS_TEXT: Record<string, string> = {
    queued: '排队中',
    running: '推理中',
    paused: '已暂停',
    completed: '已完成',
    cancelled: '已取消',
    failed: '失败',
  };
  const runningJob = jobs.find((j) => j.status === 'running');
  const statusLeft = runningJob
    ? `推理中 · ${runningJob.name} · ${runningJob.progress_percent.toFixed(0)}%${
        runningJob.eta_seconds != null && runningJob.eta_seconds > 0 ? ` · ETA ${runningJob.eta_seconds.toFixed(0)}s` : ''
      }`
    : wsConnected
      ? '就绪'
      : '后端离线 · 正在重连...';
  const curFramePos = frames.findIndex((f) => f.frame_index === frameIndex);

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden" style={{ background: 'var(--ml-toolstrip)', color: 'var(--ml-text)' }}>
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        wsConnected={wsConnected}
        telemetry={telemetry}
        onReleaseVram={handleReleaseVram}
        onReconnect={() => {
          setStartupError(null);
          setWsConnected(false);
          setJobs([]);
          setCompareJobIds([]);
          setSelectedJobId(null);
          connectWs();
          loadJobsAndCaps();
        }}
        releasingVram={releasingVram}
      />
      {startupError && <div role="alert" className="px-3 py-2 text-sm text-red-700 bg-red-50">{startupError}</div>}

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <JobSidebar
          capabilities={capabilities}
          jobs={jobs}
          selectedJobId={selectedJobId}
          compareJobIds={compareJobIds}
          onSelectJob={(id) => {
            setSelectedJobId(id);
          }}
          onToggleCompare={handleToggleCompare}
          onJobsChanged={refreshJobs}
        />

        <main className="flex-1 min-w-0 min-h-0 overflow-hidden bg-white">
          {activeTab === 'viewer' &&
            (selectedJobId ? (
              <div className="h-full grid grid-cols-12 min-h-0">
                <div className="col-span-8 xl:col-span-8 min-w-0 min-h-0 h-full">
                  <WebGL2HologramViewer
                    jobId={selectedJobId}
                    frames={frames}
                    frameIndex={frameIndex}
                    onFrameIndexChange={setFrameIndex}
                    zMm={zMm}
                    onZMmChange={setZMm}
                    particles={particles}
                    minConfidence={minConfidence}
                    onMinConfidenceChange={setMinConfidence}
                    selectedParticle={selectedParticle}
                    onSelectParticle={setSelectedParticle}
                    onParticleCreated={(p) => handleParticlesMutated(p)}
                  />
                </div>
                <div className="col-span-4 xl:col-span-4 min-w-0 min-h-0 h-full">
                  <FocusCurvePanel
                    jobId={selectedJobId}
                    frameIndex={frameIndex}
                    particles={particles}
                    minConfidence={minConfidence}
                    selectedParticle={selectedParticle}
                    onSelectParticle={setSelectedParticle}
                    onJumpToZ={(z) => setZMm(Number(z.toFixed(2)))}
                    onParticlesMutated={handleParticlesMutated}
                  />
                </div>
              </div>
            ) : (
              <div className="h-full flex flex-col">
                <div className="ml-toolstrip" />
                <div className="flex-1 flex flex-col items-center justify-center gap-3 px-6 text-center">
                  <img src="/app-icon.png" alt="" className="w-14 h-14" draggable={false} />
                  <div className="text-[15px] font-semibold">欢迎使用 HoloResNet Studio</div>
                  <p className="max-w-md text-[12px] leading-relaxed" style={{ color: 'var(--ml-text-2)' }}>
                    点击左侧「载入 MgCF4 基准 12 帧」并提交批处理任务，即可体验实时 GPU Z 轴角谱切片、PGA 物理可靠性门控热图、3D 颗粒云、单粒子聚焦曲线与论文级统计出图。
                  </p>
                </div>
                <div className="px-3 py-1.5 text-[12px] border-t" style={{ background: 'var(--ml-hint)', borderColor: 'var(--ml-line)' }}>
                  首次使用？请在左侧「新建批处理任务」中一键载入基准序列，然后点击「提交 GPU 批处理任务」。
                </div>
              </div>
            ))}

          {activeTab === 'cloud3d' && (
            <ParticleCloud3D
              jobId={selectedJobId}
              totalFrames={selectedJob?.completed_frames || selectedJob?.total_frames || 1}
              minConfidence={minConfidence}
              onMinConfidenceChange={setMinConfidence}
              refreshTick={particleRefreshTick}
            />
          )}

          {activeTab === 'analytics' && (
            <AnalyticsPanel
              jobs={jobs}
              compareJobIds={compareJobIds}
              onToggleCompare={handleToggleCompare}
              minConfidence={minConfidence}
              onMinConfidenceChange={setMinConfidence}
              refreshTick={particleRefreshTick}
            />
          )}

          {activeTab === 'suite' && (
            <BatchSuitePanel
              capabilities={capabilities}
              jobs={jobs}
              onOpenJobIn2D={(jid) => {
                setSelectedJobId(jid);
                setActiveTab('viewer');
              }}
              onOpenJobIn3D={(jid) => {
                setSelectedJobId(jid);
                setActiveTab('cloud3d');
              }}
              onCompareJobs={(jids) => {
                setCompareJobIds(jids);
                setActiveTab('analytics');
              }}
              onJobsChanged={refreshJobs}
            />
          )}
        </main>
      </div>

      {/* MATLAB-style status bar */}
      <footer className="ml-statusbar">
        <span className="ml-sb-item flex-1 min-w-0 truncate">{statusLeft}</span>
        {selectedJob && (
          <span className="ml-sb-item truncate max-w-[280px]" title={selectedJob.name}>
            任务: {selectedJob.name} ({STATUS_TEXT[selectedJob.status] ?? selectedJob.status})
          </span>
        )}
        {activeTab === 'viewer' && selectedJob && (
          <>
            <span className="ml-sb-item font-mono-num">
              帧 {curFramePos >= 0 ? curFramePos + 1 : 0}/{frames.length}
            </span>
            <span className="ml-sb-item font-mono-num">z = {zMm.toFixed(2)} mm</span>
            <span className="ml-sb-item font-mono-num">颗粒 {particles.length}</span>
          </>
        )}
        <span className="ml-sb-item font-mono-num">{telemetry?.gpu_name?.replace('NVIDIA GeForce ', '') ?? 'GPU —'}</span>
        <span className="ml-sb-item flex items-center gap-1.5">
          <span className={`w-2 h-2 ${wsConnected ? 'bg-[#2E9D3A]' : 'bg-[#C62828]'}`} />
          WebSocket {wsConnected ? '已连接' : '离线'}
        </span>
      </footer>
    </div>
  );
}
