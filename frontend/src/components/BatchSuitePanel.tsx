import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Archive,
  BarChart3,
  Box,
  CheckSquare,
  Download,
  FolderOpen,
  FolderSearch,
  HardDrive,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  ScanEye,
  Sparkles,
  Square,
  SquareX,
} from 'lucide-react';
import { api } from '../api/client';
import { NumericInput } from './NumericInput';
import type {
  BatchSuiteDetail,
  BatchSuiteDiscoverResponse,
  BatchSuiteSegment,
  JobSummary,
  SystemCapabilities,
} from '../api/types';

interface BatchSuitePanelProps {
  capabilities: SystemCapabilities | null;
  jobs: JobSummary[];
  onOpenJobIn2D: (jobId: string) => void;
  onOpenJobIn3D: (jobId: string) => void;
  onCompareJobs: (jobIds: string[]) => void;
  onJobsChanged: () => void;
}

const DEFAULT_TESTSET_DIR = String.raw`E:\Lab_data\测试集_18帧`;
const LAB_DATA_ROOT = String.raw`E:\Lab_data`;

const MODEL_CARDS: Array<{ id: string; title: string; tag: string; desc: string }> = [
  { id: 'planb_selective_sup', title: 'PlanB-Selective', tag: 'TRAIN-010 默认推荐', desc: '自适应选模子空间 · 最优 2D 背景重建' },
  { id: 'planb_nested_sup', title: 'PlanB-Nested', tag: 'TRAIN-010', desc: '连续有效秩 K_eff 子空间混合' },
  { id: 'planb_nested_selfsup', title: 'PlanB-SelfSup', tag: 'TRAIN-010', desc: '零真值自监督子空间混合' },
  { id: 'clean_pod4', title: 'Clean-LogPOD4', tag: 'TRAIN-010 新权重', desc: '粗检测总分第一 · 极速单槽' },
  { id: 'ortho_dual_pga', title: 'Ortho-Dual-PGA', tag: 'TRAIN-010 新权重', desc: '正交三槽 Simplex PGA · 最优轴向精度' },
  { id: 'holoresnet_v5_phys', title: 'v5 Phys', tag: 'TRAIN-007 对照', desc: '复数脊度基线 · step100 EMA' },
];

const STORAGE_MB_PER_FRAME: Record<'full' | 'balanced' | 'compact', number> = {
  full: 6.6,
  balanced: 1.1,
  compact: 0.22,
};

const STATUS_BADGE: Record<string, { label: string; style: React.CSSProperties }> = {
  queued: { label: '排队中', style: { background: '#F0F0F0', color: '#505050', borderColor: '#BDBDBD' } },
  running: { label: '推理中', style: { background: '#E1EEF9', color: '#005A9E', borderColor: '#8DB6DC' } },
  paused: { label: '已暂停', style: { background: '#FFF6DC', color: '#8A5A00', borderColor: '#E3C36A' } },
  completed: { label: '已完成', style: { background: '#E6F4E6', color: '#2E6B1F', borderColor: '#9CCB8C' } },
  cancelled: { label: '已取消', style: { background: '#F0F0F0', color: '#7A7A7A', borderColor: '#C8C8C8' } },
  failed: { label: '失败', style: { background: '#FBE9E9', color: '#A2142F', borderColor: '#E3A3A3' } },
};

export const BatchSuitePanel: React.FC<BatchSuitePanelProps> = ({
  capabilities,
  jobs,
  onOpenJobIn2D,
  onOpenJobIn3D,
  onCompareJobs,
  onJobsChanged,
}) => {
  const [subTab, setSubTab] = useState<'discover' | 'monitor'>('discover');

  // Discovery settings
  const [rootDir, setRootDir] = useState<string>(DEFAULT_TESTSET_DIR);
  const [maxFrameGap, setMaxFrameGap] = useState<number>(2);
  const [minSegFrames, setMinSegFrames] = useState<number>(3);
  const [maxFramesCap, setMaxFramesCap] = useState<string>('');
  const [sampleMode, setSampleMode] = useState<'center' | 'head' | 'stride'>('center');
  const [discovering, setDiscovering] = useState(false);
  const [picking, setPicking] = useState(false);
  const [discovered, setDiscovered] = useState<BatchSuiteDiscoverResponse | null>(null);
  const [segments, setSegments] = useState<BatchSuiteSegment[]>([]);
  const [selectedSegIds, setSelectedSegIds] = useState<Set<string>>(new Set());
  const [condFilter, setCondFilter] = useState<string>('ALL');

  // Model matrix & tunable diagnostic parameters
  const [suiteName, setSuiteName] = useState<string>('');
  const [selectedModels, setSelectedModels] = useState<string[]>(['planb_selective_sup', 'clean_pod4', 'ortho_dual_pga']);
  const [focusMode, setFocusMode] = useState<'learned' | 'particles'>('learned');
  const [v5BandMode, setV5BandMode] = useState<'auto' | 'native' | 'full100' | 'band_5cm' | 'stitch_2band'>('auto');
  const [v5ZMin, setV5ZMin] = useState<number>(30);
  const [v5ZMax, setV5ZMax] = useState<number>(80);
  const [substrateMode, setSubstrateMode] = useState<string>('auto');
  const [highFidelitySizing, setHighFidelitySizing] = useState<boolean>(true);
  const [complexPhysicalFocus, setComplexPhysicalFocus] = useState<boolean>(true);
  const [morphContourSizing, setMorphContourSizing] = useState<boolean>(true);
  const [largeParticleSootReview, setLargeParticleSootReview] = useState<boolean>(true);
  const [denseK600Enabled, setDenseK600Enabled] = useState<boolean>(false);
  const [denseScoreThreshold, setDenseScoreThreshold] = useState<number>(0.2);
  const [saveDiagnostics, setSaveDiagnostics] = useState<boolean>(true);
  const [storageProfile, setStorageProfile] = useState<'full' | 'balanced' | 'compact'>('balanced');
  const [scheduleOrder, setScheduleOrder] = useState<'by_model' | 'by_segment'>('by_segment');
  const [skipExisting, setSkipExisting] = useState<boolean>(true);

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  // Saved Suites Monitor
  const [suites, setSuites] = useState<BatchSuiteDetail[]>([]);
  const [activeSuiteId, setActiveSuiteId] = useState<string | null>(null);
  const [loadingSuites, setLoadingSuites] = useState(false);
  const [monitorBusy, setMonitorBusy] = useState(false);

  const refreshSuites = useCallback(async () => {
    setLoadingSuites(true);
    try {
      const list = await api.listBatchSuites();
      setSuites(list);
      setActiveSuiteId((cur) => cur || list[0]?.suite_id || null);
    } catch {
      // ignore
    } finally {
      setLoadingSuites(false);
    }
  }, []);

  useEffect(() => {
    refreshSuites();
  }, [refreshSuites]);

  // Refresh suite progress smoothly when jobs update while on monitor tab
  const jobsSig = useMemo(
    () => jobs.map((j) => `${j.job_id}:${j.status}:${j.completed_frames}`).join('|'),
    [jobs]
  );
  useEffect(() => {
    if (subTab === 'monitor' && activeSuiteId) {
      let cancelled = false;
      const timer = window.setTimeout(() => api
        .getBatchSuite(activeSuiteId)
        .then((detail) => {
          if (!cancelled) setSuites((prev) => prev.map((s) => (s.suite_id === detail.suite_id ? detail : s)));
        })
        .catch(() => {}), 400);
      return () => {
        cancelled = true;
        window.clearTimeout(timer);
      };
    }
  }, [jobsSig, subTab, activeSuiteId]);

  const runDiscover = async (targetDir?: string) => {
    const dir = (targetDir ?? rootDir).trim();
    if (!dir) {
      setErrorMsg('请先选择要扫描的根目录。');
      return;
    }
    setErrorMsg(null);
    setNoticeMsg(null);
    setDiscovering(true);
    try {
      const capNum = maxFramesCap.trim() ? Math.max(1, Number(maxFramesCap)) : null;
      const res = await api.discoverBatchSuite({
        root_dir: dir,
        max_frame_gap: Math.max(1, maxFrameGap),
        min_segment_frames: Math.max(1, minSegFrames),
        max_frames_per_segment: capNum && Number.isFinite(capNum) ? capNum : null,
        sample_mode: sampleMode,
      });
      setDiscovered(res);
      setSegments(res.segments);
      setSelectedSegIds(new Set(res.segments.map((s) => s.segment_id)));
      setCondFilter('ALL');
      setNoticeMsg(`扫描完成：发现 ${res.condition_count} 个工况、${res.segment_count} 段连续燃烧片段，共 ${res.total_frames} 帧。`);
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setDiscovering(false);
    }
  };

  const handlePickRoot = async () => {
    setPicking(true);
    setErrorMsg(null);
    try {
      const res = await api.pickDialog({
        mode: 'folder',
        initial_dir: LAB_DATA_ROOT,
        title: '选择批量实拍根目录（自动识别多级子文件夹与断帧片段）',
      });
      if (!res.cancelled && res.directory) {
        setRootDir(res.directory);
        await runDiscover(res.directory);
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setPicking(false);
    }
  };

  const conditions = useMemo(() => {
    const set = Array.from(new Set(segments.map((s) => s.condition)));
    return set;
  }, [segments]);

  const visibleSegments = useMemo(() => {
    if (condFilter === 'ALL') return segments;
    return segments.filter((s) => s.condition === condFilter);
  }, [segments, condFilter]);

  const selectedSegments = useMemo(
    () => segments.filter((s) => selectedSegIds.has(s.segment_id)),
    [segments, selectedSegIds]
  );

  const selectedFramesTotal = useMemo(
    () => selectedSegments.reduce((acc, s) => acc + s.frame_count, 0),
    [selectedSegments]
  );

  const totalPlannedJobs = selectedSegments.length * selectedModels.length;
  const totalPlannedFrames = selectedFramesTotal * selectedModels.length;
  const estDiskMb = totalPlannedFrames * STORAGE_MB_PER_FRAME[storageProfile];
  const estDiskGb = estDiskMb / 1024;
  const diskFreeGb = discovered?.disk_free_gb ?? 0;

  const toggleModel = (id: string) => {
    setSelectedModels((prev) => (prev.includes(id) ? prev.filter((m) => m !== id) : [...prev, id]));
  };

  const toggleSegment = (id: string) => {
    setSelectedSegIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const updateSegmentOptics = (segId: string, nextOptics: string) => {
    const nextCal = capabilities?.calibrations?.[nextOptics]?.[0] ?? null;
    setSegments((prev) =>
      prev.map((s) => (s.segment_id === segId ? { ...s, optics: nextOptics, lens_calibration: nextCal } : s))
    );
  };

  const handleSubmitSuite = async () => {
    if (selectedSegments.length === 0) {
      setErrorMsg('请至少勾选 1 个燃烧片段。');
      return;
    }
    if (selectedModels.length === 0) {
      setErrorMsg('请至少勾选 1 个推理模型。');
      return;
    }
    setErrorMsg(null);
    setNoticeMsg(null);
    setSubmitting(true);
    try {
      const created = await api.submitBatchSuite({
        name: suiteName.trim() || undefined,
        root_dir: rootDir.trim(),
        segments: selectedSegments.map((s) => ({
          segment_id: s.segment_id,
          condition: s.condition,
          segment_name: s.segment_name,
          display_name: s.display_name,
          directory: s.directory,
          optics: s.optics,
          lens_calibration: s.lens_calibration,
          images: s.images,
        })),
        pipelines: selectedModels,
        focus_mode: focusMode,
        substrate_mode: substrateMode,
        max_particles_per_frame: denseK600Enabled ? 600 : 350,
        b5_score_threshold: denseK600Enabled ? denseScoreThreshold : null,
        save_diagnostics: saveDiagnostics,
        high_fidelity_sizing: highFidelitySizing,
        complex_physical_focus: complexPhysicalFocus,
        morph_contour_sizing: morphContourSizing,
        large_particle_soot_review: largeParticleSootReview,
        v5_band_mode: v5BandMode,
        v5_z_min_mm: v5ZMin,
        v5_z_max_mm: v5ZMax,
        storage_profile: storageProfile,
        schedule_order: scheduleOrder,
        skip_existing: skipExisting,
      });
      setSuites((prev) => [created, ...prev.filter((x) => x.suite_id !== created.suite_id)]);
      setActiveSuiteId(created.suite_id);
      setSubTab('monitor');
      setNoticeMsg(
        `批量套件「${created.name}」已入队：共 ${created.total_jobs} 个任务（复用已完成 ${created.reused_jobs ?? 0} 个），单卡按序执行中，所有结果均可在 2D / 3D / 多批次出图中完整交互。`
      );
      onJobsChanged();
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const activeSuite = useMemo(
    () => suites.find((s) => s.suite_id === activeSuiteId) ?? suites[0] ?? null,
    [suites, activeSuiteId]
  );

  // Group suite jobs by segment display prefix `[cond/seg]` for one-click cross-model comparison
  const segmentJobGroups = useMemo(() => {
    if (!activeSuite) return [];
    const map = new Map<string, string[]>();
    for (const j of activeSuite.jobs) {
      const m = j.name.match(/^\[([^\]]+)\]/);
      const key = m ? m[1] : j.name;
      if (!map.has(key)) map.set(key, []);
      map.get(key)!.push(j.job_id);
    }
    return Array.from(map.entries()).filter(([, ids]) => ids.length >= 2);
  }, [activeSuite]);

  const handleCompactSuite = async (profile: 'balanced' | 'compact') => {
    if (!activeSuite) return;
    setMonitorBusy(true);
    setErrorMsg(null);
    try {
      const res = await api.compactBatchSuite(activeSuite.suite_id, profile);
      setSuites((prev) => prev.map((s) => (s.suite_id === res.suite.suite_id ? res.suite : s)));
      setNoticeMsg(`已压缩 ${res.compacted_jobs} 个任务（${profile}），释放磁盘空间 ${res.freed_mb.toFixed(1)} MB。`);
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setMonitorBusy(false);
    }
  };

  const handleCancelSuite = async () => {
    if (!activeSuite) return;
    setMonitorBusy(true);
    try {
      const res = await api.cancelBatchSuite(activeSuite.suite_id);
      setSuites((prev) => prev.map((s) => (s.suite_id === res.suite.suite_id ? res.suite : s)));
      setNoticeMsg(`已取消套件内 ${res.cancelled_jobs} 个未完成任务（已完成帧已保留，可随时续传）。`);
      onJobsChanged();
    } finally {
      setMonitorBusy(false);
    }
  };

  const handleExportSuiteSummary = async () => {
    if (!activeSuite) return;
    setMonitorBusy(true);
    try {
      const res = await api.exportSuiteSummaryDialog(activeSuite.suite_id);
      if (!res.cancelled && res.saved_path) {
        setNoticeMsg(`已导出套件总表 CSV → ${res.saved_path}`);
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setMonitorBusy(false);
    }
  };

  return (
    <div className="h-full flex flex-col overflow-hidden select-none" style={{ background: 'var(--ml-figure)' }}>
      {/* MATLAB Ribbon Toolstrip */}
      <div className="ml-toolstrip">
        {/* Group 1: Root Directory */}
        <div className="ml-group">
          <div className="ml-group-body">
            <button onClick={handlePickRoot} disabled={picking || discovering} className="ml-tool-lg">
              <FolderOpen className="w-5 h-5 text-[#0072BD]" />
              <span>{picking ? '打开中…' : '选根目录…'}</span>
            </button>
            <button
              onClick={() => {
                setRootDir(DEFAULT_TESTSET_DIR);
                runDiscover(DEFAULT_TESTSET_DIR);
              }}
              disabled={discovering}
              className="ml-tool-lg"
              title="一键扫描 E:\Lab_data\测试集_18帧 全部 13 工况 38 段"
            >
              <Sparkles className="w-5 h-5 text-[#D95319]" />
              <span>测试集_18帧</span>
            </button>
            <button onClick={() => runDiscover()} disabled={discovering} className="ml-tool-lg">
              {discovering ? <Loader2 className="w-5 h-5 animate-spin text-[#0072BD]" /> : <FolderSearch className="w-5 h-5 text-[#0072BD]" />}
              <span>扫描拆分</span>
            </button>
          </div>
          <div className="ml-group-label">实拍根目录</div>
        </div>

        {/* Group 2: Auto Frame-Gap Segment Splitting */}
        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1.5 text-[11px]">
                <span className="text-[#505050]" title="相邻两张图序号差值大于此值则自动拆分为新片段">
                  断帧阈值
                </span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={maxFrameGap}
                  onChange={(e) => setMaxFrameGap(Math.max(1, Number(e.target.value) || 2))}
                  className="ml-input w-[58px] !h-5 font-mono-num text-right"
                />
                <span className="text-[#505050] ml-1">最短帧</span>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={minSegFrames}
                  onChange={(e) => setMinSegFrames(Math.max(1, Number(e.target.value) || 3))}
                  className="ml-input w-[54px] !h-5 font-mono-num text-right"
                />
              </div>
              <div className="flex items-center gap-1.5 text-[11px]">
                <span className="text-[#505050]">单段上限</span>
                <input
                  type="number"
                  min={1}
                  max={2000}
                  placeholder="全部"
                  value={maxFramesCap}
                  onChange={(e) => setMaxFramesCap(e.target.value)}
                  className="ml-input w-[60px] !h-5 font-mono-num text-right"
                />
                <select
                  value={sampleMode}
                  onChange={(e) => setSampleMode(e.target.value as 'center' | 'head' | 'stride')}
                  className="ml-select !h-5 text-[11px]"
                >
                  <option value="center">居中截取</option>
                  <option value="head">前段截取</option>
                  <option value="stride">等距抽帧</option>
                </select>
              </div>
            </div>
          </div>
          <div className="ml-group-label">帧号自动切分规则</div>
        </div>

        {/* Group 3: Storage Profile & Scheduling */}
        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1.5 text-[11px]">
                <HardDrive className="w-3.5 h-3.5 text-[#0072BD]" />
                <span className="text-[#505050]">存储策略</span>
                <select
                  value={storageProfile}
                  onChange={(e) => setStorageProfile(e.target.value as 'full' | 'balanced' | 'compact')}
                  className="ml-select !h-5 text-[11px]"
                >
                  <option value="balanced">平衡 (推荐 · ~1.1MB/帧 · 省83%)</option>
                  <option value="compact">极致省空间 (~0.22MB/帧 · 省96%)</option>
                  <option value="full">完整归档 (~6.6MB/帧)</option>
                </select>
              </div>
              <div className="flex items-center gap-2 text-[11px]">
                <select
                  value={scheduleOrder}
                  onChange={(e) => setScheduleOrder(e.target.value as 'by_model' | 'by_segment')}
                  className="ml-select !h-5 text-[11px]"
                >
                  <option value="by_segment">按片段分组（共享帧特征缓存 · 极速推荐）</option>
                  <option value="by_model">按模型分组（逐模型跑完全部片段）</option>
                </select>
                <label className="ml-check text-[11px]">
                  <input type="checkbox" checked={skipExisting} onChange={(e) => setSkipExisting(e.target.checked)} />
                  <span>跳过已完成</span>
                </label>
              </div>
            </div>
          </div>
          <div className="ml-group-label">大批量存储与调度</div>
        </div>

        {/* Group 4: Execute */}
        <div className="ml-group">
          <div className="ml-group-body">
            <button
              onClick={handleSubmitSuite}
              disabled={submitting || totalPlannedJobs === 0}
              className="ml-tool-lg"
              style={
                totalPlannedJobs > 0
                  ? { background: '#E1EEF9', borderColor: '#0072BD', color: '#00457C' }
                  : undefined
              }
            >
              {submitting ? <Loader2 className="w-5 h-5 animate-spin text-[#0072BD]" /> : <Play className="w-5 h-5 text-[#2E7D32] fill-current" />}
              <span>启动 ({totalPlannedJobs}任务)</span>
            </button>
          </div>
          <div className="ml-group-label">批量执行</div>
        </div>
      </div>

      {/* Notices */}
      {errorMsg && (
        <div className="px-3 py-1 border-b text-[11px] flex items-center justify-between shrink-0" style={{ background: '#FBE9E9', borderColor: '#E3A3A3', color: '#A2142F' }}>
          <span className="truncate">{errorMsg}</span>
          <button onClick={() => setErrorMsg(null)} className="px-1 cursor-pointer">×</button>
        </div>
      )}
      {noticeMsg && (
        <div className="px-3 py-1 border-b text-[11px] flex items-center justify-between shrink-0" style={{ background: '#E6F4E6', borderColor: '#9CCB8C', color: '#2E6B1F' }}>
          <span className="truncate">{noticeMsg}</span>
          <button onClick={() => setNoticeMsg(null)} className="px-1 cursor-pointer">×</button>
        </div>
      )}

      {/* Sub-tabs Bar */}
      <div className="ml-doctabs justify-between pr-3 bg-[#E9E9E9] shrink-0">
        <div className="flex items-end">
          <button onClick={() => setSubTab('discover')} className={`ml-doctab ${subTab === 'discover' ? 'is-active' : ''}`}>
            <Layers className="w-3.5 h-3.5 text-[#0072BD]" />
            <span>1. 自动识别片段与诊断配置 ({selectedSegments.length}/{segments.length} 段)</span>
          </button>
          <button
            onClick={() => {
              setSubTab('monitor');
              refreshSuites();
            }}
            className={`ml-doctab ${subTab === 'monitor' ? 'is-active' : ''}`}
          >
            <BarChart3 className="w-3.5 h-3.5 text-[#2E7D32]" />
            <span>2. 套件执行监控与跨模型汇总 ({suites.length})</span>
          </button>
        </div>

        <div className="flex items-center gap-2 self-center text-[11px] font-mono-num">
          <span className="text-[#505050] truncate max-w-[360px]" title={rootDir}>
            根目录: {rootDir}
          </span>
        </div>
      </div>

      {/* Main Content */}
      {subTab === 'discover' ? (
        <div className="flex-1 min-h-0 grid grid-cols-12 gap-2.5 p-2.5 overflow-hidden">
          {/* Left 7 cols: Discovered Segments Table */}
          <div className="col-span-7 flex flex-col min-h-0 border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
            <div className="ml-panel-title-focus">
              <span>自动识别燃烧片段清单（多级目录 + 帧号断层自动拆分）</span>
              <span className="font-mono-num font-normal text-[11px] text-white/85">
                已选 {selectedSegments.length}/{segments.length} 段 · {selectedFramesTotal} 帧
              </span>
            </div>

            {/* Condition Filter Chips + Selection Actions */}
            <div className="px-2 py-1.5 bg-[#F7F7F7] border-b flex flex-wrap items-center gap-1.5 text-[11px]" style={{ borderColor: 'var(--ml-line)' }}>
              <input
                type="text"
                value={rootDir}
                onChange={(e) => setRootDir(e.target.value)}
                placeholder="输入根目录路径，如 E:\Lab_data\测试集_18帧"
                className="ml-input flex-1 min-w-[200px] font-mono-num !h-6 text-[11px]"
              />
              <button
                type="button"
                onClick={() => setSelectedSegIds(new Set(visibleSegments.map((s) => s.segment_id)))}
                className="ml-btn ml-btn-sm"
              >
                <CheckSquare className="w-3 h-3 text-[#0072BD]" /> 全选当前
              </button>
              <button
                type="button"
                onClick={() => {
                  const vis = new Set(visibleSegments.map((s) => s.segment_id));
                  setSelectedSegIds((prev) => new Set([...prev].filter((id) => !vis.has(id))));
                }}
                className="ml-btn ml-btn-sm"
              >
                <SquareX className="w-3 h-3 text-[#7a7a7a]" /> 清空当前
              </button>
            </div>

            {conditions.length > 1 && (
              <div className="px-2 py-1 bg-white border-b flex flex-wrap items-center gap-1 text-[10px]" style={{ borderColor: 'var(--ml-line)' }}>
                <span className="text-[#666] mr-1">工况筛选:</span>
                <button
                  onClick={() => setCondFilter('ALL')}
                  className="px-1.5 h-5 border cursor-pointer"
                  style={
                    condFilter === 'ALL'
                      ? { background: 'var(--ml-select)', borderColor: 'var(--ml-blue)', color: '#00457C' }
                      : { background: '#F8F8F8', borderColor: '#D0D0D0', color: '#505050' }
                  }
                >
                  全部 ({segments.length})
                </button>
                {conditions.map((c) => {
                  const cnt = segments.filter((s) => s.condition === c).length;
                  const selCnt = segments.filter((s) => s.condition === c && selectedSegIds.has(s.segment_id)).length;
                  return (
                    <button
                      key={c}
                      onClick={() => setCondFilter(c)}
                      className="px-1.5 h-5 border font-mono-num cursor-pointer"
                      style={
                        condFilter === c
                          ? { background: 'var(--ml-select)', borderColor: 'var(--ml-blue)', color: '#00457C' }
                          : { background: '#F8F8F8', borderColor: '#D0D0D0', color: '#505050' }
                      }
                    >
                      {c} ({selCnt}/{cnt})
                    </button>
                  );
                })}
              </div>
            )}

            <div className="flex-1 overflow-y-auto">
              {segments.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center px-6 py-12 text-[12px] text-[#7a7a7a] gap-2">
                  <FolderSearch className="w-8 h-8 text-[#B0B0B0]" />
                  <p>点击上方「测试集_18帧」或「选根目录…」即可自动递归识别所有子文件夹，并按图片帧序号断层自动拆分为独立燃烧片段。</p>
                </div>
              ) : (
                <table className="ml-table text-[11px]">
                  <thead>
                    <tr>
                      <th className="w-7 text-center">选</th>
                      <th>工况 / 片段</th>
                      <th className="font-mono-num">帧序号范围</th>
                      <th className="font-mono-num text-right">帧数</th>
                      <th>光学组</th>
                      <th className="font-mono-num">尺寸 / 位深</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleSegments.map((seg) => {
                      const checked = selectedSegIds.has(seg.segment_id);
                      return (
                        <tr key={seg.segment_id} className={checked ? 'bg-[#F8FBFF]' : 'opacity-65'}>
                          <td className="text-center">
                            <input type="checkbox" checked={checked} onChange={() => toggleSegment(seg.segment_id)} />
                          </td>
                          <td>
                            <div className="font-semibold text-[#212121] font-mono-num">{seg.condition}</div>
                            <div className="text-[10px] text-[#666] font-mono-num truncate max-w-[230px]" title={seg.directory}>
                              {seg.segment_name} · {seg.first_file}
                            </div>
                          </td>
                          <td className="font-mono-num text-[#505050]">
                            {seg.frame_start_num != null && seg.frame_end_num != null
                              ? `${seg.frame_start_num}–${seg.frame_end_num}`
                              : '顺序'}
                          </td>
                          <td className="font-mono-num text-right">
                            <strong>{seg.frame_count}</strong>
                            {seg.original_frame_count !== seg.frame_count && (
                              <span className="text-[10px] text-[#7a7a7a]">/{seg.original_frame_count}</span>
                            )}
                          </td>
                          <td>
                            <select
                              value={seg.optics}
                              onChange={(e) => updateSegmentOptics(seg.segment_id, e.target.value)}
                              className="ml-select !h-5 text-[10px] font-mono-num"
                              title={seg.optics_inferred ? '自动识别自路径/文件名' : '路径未含倍率标记，默认 CF4，请按需修正'}
                            >
                              {['CF2', 'CF3', 'CF4', 'CF5'].map((g) => (
                                <option key={g} value={g}>
                                  {g}
                                </option>
                              ))}
                            </select>
                          </td>
                          <td className="font-mono-num text-[10px] text-[#505050]">
                            {seg.image_shape ? `${seg.image_shape[1]}×${seg.image_shape[0]}` : '—'}
                            {seg.image_mode ? ` · ${seg.image_mode}` : ''}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>

          {/* Right 5 cols: Model Matrix + Diagnostic Params + Storage Budget */}
          <div className="col-span-5 flex flex-col min-h-0 gap-2.5 overflow-y-auto pr-0.5">
            {/* Model Matrix */}
            <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
              <div className="ml-panel-header">
                <span className="font-semibold">模型多选矩阵 (Models · 已选 {selectedModels.length})</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setSelectedModels(['planb_selective_sup', 'clean_pod4', 'ortho_dual_pga'])}
                    className="ml-btn ml-btn-sm text-[10px]"
                  >
                    3核心对比
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedModels(MODEL_CARDS.map((m) => m.id))}
                    className="ml-btn ml-btn-sm text-[10px]"
                  >
                    全选6模
                  </button>
                </div>
              </div>
              <div className="p-2 grid grid-cols-1 gap-1.5">
                {MODEL_CARDS.map((m) => {
                  const on = selectedModels.includes(m.id);
                  return (
                    <label
                      key={m.id}
                      className="flex items-start gap-2 px-2 py-1.5 border cursor-pointer"
                      style={
                        on
                          ? { background: '#EEF5FC', borderColor: '#0072BD' }
                          : { background: '#FAFAFA', borderColor: '#DCDCDC' }
                      }
                    >
                      <input type="checkbox" checked={on} onChange={() => toggleModel(m.id)} className="mt-0.5" />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-1 text-[11px]">
                          <span className="font-semibold text-[#1a1a1a]">{m.title}</span>
                          <span className="text-[10px] font-mono-num px-1 bg-white border border-[#D0D0D0] text-[#005A9E]">
                            {m.tag}
                          </span>
                        </div>
                        <div className="text-[10px] text-[#606060]">{m.desc}</div>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Tunable Diagnostic Parameters */}
            <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
              <div className="ml-panel-header">
                <span className="font-semibold">可调诊断与物理精修参数</span>
              </div>
              <div className="p-2.5 space-y-2 text-[11px]">
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="ml-label">套件名称（可选）</label>
                    <input
                      type="text"
                      value={suiteName}
                      onChange={(e) => setSuiteName(e.target.value)}
                      placeholder="自动命名"
                      className="ml-input w-full"
                    />
                  </div>
                  <div>
                    <label className="ml-label">聚焦模式 (Focus)</label>
                    <select value={focusMode} onChange={(e) => setFocusMode(e.target.value as 'learned' | 'particles')} className="ml-select w-full">
                      <option value="learned">learned · 模型直出（高速）</option>
                      <option value="particles">particles · 物理精聚焦</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="ml-label">深度工作带 (Depth Band)</label>
                    <select
                      value={v5BandMode}
                      onChange={(e) => setV5BandMode(e.target.value as 'auto' | 'native' | 'full100' | 'band_5cm' | 'stitch_2band')}
                      className="ml-select w-full"
                    >
                      <option value="auto">自动原生最佳带（推荐 · TRAIN-010 原生 / v5Phys 全量）</option>
                      <option value="native">倍率原生训练带（CF4:0–80 · CF5:0–30）</option>
                      <option value="full100">全量 0–100 mm（TRAIN-010 自动原生带）</option>
                      <option value="band_5cm">自定义子带筛选（原生推理+精准裁剪）</option>
                      <option value="stitch_2band">双 5 cm 拼接（v5Phys 原生 / TRAIN-010 2× 原生）</option>
                    </select>
                  </div>
                  <div>
                    <label className="ml-label">基底掩膜 (Substrate)</label>
                    <select value={substrateMode} onChange={(e) => setSubstrateMode(e.target.value)} className="ml-select w-full">
                      <option value="auto">auto · 自动追踪</option>
                      <option value="frame">frame · 首帧固定</option>
                      <option value="band">band · 边缘条带</option>
                      <option value="off">off · 关闭</option>
                    </select>
                  </div>
                </div>

                {v5BandMode === 'band_5cm' &&
                  selectedModels.some((m) => m !== 'holoresnet_v5_phys') && (
                    <div
                      className="px-2 py-1.5 border text-[10px] leading-snug"
                      style={{ background: '#EEF5FC', borderColor: '#B8D3EA', color: '#00457C' }}
                    >
                      ℹ TRAIN-009/010 模型在自定义子带下将自动使用原生满幅带推理并按 [z_min, z_max] 精确裁剪（避免 OOD 尺度框放大，且速度提升 2×）。若需探测 CF4 &gt; 80 mm 或 CF5 &gt; 30 mm 远场，请包含 v5 Phys。
                    </div>
                  )}

                {v5BandMode === 'band_5cm' && (
                  <div className="grid grid-cols-2 gap-2 p-1.5 bg-[#F5F9FD] border border-[#B8D3EA]">
                    <div>
                      <label className="ml-label">z_min (mm)</label>
                      <input type="number" min={0} max={90} step={5} value={v5ZMin} onChange={(e) => setV5ZMin(Number(e.target.value))} className="ml-input w-full font-mono-num" />
                    </div>
                    <div>
                      <label className="ml-label">z_max (mm)</label>
                      <input type="number" min={10} max={100} step={5} value={v5ZMax} onChange={(e) => setV5ZMax(Number(e.target.value))} className="ml-input w-full font-mono-num" />
                    </div>
                  </div>
                )}

                <div className="space-y-1.5 pt-1 border-t" style={{ borderColor: 'var(--ml-line)' }}>
                  <label className="ml-check">
                    <input type="checkbox" checked={highFidelitySizing} onChange={(e) => setHighFidelitySizing(e.target.checked)} />
                    <span>最高保真全幅角谱定径（大景深无截断）</span>
                  </label>
                  <label className="ml-check">
                    <input type="checkbox" checked={largeParticleSootReview} onChange={(e) => setLargeParticleSootReview(e.target.checked)} />
                    <span>大颗粒防烟炱物理复查 (ALGO-003 LP-SRV v2 · ≥100 μm)</span>
                  </label>
                  {focusMode === 'particles' && (
                    <>
                      <label className="ml-check">
                        <input type="checkbox" checked={complexPhysicalFocus} onChange={(e) => setComplexPhysicalFocus(e.target.checked)} />
                        <span>复数波前共识精对焦 (ALGO-004 v2 · 0–100 mm)</span>
                      </label>
                      <label className="ml-check">
                        <input
                          type="checkbox"
                          checked={morphContourSizing}
                          disabled={!complexPhysicalFocus}
                          onChange={(e) => setMorphContourSizing(e.target.checked)}
                        />
                        <span>全形态亚像素 FWHM 分割 (ALGO-005 S3 v2)</span>
                      </label>
                    </>
                  )}
                  <div className="flex items-center justify-between gap-2">
                    <label className="ml-check">
                      <input type="checkbox" checked={denseK600Enabled} onChange={(e) => setDenseK600Enabled(e.target.checked)} />
                      <span>密集场解锁 K=600 (Conf ≥)</span>
                    </label>
                    {denseK600Enabled && (
                      <NumericInput
                        min={0.05}
                        max={0.95}
                        step={0.05}
                        decimals={2}
                        value={denseScoreThreshold}
                        onChange={setDenseScoreThreshold}
                        className="ml-input w-[64px] !h-5 font-mono-num text-right"
                      />
                    )}
                  </div>
                  <label className="ml-check">
                    <input type="checkbox" checked={saveDiagnostics} onChange={(e) => setSaveDiagnostics(e.target.checked)} />
                    <span>保存可解释诊断热图 (K_eff / α_pod / focus_attn)</span>
                  </label>
                </div>
              </div>
            </div>

            {/* Storage Budget Card */}
            <div className="border bg-white p-2.5 space-y-1.5 text-[11px]" style={{ borderColor: 'var(--ml-line-strong)' }}>
              <div className="flex items-center justify-between font-semibold text-[#00457C]">
                <span className="flex items-center gap-1.5">
                  <HardDrive className="w-3.5 h-3.5" /> 存储容量与耗时预估
                </span>
                <span className="font-mono-num text-[10px] text-[#505050]">
                  磁盘剩余 {diskFreeGb > 0 ? `${diskFreeGb.toFixed(1)} GB` : '—'}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1.5 font-mono-num text-center">
                <div className="p-1.5 bg-[#F7F9FC] border border-[#D8E5F2]">
                  <div className="text-[10px] text-[#666] font-sans">计划任务</div>
                  <div className="font-semibold text-[#005A9E]">{totalPlannedJobs} 个</div>
                </div>
                <div className="p-1.5 bg-[#F7F9FC] border border-[#D8E5F2]">
                  <div className="text-[10px] text-[#666] font-sans">总推理帧数</div>
                  <div className="font-semibold text-[#212121]">{totalPlannedFrames} 帧</div>
                </div>
                <div className="p-1.5 bg-[#F7F9FC] border border-[#D8E5F2]">
                  <div className="text-[10px] text-[#666] font-sans">预计占盘 ({storageProfile})</div>
                  <div className={`font-semibold ${diskFreeGb > 0 && estDiskGb > diskFreeGb * 0.8 ? 'text-[#A2142F]' : 'text-[#2E6B1F]'}`}>
                    {estDiskGb >= 1 ? `${estDiskGb.toFixed(2)} GB` : `${estDiskMb.toFixed(0)} MB`}
                  </div>
                </div>
              </div>
              <div className="text-[10px] text-[#666] leading-relaxed">
                对比：同批帧数若用 <span className="font-mono-num">Full</span> 约需{' '}
                <strong>{((totalPlannedFrames * 6.6) / 1024).toFixed(2)} GB</strong>，当前{' '}
                <strong className="text-[#005A9E]">{storageProfile}</strong> 模式仅需{' '}
                <strong>{estDiskGb >= 1 ? `${estDiskGb.toFixed(2)} GB` : `${estDiskMb.toFixed(0)} MB`}</strong>（原始图像仅存路径引用、永不拷贝，2D 实时 Z 切片/聚焦曲线/3D/多批次出图 100% 保留）。
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* Sub-tab 2: Suite Monitor & Cross-Model Summary */
        <div className="flex-1 min-h-0 flex flex-col p-2.5 gap-2.5 overflow-hidden">
          {/* Suite Picker & Actions Bar */}
          <div className="border bg-white px-3 py-2 flex flex-wrap items-center gap-2 text-[11px] shrink-0" style={{ borderColor: 'var(--ml-line-strong)' }}>
            <span className="font-semibold text-[#262626]">选择套件:</span>
            <select
              value={activeSuite?.suite_id ?? ''}
              onChange={(e) => setActiveSuiteId(e.target.value)}
              className="ml-select min-w-[280px] font-mono-num"
            >
              {suites.length === 0 && <option value="">暂无已创建的批量套件</option>}
              {suites.map((s) => (
                <option key={s.suite_id} value={s.suite_id}>
                  {s.name} · {s.status_counts.completed ?? 0}/{s.total_jobs} 完成 ({s.disk_used_mb.toFixed(0)} MB)
                </option>
              ))}
            </select>
            <button onClick={refreshSuites} disabled={loadingSuites} className="ml-btn ml-btn-sm">
              <RefreshCw className={`w-3 h-3 ${loadingSuites ? 'animate-spin' : ''}`} /> 刷新
            </button>
            {activeSuite && (
              <>
                <span className="font-mono-num px-2 py-0.5 bg-[#EEF5FC] border border-[#B8D3EA] text-[#00457C]">
                  进度 {activeSuite.completed_frames}/{activeSuite.total_frames} 帧 ({activeSuite.progress_percent.toFixed(1)}%) · 占盘 {activeSuite.disk_used_mb.toFixed(1)} MB
                </span>
                <div className="ml-auto flex items-center gap-1.5">
                  <button
                    onClick={() => handleCompactSuite('balanced')}
                    disabled={monitorBusy}
                    className="ml-btn ml-btn-sm"
                    title="将已完成任务压缩至 Balanced 模式（保留全部诊断热图）"
                  >
                    <Archive className="w-3 h-3 text-[#0072BD]" /> 瘦身(平衡)
                  </button>
                  <button
                    onClick={() => handleCompactSuite('compact')}
                    disabled={monitorBusy}
                    className="ml-btn ml-btn-sm"
                    title="将已完成任务压缩至 Compact 模式（释放最大磁盘空间）"
                  >
                    <Archive className="w-3 h-3 text-[#D95319]" /> 瘦身(极致)
                  </button>
                  <button onClick={handleExportSuiteSummary} disabled={monitorBusy} className="ml-btn ml-btn-sm ml-btn-primary">
                    <Download className="w-3 h-3" /> 导出套件总表 CSV
                  </button>
                  <button
                    onClick={handleCancelSuite}
                    disabled={monitorBusy}
                    className="ml-btn ml-btn-sm"
                    style={{ borderColor: '#E3A3A3', color: '#A2142F' }}
                  >
                    <Square className="w-3 h-3" /> 停止未完成
                  </button>
                </div>
              </>
            )}
          </div>

          {/* One-Click Cross-Model Segment Compare Strip */}
          {segmentJobGroups.length > 0 && (
            <div className="border bg-white px-3 py-1.5 flex flex-wrap items-center gap-1.5 text-[11px] shrink-0" style={{ borderColor: 'var(--ml-line-strong)' }}>
              <span className="font-semibold text-[#7E2F8E]">同片段一键多模型对比:</span>
              {segmentJobGroups.map(([segLabel, ids]) => (
                <button
                  key={segLabel}
                  onClick={() => onCompareJobs(ids)}
                  className="px-2 h-5 border font-mono-num text-[10px] hover:bg-[#F3EAF6] cursor-pointer"
                  style={{ borderColor: '#C9A6D3', color: '#5E226B', background: '#FAF5FC' }}
                  title={`在「多批次统计出图」中同时对比该片段的 ${ids.length} 个模型结果`}
                >
                  {segLabel} ({ids.length}模)
                </button>
              ))}
            </div>
          )}

          {/* Jobs Table */}
          <div className="flex-1 min-h-0 border bg-white flex flex-col overflow-hidden" style={{ borderColor: 'var(--ml-line-strong)' }}>
            <div className="ml-panel-title-focus">
              <span>套件内任务结果明细（点击即可进入 2D 诊断 / 3D 颗粒云 / 统计对比）</span>
              {activeSuite && (
                <span className="font-mono-num font-normal text-[11px] text-white/85">
                  完成 {activeSuite.status_counts.completed ?? 0} · 运行 {activeSuite.status_counts.running ?? 0} · 排队 {activeSuite.status_counts.queued ?? 0} · 失败 {activeSuite.status_counts.failed ?? 0}
                </span>
              )}
            </div>
            <div className="flex-1 overflow-y-auto">
              {!activeSuite || activeSuite.jobs.length === 0 ? (
                <div className="h-full flex items-center justify-center text-[12px] text-[#7a7a7a]">
                  尚未启动批量套件，请在「1. 自动识别片段与诊断配置」中扫描并提交。
                </div>
              ) : (
                <table className="ml-table font-mono-num text-[11px]">
                  <thead>
                    <tr>
                      <th className="font-sans">任务名称（片段 × 模型）</th>
                      <th className="font-sans">状态</th>
                      <th>光学</th>
                      <th>帧进度</th>
                      <th>颗粒 / 定径</th>
                      <th>D50 (μm)</th>
                      <th>SMD (μm)</th>
                      <th>占盘 (MB)</th>
                      <th className="font-sans">交互查看</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeSuite.jobs.map((j) => {
                      const st = STATUS_BADGE[j.status] ?? STATUS_BADGE.queued;
                      return (
                        <tr key={j.job_id}>
                          <td className="font-sans font-medium text-[#212121]">{j.name}</td>
                          <td>
                            <span className="ml-tag font-sans" style={st.style}>
                              {st.label}
                            </span>
                          </td>
                          <td>{j.optics}</td>
                          <td>
                            {j.completed_frames}/{j.total_frames}
                          </td>
                          <td>
                            {j.particle_count} / <strong className="text-[#2E6B1F]">{j.sized_particle_count}</strong>
                          </td>
                          <td>{j.d50_um != null ? j.d50_um.toFixed(1) : '—'}</td>
                          <td className="text-[#005A9E] font-semibold">{j.smd_d32_um != null ? j.smd_d32_um.toFixed(1) : '—'}</td>
                          <td>{j.disk_mb != null ? j.disk_mb.toFixed(1) : '—'}</td>
                          <td>
                            <div className="flex items-center gap-1">
                              <button
                                onClick={() => onOpenJobIn2D(j.job_id)}
                                disabled={j.completed_frames === 0}
                                className="ml-btn ml-btn-sm"
                                title="在 2D 重建与诊断视图打开（实时 Z 切片、热图、单粒子聚焦、手动复核/撤销）"
                              >
                                <ScanEye className="w-3 h-3 text-[#0072BD]" /> 2D
                              </button>
                              <button
                                onClick={() => onOpenJobIn3D(j.job_id)}
                                disabled={j.completed_frames === 0}
                                className="ml-btn ml-btn-sm"
                                title="在 3D 颗粒云与轨迹视窗打开"
                              >
                                <Box className="w-3 h-3 text-[#2E7D32]" /> 3D
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
