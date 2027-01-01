import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUp,
  ChevronDown,
  ChevronRight,
  Download,
  Folder,
  FolderOpen,
  FolderSearch,
  Images,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import { NumericInput } from './NumericInput';
import type {
  DirectoryBrowseResponse,
  JobCreateRequest,
  JobSummary,
  SequenceScanResponse,
  SystemCapabilities,
} from '../api/types';

interface JobSidebarProps {
  capabilities: SystemCapabilities | null;
  jobs: JobSummary[];
  selectedJobId: string | null;
  compareJobIds: string[];
  onSelectJob: (jobId: string) => void;
  onToggleCompare: (jobId: string) => void;
  onJobsChanged: () => void;
}

const LAB_DATA_ROOT = String.raw`E:\Lab_data`;
const DEMO_DIR = String.raw`E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4`;
const DEMO_MASK_REF = String.raw`E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4\MgCF4-1400.tiff`;

const PIPELINE_LABELS: Record<string, string> = {
  planb_selective_sup: 'PlanB-Selective（TRAIN-010 推荐 · 自适应选模子空间/最优2D背景）',
  planb_nested_sup: 'PlanB-Nested（TRAIN-010 · 连续有效秩 K_eff 子空间）',
  planb_nested_selfsup: 'PlanB-SelfSup（TRAIN-010 · 零真值自监督子空间）',
  clean_pod4: 'Clean-LogPOD4（TRAIN-010 新权重 · 粗检测总分第一/极速单槽）',
  ortho_dual_pga: 'Ortho-Dual-PGA（TRAIN-010 新权重 · 正交三槽/最优轴向精度）',
  holoresnet_v5_phys: 'v5 Phys（TRAIN-007 对照 · 复数脊度+5cm带）',
  // Backward-compatible labels for historical DuckDB job records
  holoresnet_v4_dual_pga: 'v4 Dual-PGA（兼容别名 → Ortho-Dual-PGA）',
  holoresnet_b5: 'B5 Step600（兼容别名 → Clean-LogPOD4）',
  holoresnet_v4_raw_only: 'v4 Raw-Only（已退役 → Clean-LogPOD4）',
};

const V5_BAND_PIPELINES = new Set([
  'planb_selective_sup',
  'planb_nested_sup',
  'planb_nested_selfsup',
  'clean_pod4',
  'ortho_dual_pga',
  'holoresnet_v5_phys',
]);

/** Square MATLAB-like status tags: light fill, dark text, 1px border. */
const STATUS_STYLE: Record<string, { label: string; style: React.CSSProperties }> = {
  queued: { label: '排队中', style: { background: '#F0F0F0', color: '#505050', borderColor: '#BDBDBD' } },
  running: { label: '推理中', style: { background: '#E1EEF9', color: '#005A9E', borderColor: '#8DB6DC' } },
  paused: { label: '已暂停', style: { background: '#FFF6DC', color: '#8A5A00', borderColor: '#E3C36A' } },
  completed: { label: '已完成', style: { background: '#E6F4E6', color: '#2E6B1F', borderColor: '#9CCB8C' } },
  cancelled: { label: '已取消', style: { background: '#F0F0F0', color: '#7A7A7A', borderColor: '#C8C8C8' } },
  failed: { label: '失败', style: { background: '#FBE9E9', color: '#A2142F', borderColor: '#E3A3A3' } },
};

function shortPathLabel(dir: string, explicitCount?: number): string {
  if (!dir) return '点击选择被测目标（默认 E:\\Lab_data）…';
  const parts = dir.replace(/[\\/]+$/, '').split(/[\\/]/).filter(Boolean);
  const tail = parts.length >= 2 ? parts.slice(-2).join('\\') : parts[0] || dir;
  return explicitCount ? `${tail}（自选 ${explicitCount} 帧）` : tail;
}

export const JobSidebar: React.FC<JobSidebarProps> = ({
  capabilities,
  jobs,
  selectedJobId,
  compareJobIds,
  onSelectJob,
  onToggleCompare,
  onJobsChanged,
}) => {
  const [formOpen, setFormOpen] = useState(true);
  const [queueOpen, setQueueOpen] = useState(true);
  const [pickerMenuOpen, setPickerMenuOpen] = useState(false);
  const [filterOpen, setFilterOpen] = useState(false);
  const pickerRef = useRef<HTMLDivElement>(null);

  const [targetSourceMode, setTargetSourceMode] = useState<'folder' | 'files'>('folder');
  const [directory, setDirectory] = useState('');
  const [pattern, setPattern] = useState('*');
  const [startIndex, setStartIndex] = useState(0);
  const [frameCount, setFrameCount] = useState(12);
  const [scanResult, setScanResult] = useState<SequenceScanResponse | null>(null);
  const [scanning, setScanning] = useState(false);
  const [picking, setPicking] = useState(false);

  const [browseData, setBrowseData] = useState<DirectoryBrowseResponse | null>(null);
  const [browseLoading, setBrowseLoading] = useState(false);

  const [jobName, setJobName] = useState('');
  const [pipeline, setPipeline] = useState('planb_selective_sup');
  const [v5BandMode, setV5BandMode] = useState<'auto' | 'native' | 'full100' | 'band_5cm' | 'stitch_2band'>('auto');
  const [v5ZMin, setV5ZMin] = useState(30);
  const [v5ZMax, setV5ZMax] = useState(80);
  const [optics, setOptics] = useState('CF4');
  const [calibration, setCalibration] = useState('');
  const [focusMode, setFocusMode] = useState<'learned' | 'particles'>('learned');
  const [substrateMode, setSubstrateMode] = useState('auto');
  const [maskReference, setMaskReference] = useState('');
  const [saveDiagnostics, setSaveDiagnostics] = useState(true);
  const [highFidelitySizing, setHighFidelitySizing] = useState(true);
  const [complexPhysicalFocus, setComplexPhysicalFocus] = useState(true);
  const [morphContourSizing, setMorphContourSizing] = useState(true);
  const [largeParticleSootReview, setLargeParticleSootReview] = useState(true);
  const [denseK600Enabled, setDenseK600Enabled] = useState(false);
  const [denseScoreThreshold, setDenseScoreThreshold] = useState(0.2);
  const [storageProfile, setStorageProfile] = useState<'full' | 'balanced' | 'compact'>('balanced');
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [saveMenuJobId, setSaveMenuJobId] = useState<string | null>(null);
  const [savingJobId, setSavingJobId] = useState<string | null>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [lastSaveDir, setLastSaveDir] = useState<string | null>(() => {
    try {
      return window.localStorage.getItem('holoresnet_last_save_dir');
    } catch {
      return null;
    }
  });

  const availableCalibs = useMemo(() => {
    return capabilities?.calibrations?.[optics] ?? [];
  }, [capabilities, optics]);

  // Keep calibration strictly synchronized with the active optical group so a stale
  // calibration path from another group (e.g. CF4) can never leak into a CF3 job.
  useEffect(() => {
    if (!capabilities) return;
    if (calibration && !availableCalibs.includes(calibration)) {
      setCalibration(availableCalibs[0] ?? '');
    }
  }, [capabilities, optics, availableCalibs, calibration]);

  // Close dropdown menus on outside click
  useEffect(() => {
    if (!pickerMenuOpen && !saveMenuJobId) return;
    const onDocClick = (e: MouseEvent) => {
      if (pickerMenuOpen && pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
        setPickerMenuOpen(false);
      }
      if (saveMenuJobId) {
        setSaveMenuJobId(null);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, [pickerMenuOpen, saveMenuJobId]);

  const loadBrowseDir = async (dirPath?: string) => {
    setBrowseLoading(true);
    try {
      const res = await api.browseDirectory(dirPath || LAB_DATA_ROOT);
      setBrowseData(res);
    } catch {
      // ignore browse error if E:\Lab_data unavailable
    } finally {
      setBrowseLoading(false);
    }
  };

  const applyInferredOptics = (inferred: string | null | undefined): string => {
    if (!inferred) return optics;
    setOptics(inferred);
    const nextCal = capabilities?.calibrations?.[inferred]?.[0] ?? '';
    setCalibration(nextCal);
    return inferred;
  };

  const inferOpticsLocal = (dirPath: string): string | null => {
    const up = dirPath.toUpperCase();
    for (const g of ['CF5', 'CF4', 'CF3', 'CF2']) {
      if (up.includes(g)) return g;
    }
    return null;
  };

  const scanFolderWith = async (
    targetDir: string,
    targetPattern: string,
    targetStart: number,
    targetLimit: number,
    opts?: { regex?: string | null; keepMaskRef?: boolean; opticsOverride?: string }
  ) => {
    setErrorMsg(null);
    setScanning(true);
    try {
      const res = await api.scanSequence({
        directory: targetDir.trim(),
        pattern: targetPattern.trim() || '*',
        regex: opts?.regex ?? null,
        sort_by: 'natural',
        start_index: Math.max(0, targetStart),
        limit: Math.max(1, Math.min(500, targetLimit)),
      });
      setScanResult(res);
      if (!opts?.keepMaskRef) {
        setMaskReference('');
      }
      const targetOptics = opts?.opticsOverride ?? optics;
      const targetCalibs = capabilities?.calibrations?.[targetOptics] ?? [];
      setCalibration((prev) => {
        if (prev && targetCalibs.includes(prev)) return prev;
        return targetCalibs[0] ?? '';
      });
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setScanning(false);
    }
  };

  const handleScan = async () => {
    if (!directory.trim()) {
      setErrorMsg('请先点击「被测目标」选择文件夹或图像文件。');
      return;
    }
    setTargetSourceMode('folder');
    await scanFolderWith(directory, pattern, startIndex, frameCount);
  };

  const handleOpenPickerMenu = () => {
    const next = !pickerMenuOpen;
    setPickerMenuOpen(next);
    if (next && !browseData) {
      loadBrowseDir(LAB_DATA_ROOT);
    }
  };

  const handlePickFromExplorer = async (mode: 'folder' | 'files') => {
    setPickerMenuOpen(false);
    setErrorMsg(null);
    setPicking(true);
    try {
      const res = await api.pickDialog({
        mode,
        initial_dir: LAB_DATA_ROOT,
        title: mode === 'folder' ? '选择被测全息图文件夹 (E:\\Lab_data)' : '选择被测全息图图像（可多选，E:\\Lab_data）',
      });
      if (res.cancelled) return;

      const nextDir = res.directory || '';
      setDirectory(nextDir);
      setMaskReference('');
      const resolvedOptics = applyInferredOptics(res.inferred_optics);

      if (mode === 'folder' && nextDir) {
        setTargetSourceMode('folder');
        const pat = res.inferred_pattern || '*';
        setPattern(pat);
        setStartIndex(0);
        const autoLimit = Math.min(Math.max(1, frameCount), Math.max(1, res.files.length || frameCount));
        await scanFolderWith(nextDir, pat, 0, autoLimit, { opticsOverride: resolvedOptics });
      } else if (mode === 'files' && res.files.length > 0) {
        setTargetSourceMode('files');
        setPattern('*');
        setStartIndex(0);
        setFrameCount(res.files.length);
        setScanResult({
          directory: nextDir,
          total_matched: res.files.length,
          returned: res.files.length,
          images: res.files,
          first_image_shape: res.first_image_shape,
          detected_calibrations: [],
        });
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setPicking(false);
    }
  };

  const handleSelectQuickDir = async (dirPath: string) => {
    setPickerMenuOpen(false);
    setTargetSourceMode('folder');
    setDirectory(dirPath);
    setPattern('*');
    setStartIndex(0);
    setMaskReference('');
    const resolvedOptics = applyInferredOptics(inferOpticsLocal(dirPath));
    await scanFolderWith(dirPath, '*', 0, frameCount, { opticsOverride: resolvedOptics });
  };

  const handleFillMgCF4Preset = async () => {
    setPickerMenuOpen(false);
    setTargetSourceMode('folder');
    setDirectory(DEMO_DIR);
    setPattern('MgCF4-*.tiff');
    setStartIndex(0);
    setFrameCount(12);
    setOptics('CF4');
    setMaskReference(DEMO_MASK_REF);
    const cf4Calib =
      capabilities?.calibrations?.CF4?.find((p) => p.includes('run_002')) || capabilities?.calibrations?.CF4?.[0] || '';
    setCalibration(cf4Calib);
    await scanFolderWith(DEMO_DIR, 'MgCF4-*.tiff', 0, 12, {
      regex: String.raw`MgCF4-(173[5-9]|174[0-6])\.tiff$`,
      keepMaskRef: true,
      opticsOverride: 'CF4',
    });
  };

  const handleSubmit = async () => {
    if (!scanResult || scanResult.images.length === 0) {
      setErrorMsg('请先点击「选择被测目标」选择有效全息图文件夹或图像文件。');
      return;
    }
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const trimmedCal = calibration.trim();
      const effectiveCalibration =
        trimmedCal && (availableCalibs.length === 0 || availableCalibs.includes(trimmedCal))
          ? trimmedCal
          : null;
      const req: JobCreateRequest = {
        name: jobName.trim() || undefined,
        pipeline,
        optics,
        lens_calibration: effectiveCalibration,
        images: scanResult.images,
        substrate_mode: substrateMode,
        mask_reference: substrateMode !== 'off' && maskReference.trim() ? maskReference.trim() : null,
        max_particles_per_frame: denseK600Enabled ? 600 : 350,
        b5_score_threshold: denseK600Enabled ? denseScoreThreshold : null,
        physical_focus: {
          mode: focusMode,
          start_mm: V5_BAND_PIPELINES.has(pipeline) && v5BandMode === 'band_5cm' ? Math.max(0, v5ZMin) : 0.0,
          stop_mm:
            V5_BAND_PIPELINES.has(pipeline) && v5BandMode === 'band_5cm'
              ? Math.min(100, Math.max(v5ZMin + 5, v5ZMax))
              : focusMode === 'particles' && complexPhysicalFocus
                ? 100.0
                : 80.0,
          coarse_step_mm: 1.0,
          fine_step_mm: 0.1,
          detector_confidence: 0.05,
        },
        save_diagnostics: saveDiagnostics,
        high_fidelity_sizing: highFidelitySizing,
        complex_physical_focus: complexPhysicalFocus,
        morph_contour_sizing: morphContourSizing,
        large_particle_soot_review: largeParticleSootReview,
        v5_band_mode: v5BandMode,
        v5_z_min_mm: v5ZMin,
        v5_z_max_mm: v5ZMax,
        storage_profile: storageProfile,
      };
      const created = await api.createJob(req);
      onSelectJob(created.job_id);
      onJobsChanged();
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleAction = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
      onJobsChanged();
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  };

  const handleSaveJobArtifact = async (
    jobId: string,
    artifact: 'all_bundle' | 'csv' | 'parquet' | 'batch_summary' | 'hybrid_summary' | 'run_manifest'
  ) => {
    setSaveMenuJobId(null);
    setErrorMsg(null);
    setSaveNotice(null);
    setSavingJobId(jobId);
    try {
      const res = await api.saveJobDialog(jobId, {
        artifact,
        initial_dir: lastSaveDir,
      });
      if (!res.cancelled && res.saved_path) {
        const dirGuess = artifact === 'all_bundle' ? res.saved_path.replace(/[\\/][^\\/]+$/, '') : res.saved_path.replace(/[\\/][^\\/]+$/, '');
        if (dirGuess) {
          setLastSaveDir(dirGuess);
          try {
            window.localStorage.setItem('holoresnet_last_save_dir', dirGuess);
          } catch {
            // ignore storage errors
          }
        }
        setSaveNotice(`已保存（${res.files_saved} 个文件）→ ${res.saved_path}`);
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSavingJobId(null);
    }
  };

  const Chevron = ({ open }: { open: boolean }) =>
    open ? <ChevronDown className="w-3.5 h-3.5 text-[#505050]" /> : <ChevronRight className="w-3.5 h-3.5 text-[#505050]" />;

  return (
    <aside
      className="w-[330px] shrink-0 flex flex-col h-full overflow-hidden border-r"
      style={{ background: 'var(--ml-toolstrip)', borderColor: 'var(--ml-line-strong)' }}
    >
      {/* ===== Panel: New Batch Job ===== */}
      <div className="shrink-0 flex flex-col border-b" style={{ borderColor: 'var(--ml-line-strong)' }}>
        <div className="ml-panel-header cursor-pointer hover:bg-[#F7F7F7]" onClick={() => setFormOpen((v) => !v)}>
          <span className="flex items-center gap-1">
            <Chevron open={formOpen} />
            新建批处理任务 <span className="text-[#7a7a7a]">(Batch Job)</span>
          </span>
        </div>

        {formOpen && (
          <div className="px-2.5 py-2 space-y-2 max-h-[56vh] overflow-y-auto">
            {/* Target Data Dropdown Selector */}
            <div ref={pickerRef} className="relative">
              <div className="flex items-end justify-between gap-2 mb-1">
                <span className="ml-label !mb-0">被测目标 (Target Data)</span>
                <button
                  type="button"
                  onClick={() => setFilterOpen((v) => !v)}
                  className="text-[11px] text-[#505050] hover:text-[#0072BD] flex items-center gap-0.5 cursor-pointer"
                  title="展开或收起通配符与帧范围筛选"
                >
                  <SlidersHorizontal className="w-3 h-3" />
                  <span>{filterOpen ? '收起筛选' : '帧范围筛选'}</span>
                </button>
              </div>

              <button
                type="button"
                onClick={handleOpenPickerMenu}
                disabled={picking || scanning}
                className="ml-btn w-full !h-7 justify-between px-2 text-left"
                title={directory || '点击打开下拉菜单并在 E:\\Lab_data 文件浏览器中选择'}
              >
                <span className="flex items-center gap-1.5 min-w-0 flex-1">
                  <FolderOpen className="w-3.5 h-3.5 text-[#0072BD] shrink-0" />
                  <span className="truncate font-mono-num text-[11px]">
                    {picking
                      ? '正在打开文件浏览器 (E:\\Lab_data)...'
                      : scanning
                        ? '正在扫描帧序列...'
                        : shortPathLabel(directory, targetSourceMode === 'files' ? scanResult?.returned : undefined)}
                  </span>
                </span>
                <ChevronDown className={`w-3.5 h-3.5 text-[#505050] shrink-0 transition-transform ${pickerMenuOpen ? 'rotate-180' : ''}`} />
              </button>

              {/* Dropdown Menu */}
              {pickerMenuOpen && (
                <div
                  className="absolute left-0 right-0 mt-0.5 z-50 bg-white border shadow-lg text-[12px]"
                  style={{ borderColor: 'var(--ml-line-strong)' }}
                >
                  {/* Primary Explorer Pick Actions (Auto-anchored to E:\Lab_data) */}
                  <div className="p-1 border-b space-y-0.5" style={{ borderColor: 'var(--ml-line)' }}>
                    <button
                      type="button"
                      onClick={() => handlePickFromExplorer('folder')}
                      className="w-full px-2 py-1.5 text-left flex items-center gap-2 hover:bg-[#E1EEF9] text-[#1a1a1a] cursor-pointer"
                    >
                      <FolderOpen className="w-3.5 h-3.5 text-[#0072BD] shrink-0" />
                      <div className="min-w-0">
                        <div className="font-medium text-[11px] leading-tight">在文件浏览器中选择文件夹…</div>
                        <div className="text-[10px] font-mono-num text-[#7a7a7a]">自动定位 E:\Lab_data</div>
                      </div>
                    </button>

                    <button
                      type="button"
                      onClick={() => handlePickFromExplorer('files')}
                      className="w-full px-2 py-1.5 text-left flex items-center gap-2 hover:bg-[#E1EEF9] text-[#1a1a1a] cursor-pointer"
                    >
                      <Images className="w-3.5 h-3.5 text-[#0072BD] shrink-0" />
                      <div className="min-w-0">
                        <div className="font-medium text-[11px] leading-tight">在文件浏览器中选择图像文件…</div>
                        <div className="text-[10px] font-mono-num text-[#7a7a7a]">支持多选帧 · 自动定位 E:\Lab_data</div>
                      </div>
                    </button>
                  </div>

                  {/* Quick Inline Browse of E:\Lab_data */}
                  <div className="border-b" style={{ borderColor: 'var(--ml-line)' }}>
                    <div
                      className="px-2 py-1 flex items-center justify-between text-[10px] font-mono-num"
                      style={{ background: '#F5F5F5', color: '#505050' }}
                    >
                      <span className="truncate flex-1" title={browseData?.current_dir || LAB_DATA_ROOT}>
                        {browseData?.current_dir || LAB_DATA_ROOT}
                      </span>
                      <div className="flex items-center gap-1 shrink-0 ml-1">
                        {browseData && browseData.image_count > 0 && (
                          <button
                            type="button"
                            onClick={() => handleSelectQuickDir(browseData.current_dir)}
                            className="px-1.5 py-0.5 bg-[#0072BD] text-white hover:bg-[#005A9E] cursor-pointer"
                          >
                            选当前({browseData.image_count})
                          </button>
                        )}
                        {browseData?.parent_dir && browseData.current_dir.toLowerCase() !== LAB_DATA_ROOT.toLowerCase() && (
                          <button
                            type="button"
                            onClick={() => loadBrowseDir(browseData.parent_dir!)}
                            className="p-0.5 hover:bg-[#E0E0E0] cursor-pointer"
                            title="返回上级目录"
                          >
                            <ArrowUp className="w-3 h-3" />
                          </button>
                        )}
                      </div>
                    </div>

                    <div className="max-h-36 overflow-y-auto divide-y divide-[#F0F0F0]">
                      {browseLoading && <div className="px-2 py-2 text-[11px] text-[#7a7a7a]">正在读取目录…</div>}
                      {!browseLoading &&
                        (browseData?.subdirs ?? []).map((sd) => (
                          <div
                            key={sd.path}
                            className="px-2 py-1 flex items-center justify-between gap-1 hover:bg-[#EEF5FC] text-[11px]"
                          >
                            <button
                              type="button"
                              onClick={() => (sd.subdir_count > 0 && sd.image_count === 0 ? loadBrowseDir(sd.path) : handleSelectQuickDir(sd.path))}
                              className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer"
                              title={sd.path}
                            >
                              <Folder className="w-3.5 h-3.5 text-[#D9822B] shrink-0" />
                              <span className="truncate text-[#262626]">{sd.name}</span>
                            </button>
                            <div className="flex items-center gap-1 shrink-0">
                              {sd.image_count > 0 && (
                                <span className="text-[10px] font-mono-num text-[#0072BD]">{sd.image_count}帧</span>
                              )}
                              {sd.subdir_count > 0 && (
                                <button
                                  type="button"
                                  onClick={() => loadBrowseDir(sd.path)}
                                  className="px-1 text-[10px] text-[#505050] hover:text-[#0072BD] cursor-pointer"
                                  title="展开子目录"
                                >
                                  ▸
                                </button>
                              )}
                            </div>
                          </div>
                        ))}
                    </div>
                  </div>

                  {/* Benchmark Quick Preset */}
                  <div className="p-1">
                    <button
                      type="button"
                      onClick={handleFillMgCF4Preset}
                      className="w-full px-2 py-1.5 text-left flex items-center gap-1.5 hover:bg-[#EEF5FC] text-[11px] text-[#0072BD] cursor-pointer"
                    >
                      <Sparkles className="w-3.5 h-3.5 shrink-0" />
                      <span>载入 MgCF4 基准 12 帧（快速验证）</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Selected Target Summary Bar */}
            {scanResult ? (
              <div
                className="px-2 py-1 flex items-center justify-between text-[11px] font-mono-num border"
                style={{
                  background: scanResult.returned > 0 ? 'var(--ml-select-soft)' : '#FFF6DC',
                  borderColor: scanResult.returned > 0 ? '#8DB6DC' : '#E3C36A',
                  color: scanResult.returned > 0 ? '#00457C' : '#8A5A00',
                }}
              >
                <span className="truncate">
                  已选中 <strong>{scanResult.returned}</strong> / {scanResult.total_matched} 帧
                </span>
                {scanResult.first_image_shape && (
                  <span className="shrink-0 ml-2">
                    {scanResult.first_image_shape[1]}×{scanResult.first_image_shape[0]}
                  </span>
                )}
              </div>
            ) : (
              <div
                className="px-2 py-1 text-[11px] border"
                style={{ background: '#F7F7F7', borderColor: 'var(--ml-line)', color: 'var(--ml-text-3)' }}
              >
                尚未选择被测目标（默认定位 E:\Lab_data）
              </div>
            )}

            {/* Collapsible Advanced Sequence Range & Pattern Filter */}
            {filterOpen && (
              <div className="p-2 border space-y-1.5 bg-white" style={{ borderColor: 'var(--ml-line)' }}>
                <div>
                  <label className="ml-label">目录路径 (可手动微调)</label>
                  <input
                    type="text"
                    value={directory}
                    onChange={(e) => setDirectory(e.target.value)}
                    placeholder="E:\Lab_data\..."
                    className="ml-input w-full font-mono-num text-[11px]"
                  />
                </div>
                <div className="grid grid-cols-12 gap-1.5">
                  <div className="col-span-6">
                    <label className="ml-label">文件通配符</label>
                    <input
                      type="text"
                      value={pattern}
                      onChange={(e) => setPattern(e.target.value)}
                      placeholder="* 或 *.bmp"
                      className="ml-input w-full font-mono-num text-[11px]"
                    />
                  </div>
                  <div className="col-span-3">
                    <label className="ml-label">起始偏移</label>
                    <input
                      type="number"
                      min={0}
                      value={startIndex}
                      onChange={(e) => setStartIndex(Number(e.target.value))}
                      className="ml-input w-full font-mono-num text-[11px]"
                    />
                  </div>
                  <div className="col-span-3">
                    <label className="ml-label">帧数上限</label>
                    <input
                      type="number"
                      min={1}
                      max={500}
                      value={frameCount}
                      onChange={(e) => setFrameCount(Number(e.target.value))}
                      className="ml-input w-full font-mono-num text-[11px]"
                    />
                  </div>
                </div>
                <button type="button" onClick={handleScan} disabled={scanning} className="ml-btn w-full">
                  <FolderSearch className="w-3.5 h-3.5 text-[#0072BD]" />
                  {scanning ? '正在重新扫描...' : '按以上条件重新扫描帧序列'}
                </button>
              </div>
            )}

            <div className="space-y-1.5 pt-1 border-t" style={{ borderColor: 'var(--ml-line)' }}>
              <div className="pt-1.5">
                <label className="ml-label">推理模型管道 (Pipeline)</label>
                <select value={pipeline} onChange={(e) => setPipeline(e.target.value)} className="ml-select w-full">
                  {(capabilities?.pipelines ?? ['planb_selective_sup', 'planb_nested_sup', 'planb_nested_selfsup', 'clean_pod4', 'ortho_dual_pga', 'holoresnet_v5_phys']).map((p) => (
                    <option key={p} value={p}>
                      {PIPELINE_LABELS[p] ?? p}
                    </option>
                  ))}
                </select>
              </div>

              {V5_BAND_PIPELINES.has(pipeline) && (
                <div className="p-1.5 border bg-[#F5F9FD] space-y-1.5" style={{ borderColor: '#B8D3EA' }}>
                  <div>
                    <label className="ml-label !text-[#00457C]">v5 / TRAIN-010 深度工作带 (Depth Band)</label>
                    <select
                      value={v5BandMode}
                      onChange={(e) => setV5BandMode(e.target.value as 'auto' | 'native' | 'full100' | 'band_5cm' | 'stitch_2band')}
                      className="ml-select w-full"
                    >
                      <option value="auto">自动原生最佳带（推荐 · TRAIN-010 原生带 / v5 Phys 全量带）</option>
                      <option value="native">倍率原生训练带（CF2/3:0–100 · CF4:0–80 · CF5:0–30 mm）</option>
                      <option value="full100">全量 0–100 mm（TRAIN-010 自动原生带防 OOD）</option>
                      <option value="band_5cm">自定义子带筛选（TRAIN-010 原生带推理 + 精确裁剪；v5 Phys 5cm 加密）</option>
                      <option value="stitch_2band">双 5 cm 拼接（v5 Phys 原生支持；TRAIN-010 自动单次原生带 2× 加速）</option>
                    </select>
                  </div>
                  {pipeline !== 'holoresnet_v5_phys' &&
                    v5BandMode === 'band_5cm' &&
                    ((optics === 'CF4' && v5ZMax > 80) || (optics === 'CF5' && v5ZMax > 30)) && (
                      <div
                        className="px-1.5 py-1 border text-[10px] leading-snug space-y-1"
                        style={{ background: '#FFF6DC', borderColor: '#E3C36A', color: '#8A5A00' }}
                      >
                        <div>
                          ⚠ 当前倍率 {optics} 的 TRAIN-009/010 原生训练带上限为 {optics === 'CF4' ? '80' : '30'} mm，超出该上限的远场颗粒建议切换至 HoloResNet v5 Phys 推理。
                        </div>
                      </div>
                    )}
                  {v5BandMode === 'band_5cm' && (
                    <div className="space-y-1">
                      <div className="grid grid-cols-2 gap-1.5">
                        <div>
                          <label className="ml-label">下界 z_min (mm)</label>
                          <input
                            type="number"
                            min={0}
                            max={90}
                            step={5}
                            value={v5ZMin}
                            onChange={(e) => {
                              const lo = Math.max(0, Math.min(90, Number(e.target.value)));
                              setV5ZMin(lo);
                              if (v5ZMax <= lo + 5) setV5ZMax(Math.min(100, lo + 50));
                            }}
                            className="ml-input w-full font-mono-num text-[11px]"
                          />
                        </div>
                        <div>
                          <label className="ml-label">上界 z_max (mm)</label>
                          <input
                            type="number"
                            min={10}
                            max={100}
                            step={5}
                            value={v5ZMax}
                            onChange={(e) => {
                              const hi = Math.max(10, Math.min(100, Number(e.target.value)));
                              setV5ZMax(hi);
                              if (v5ZMin >= hi - 5) setV5ZMin(Math.max(0, hi - 50));
                            }}
                            className="ml-input w-full font-mono-num text-[11px]"
                          />
                        </div>
                      </div>
                      <div className="flex items-center gap-1">
                        <span className="text-[10px] text-[#505050] shrink-0">快速带:</span>
                        {(
                          [
                            [15, 65],
                            [30, 80],
                            [50, 100],
                          ] as const
                        ).map(([lo, hi]) => (
                          <button
                            key={`${lo}-${hi}`}
                            type="button"
                            onClick={() => {
                              setV5ZMin(lo);
                              setV5ZMax(hi);
                            }}
                            className="ml-btn !h-5 px-1.5 text-[10px] font-mono-num flex-1"
                            style={
                              v5ZMin === lo && v5ZMax === hi
                                ? { background: '#E1EEF9', borderColor: '#0072BD', color: '#00457C' }
                                : undefined
                            }
                          >
                            {lo}–{hi}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="grid grid-cols-2 gap-1.5">
                <div>
                  <label className="ml-label">光学组 (Optics)</label>
                  <select
                    value={optics}
                    onChange={(e) => {
                      setOptics(e.target.value);
                      const nextCal = capabilities?.calibrations?.[e.target.value]?.[0] ?? '';
                      setCalibration(nextCal);
                    }}
                    className="ml-select w-full"
                  >
                    {['CF2', 'CF3', 'CF4', 'CF5'].map((g) => (
                      <option key={g} value={g}>
                        {g}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="ml-label">聚焦模式 (Focus)</label>
                  <select value={focusMode} onChange={(e) => setFocusMode(e.target.value as 'learned' | 'particles')} className="ml-select w-full">
                    <option value="learned">learned · 模型直出</option>
                    <option value="particles">particles · 物理精聚焦</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="ml-label">镜头标定文件 (Calibration)</label>
                <select value={calibration} onChange={(e) => setCalibration(e.target.value)} className="ml-select w-full font-mono-num text-[11px]">
                  <option value="">自动匹配最新标定</option>
                  {availableCalibs.map((c) => (
                    <option key={c} value={c}>
                      {c.split('\\').slice(-3).join('\\')}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <div>
                  <label className="ml-label">基底掩膜 (Substrate)</label>
                  <select value={substrateMode} onChange={(e) => setSubstrateMode(e.target.value)} className="ml-select w-full">
                    <option value="auto">auto · 自动追踪</option>
                    <option value="frame">frame · 首帧固定</option>
                    <option value="band">band · 边缘条带</option>
                    <option value="off">off · 关闭</option>
                  </select>
                </div>
                <div>
                  <label className="ml-label">任务备注名 (可选)</label>
                  <input type="text" value={jobName} onChange={(e) => setJobName(e.target.value)} placeholder="自动命名" className="ml-input w-full" />
                </div>
              </div>

              <label className="ml-check pt-0.5" title="与 ALL_FOCUS 同源的 2× 补零全幅角谱无截断定径，彻底消除大景深 128×128 裁片截断导致的黄框失效">
                <input type="checkbox" checked={highFidelitySizing} onChange={(e) => setHighFidelitySizing(e.target.checked)} />
                <span>最高保真全幅角谱定径（大景深无截断）</span>
              </label>

              {focusMode === 'particles' && (
                <>
                  <label
                    className="ml-check"
                    title="ALGO-004 v2 (ALGO-006) 无截断全幅复数波前物理共识精对焦 (ToG/GoG ↔ Dubois-Tenengrad，自适应暗火焰/翼窗/邻粒排斥，0–100 mm)"
                  >
                    <input
                      type="checkbox"
                      checked={complexPhysicalFocus}
                      onChange={(e) => setComplexPhysicalFocus(e.target.checked)}
                    />
                    <span>复数波前共识精对焦 (ALGO-004 v2 · 0–100 mm)</span>
                  </label>
                  <label
                    className="ml-check"
                    title="ALGO-005 全形态亚像素复场 FWHM 分割定径 (S3 v2)：液丝/团聚体定径率 83.4% → 95.7%，Feret 误差降 2.1×"
                  >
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

              <div className="flex items-center justify-between gap-1.5">
                <label
                  className="ml-check flex-1 min-w-0"
                  title="Phase A/B 密集燃烧场突破 K=350 截断：启用置信度门限以解锁 K=600 候选池（推荐 0.20）"
                >
                  <input
                    type="checkbox"
                    checked={denseK600Enabled}
                    onChange={(e) => setDenseK600Enabled(e.target.checked)}
                  />
                  <span className="truncate">密集场解锁 K=600 (Conf ≥)</span>
                </label>
                {denseK600Enabled && (
                  <NumericInput
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    decimals={2}
                    value={denseScoreThreshold}
                    onChange={setDenseScoreThreshold}
                    className="ml-input w-[64px] font-mono-num text-[11px] !h-5 text-right"
                  />
                )}
              </div>

              <label className="ml-check">
                <input type="checkbox" checked={saveDiagnostics} onChange={(e) => setSaveDiagnostics(e.target.checked)} />
                <span>保存可解释诊断热图 (α_pod / α_static / attn)</span>
              </label>

              <label className="ml-check" title="ALGO-003 四柱物理大颗粒防烟炱复查器（零权重改动，仅复查 ≥100 μm 大候选）">
                <input
                  type="checkbox"
                  checked={largeParticleSootReview}
                  onChange={(e) => setLargeParticleSootReview(e.target.checked)}
                />
                <span>大颗粒防烟炱物理复查 (LP-SRV v2 · ≥100 μm)</span>
              </label>

              <div>
                <label className="ml-label">结果存储模式 (大批量省空间)</label>
                <select
                  value={storageProfile}
                  onChange={(e) => setStorageProfile(e.target.value as 'full' | 'balanced' | 'compact')}
                  className="ml-select w-full text-[11px]"
                >
                  <option value="balanced">平衡 (推荐 · ~1.1 MB/帧 · 保留全部诊断热图)</option>
                  <option value="compact">极致省空间 (~0.22 MB/帧 · 仅关键帧热图)</option>
                  <option value="full">完整归档 (~6.6 MB/帧 · 含旧版 PNG)</option>
                </select>
              </div>
            </div>

            {errorMsg && (
              <div className="px-2 py-1.5 border text-[11px] break-all" style={{ background: '#FBE9E9', borderColor: '#E3A3A3', color: '#A2142F' }}>
                {errorMsg}
              </div>
            )}

            <button
              onClick={handleSubmit}
              disabled={submitting || !scanResult || scanResult.images.length === 0}
              className="ml-btn ml-btn-primary w-full !h-7"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              {submitting ? '正在提交队列...' : `提交 GPU 批处理任务 (${scanResult?.returned ?? 0} 帧)`}
            </button>
          </div>
        )}
      </div>

      {/* ===== Panel: Job Queue & History ===== */}
      <div className={`flex flex-col min-h-0 ${queueOpen ? 'flex-1' : ''}`}>
        <div className="ml-panel-header cursor-pointer hover:bg-[#F7F7F7]" onClick={() => setQueueOpen((v) => !v)}>
          <span className="flex items-center gap-1">
            <Chevron open={queueOpen} />
            任务队列与历史 <span className="text-[#7a7a7a]">({jobs.length})</span>
          </span>
          {compareJobIds.length > 0 && (
            <span className="ml-tag font-mono-num" style={{ background: '#F3EAF6', color: '#7E2F8E', borderColor: '#C9A6D3' }}>
              已选对比 {compareJobIds.length}
            </span>
          )}
        </div>

        {queueOpen && (
          <>
            {saveNotice && (
              <div
                className="px-2 py-1 border-b text-[11px] flex items-center justify-between gap-1 font-mono-num"
                style={{ background: '#E6F4E6', borderColor: '#9CCB8C', color: '#2E6B1F' }}
              >
                <span className="truncate" title={saveNotice}>
                  {saveNotice}
                </span>
                <button type="button" onClick={() => setSaveNotice(null)} className="px-1 hover:bg-[#D2EBD2] cursor-pointer shrink-0">
                  ×
                </button>
              </div>
            )}
            <div className="ml-colhead justify-between">
              <span>对比 · 名称</span>
              <span>状态</span>
            </div>
            <div className="flex-1 overflow-y-auto bg-white">
              {jobs.length === 0 && (
                <div className="text-center py-10 px-4 text-[12px]" style={{ color: 'var(--ml-text-3)' }}>
                  暂无历史任务。点击上方「载入 MgCF4 基准 12 帧」即可一键运行体验完整流程。
                </div>
              )}

              {jobs.map((job) => {
                const active = job.job_id === selectedJobId;
                const compared = compareJobIds.includes(job.job_id);
                const st = STATUS_STYLE[job.status] ?? STATUS_STYLE.queued;
                const inFlight = job.status === 'running' || job.status === 'paused' || job.status === 'queued';
                return (
                  <div
                    key={job.job_id}
                    onClick={() => onSelectJob(job.job_id)}
                    className={`px-2 py-1.5 border-b cursor-pointer ${active ? '' : 'hover:bg-[#EEF5FC]'}`}
                    style={{
                      borderColor: '#E6E6E6',
                      background: active ? 'var(--ml-select)' : undefined,
                      boxShadow: active ? 'inset 3px 0 0 var(--ml-blue)' : undefined,
                    }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="min-w-0 flex-1 flex items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={compared}
                          onClick={(e) => e.stopPropagation()}
                          onChange={() => onToggleCompare(job.job_id)}
                          title="勾选加入多批次统计对比"
                          className="shrink-0 cursor-pointer"
                        />
                        <span className="text-[12px] font-semibold truncate" title={job.name}>
                          {job.name}
                        </span>
                      </div>
                      <span className="ml-tag shrink-0" style={st.style}>
                        {st.label}
                      </span>
                    </div>

                    <div className="mt-0.5 pl-[19px] flex items-center gap-1.5 text-[11px] font-mono-num" style={{ color: 'var(--ml-text-2)' }}>
                      <span>{job.optics}</span>
                      <span>·</span>
                      <span>{job.focus_mode}</span>
                      <span>·</span>
                      <span>
                        {job.completed_frames}/{job.total_frames}f
                      </span>
                      {job.fps != null && job.fps > 0 && <span className="text-[#0072BD]">{job.fps.toFixed(2)} f/s</span>}
                    </div>

                    {inFlight && (
                      <div className="mt-1 pl-[19px] space-y-0.5">
                        <div className="ml-progress">
                          <div
                            style={{
                              width: `${Math.max(2, job.progress_percent)}%`,
                              background: job.status === 'paused' ? '#EDB120' : 'var(--ml-blue)',
                            }}
                          />
                        </div>
                        <div className="flex justify-between text-[10px] font-mono-num" style={{ color: 'var(--ml-text-3)' }}>
                          <span className="truncate max-w-[170px]">{job.current_message}</span>
                          <span>
                            {job.progress_percent.toFixed(0)}%
                            {job.eta_seconds != null && job.eta_seconds > 0 ? ` · ETA ${job.eta_seconds.toFixed(0)}s` : ''}
                          </span>
                        </div>
                      </div>
                    )}

                    {job.particle_count > 0 && (
                      <div className="mt-1 pl-[19px] grid grid-cols-3 text-[11px] font-mono-num">
                        <div>
                          <span className="block text-[10px]" style={{ color: 'var(--ml-text-3)' }}>
                            颗粒/定径
                          </span>
                          <span>
                            {job.particle_count}/{job.sized_particle_count}
                          </span>
                        </div>
                        <div>
                          <span className="block text-[10px]" style={{ color: 'var(--ml-text-3)' }}>
                            D50
                          </span>
                          <span className="text-[#2E6B1F]">{job.d50_um != null ? `${job.d50_um.toFixed(1)} μm` : '—'}</span>
                        </div>
                        <div>
                          <span className="block text-[10px]" style={{ color: 'var(--ml-text-3)' }}>
                            SMD D32
                          </span>
                          <span className="text-[#0072BD]">{job.smd_d32_um != null ? `${job.smd_d32_um.toFixed(1)} μm` : '—'}</span>
                        </div>
                      </div>
                    )}

                    <div className="mt-1 pl-[19px] flex items-center justify-between gap-1">
                      <div className="flex items-center gap-1">
                        {job.status === 'running' && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              handleAction(() => api.pauseJob(job.job_id));
                            }}
                            title="暂停任务"
                            className="ml-btn ml-btn-sm"
                          >
                            <Pause className="w-3 h-3 text-[#B07800]" /> 暂停
                          </button>
                        )}
                        {(job.status === 'paused' || job.status === 'cancelled' || job.status === 'failed') && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              handleAction(() => api.resumeJob(job.job_id));
                            }}
                            title="恢复 / 断点续传"
                            className="ml-btn ml-btn-sm"
                          >
                            <RotateCcw className="w-3 h-3 text-[#2E7D32]" /> 续传
                          </button>
                        )}
                        {inFlight && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              handleAction(() => api.cancelJob(job.job_id));
                            }}
                            title="取消任务（保留已完成帧）"
                            className="ml-btn ml-btn-sm"
                          >
                            <Square className="w-3 h-3 text-[#C62828] fill-current" /> 停止
                          </button>
                        )}
                        {job.status === 'completed' && (
                          <div
                            className="relative"
                            onClick={(e) => e.stopPropagation()}
                            onMouseDown={(e) => e.stopPropagation()}
                          >
                            <button
                              type="button"
                              disabled={savingJobId === job.job_id}
                              onClick={() => setSaveMenuJobId((cur) => (cur === job.job_id ? null : job.job_id))}
                              className="ml-btn ml-btn-sm"
                              title="点击下拉在文件浏览器中选择保存路径"
                            >
                              <Download className="w-3 h-3 text-[#0072BD]" />
                              <span>{savingJobId === job.job_id ? '保存中…' : '保存结果'}</span>
                              <ChevronDown className="w-3 h-3 text-[#505050]" />
                            </button>

                            {saveMenuJobId === job.job_id && (
                              <div
                                className="mt-1 w-56 max-w-full bg-white border py-0.5 text-[11px]"
                                style={{ borderColor: 'var(--ml-line-strong)' }}
                              >
                                <button
                                  type="button"
                                  onClick={() => handleSaveJobArtifact(job.job_id, 'all_bundle')}
                                  className="w-full px-2.5 py-1.5 text-left hover:bg-[#E1EEF9] text-[#1a1a1a] flex items-center gap-1.5 cursor-pointer"
                                >
                                  <FolderOpen className="w-3.5 h-3.5 text-[#0072BD] shrink-0" />
                                  <div>
                                    <div className="font-medium leading-tight">选择文件夹保存全部结果…</div>
                                    <div className="text-[10px] text-[#7a7a7a]">CSV + Parquet + JSON + ALL_FOCUS</div>
                                  </div>
                                </button>
                                <div className="my-0.5 border-t" style={{ borderColor: 'var(--ml-line)' }} />
                                <button
                                  type="button"
                                  onClick={() => handleSaveJobArtifact(job.job_id, 'csv')}
                                  className="w-full px-2.5 py-1 text-left hover:bg-[#E1EEF9] text-[#262626] cursor-pointer"
                                >
                                  在文件浏览器中保存粒子表 (.csv)…
                                </button>
                                <button
                                  type="button"
                                  onClick={() => handleSaveJobArtifact(job.job_id, 'parquet')}
                                  className="w-full px-2.5 py-1 text-left hover:bg-[#E1EEF9] text-[#262626] cursor-pointer"
                                >
                                  在文件浏览器中保存粒子表 (.parquet)…
                                </button>
                                <button
                                  type="button"
                                  onClick={() => handleSaveJobArtifact(job.job_id, 'hybrid_summary')}
                                  className="w-full px-2.5 py-1 text-left hover:bg-[#E1EEF9] text-[#262626] cursor-pointer"
                                >
                                  在文件浏览器中保存汇总报告 (.json)…
                                </button>
                              </div>
                            )}
                          </div>
                        )}
                      </div>

                      {job.status !== 'running' && job.status !== 'paused' && (
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            handleAction(() => api.deleteJob(job.job_id, false));
                          }}
                          title="从任务列表移除"
                          className="ml-btn ml-btn-sm ml-btn-icon !w-5"
                        >
                          <Trash2 className="w-3 h-3 text-[#7a7a7a]" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
