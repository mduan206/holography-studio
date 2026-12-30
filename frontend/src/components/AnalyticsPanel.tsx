import React, { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import { BarChart3, ChevronDown, Download, FileSpreadsheet, ImageDown, LineChart, RefreshCw, TrendingUp } from 'lucide-react';
import { api } from '../api/client';
import type { BatchCompareResponse, JobSummary } from '../api/types';
import { NumericInput } from './NumericInput';

type PlotMode = 'n_pdf' | 'v_pdf' | 'cdf';

interface AnalyticsPanelProps {
  jobs: JobSummary[];
  compareJobIds: string[];
  onToggleCompare: (jobId: string) => void;
  minConfidence: number;
  onMinConfidenceChange: (v: number) => void;
  refreshTick: number;
}

/** MATLAB official default colororder (publication-grade on white canvas). */
const PALETTE = ['#0072BD', '#D95319', '#77AC30', '#7E2F8E', '#EDB120', '#4DBEEE', '#A2142F', '#334155'];

export const AnalyticsPanel: React.FC<AnalyticsPanelProps> = ({
  jobs,
  compareJobIds,
  onToggleCompare,
  minConfidence,
  onMinConfidenceChange,
  refreshTick,
}) => {
  const chartRef = useRef<HTMLDivElement>(null);
  const instRef = useRef<echarts.ECharts | null>(null);

  const [plotMode, setPlotMode] = useState<PlotMode>('n_pdf');
  const [binCount, setBinCount] = useState(24);
  const [validOnly, setValidOnly] = useState(true);
  const [dMinInput, setDMinInput] = useState('');
  const [dMaxInput, setDMaxInput] = useState('');
  const [zMinInput, setZMinInput] = useState('');
  const [zMaxInput, setZMaxInput] = useState('');
  const [data, setData] = useState<BatchCompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const comparisonRequest = useRef(0);
  const [saveMenuOpen, setSaveMenuOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const saveMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!saveMenuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (saveMenuRef.current && !saveMenuRef.current.contains(e.target as Node)) {
        setSaveMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, [saveMenuOpen]);

  const completedJobs = jobs.filter((j) => j.particle_count > 0);
  const effectiveIds = compareJobIds.length > 0 ? compareJobIds : completedJobs.slice(0, 2).map((j) => j.job_id);

  const parseOptNum = (s: string): number | null => {
    const t = s.trim();
    if (!t) return null;
    const v = Number(t);
    return Number.isFinite(v) ? v : null;
  };

  const fetchCompare = async () => {
    const request = ++comparisonRequest.current;
    setLoadError(null);
    if (effectiveIds.length === 0) {
      setData(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const res = await api.compareBatches({
        job_ids: effectiveIds,
        bin_count: binCount,
        valid_only: validOnly,
        min_confidence: minConfidence > 0 ? minConfidence : null,
        d_min_um: parseOptNum(dMinInput),
        d_max_um: parseOptNum(dMaxInput),
        z_min_mm: parseOptNum(zMinInput),
        z_max_mm: parseOptNum(zMaxInput),
      });
      if (comparisonRequest.current === request) setData(res);
    } catch (err) {
      if (comparisonRequest.current !== request) return;
      setData(null);
      setLoadError(err instanceof Error ? err.message : String(err));
    } finally {
      if (comparisonRequest.current === request) setLoading(false);
    }
  };

  useEffect(() => {
    fetchCompare();
    return () => { comparisonRequest.current += 1; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveIds.join(','), binCount, validOnly, minConfidence, dMinInput, dMaxInput, zMinInput, zMaxInput, refreshTick]);

  // Render Publication-Grade White-Background MATLAB ECharts Plot (WYSIWYG with SVG/PNG export)
  useEffect(() => {
    const el = chartRef.current;
    if (!el) return;
    if (!instRef.current) {
      instRef.current = echarts.init(el, undefined, { renderer: 'svg' });
    }
    const chart = instRef.current;

    if (!data || data.batches.length === 0) {
      chart.clear();
      return;
    }

    const binWidth = data.bin_edges_um.length > 1 ? data.bin_edges_um[1] - data.bin_edges_um[0] : 1;
    const yName =
      plotMode === 'n_pdf'
        ? 'Number PDF, f_N(D) (μm⁻¹)'
        : plotMode === 'v_pdf'
          ? 'Volume PDF, f_V(D) (μm⁻¹)'
          : 'Cumulative Fraction, F_N(D)';

    const series: echarts.SeriesOption[] = data.batches.map((b, idx) => {
      const color = PALETTE[idx % PALETTE.length];
      let yVals: number[];
      if (plotMode === 'n_pdf') {
        yVals = b.n_pdf;
      } else if (plotMode === 'v_pdf') {
        yVals = b.v_pdf;
      } else {
        let acc = 0;
        yVals = b.n_pdf.map((v) => {
          acc += v * binWidth;
          return Math.min(1, acc);
        });
      }
      return {
        name: `${b.name} (D50=${b.d50_um?.toFixed(1) ?? '-'} / SMD=${b.smd_d32_um?.toFixed(1) ?? '-'} μm)`,
        type: 'line',
        data: yVals,
        smooth: 0.2,
        symbol: 'circle',
        symbolSize: 5,
        lineStyle: { width: 2, color },
        itemStyle: { color },
        areaStyle: plotMode !== 'cdf' ? { color, opacity: 0.08 } : undefined,
      };
    });

    chart.setOption(
      {
        backgroundColor: '#FFFFFF',
        animation: false,
        tooltip: {
          trigger: 'axis',
          backgroundColor: '#FFFFFF',
          borderColor: '#7F7F7F',
          borderWidth: 1,
          extraCssText: 'border-radius: 0; box-shadow: 1px 1px 4px rgba(0,0,0,0.16);',
          textStyle: { color: '#212121', fontSize: 11, fontFamily: 'Consolas, monospace' },
        },
        legend: {
          top: 10,
          textStyle: { color: '#262626', fontSize: 11 },
          backgroundColor: '#FFFFFF',
          borderColor: '#D6D6D6',
          borderWidth: 1,
          padding: [4, 8],
        },
        grid: {
          left: 80,
          right: 30,
          top: 54,
          bottom: 54,
          show: true,
          borderColor: '#262626',
          borderWidth: 1,
          backgroundColor: '#FFFFFF',
        },
        xAxis: {
          type: 'category',
          data: data.bin_centers_um.map((v) => v.toFixed(1)),
          name: 'Equivalent Diameter, D_eq (μm)',
          nameLocation: 'middle',
          nameGap: 32,
          nameTextStyle: { color: '#262626', fontSize: 12, fontWeight: 600 },
          axisLabel: { color: '#262626', fontSize: 11 },
          axisLine: { lineStyle: { color: '#262626', width: 1 } },
          axisTick: { show: true, inside: true, length: 5, lineStyle: { color: '#262626' } },
          splitLine: { show: true, lineStyle: { color: '#EAEAEA', type: 'dashed' } },
        },
        yAxis: {
          type: 'value',
          name: yName,
          nameLocation: 'middle',
          nameGap: 58,
          nameTextStyle: { color: '#262626', fontSize: 11, fontWeight: 600 },
          axisLabel: { color: '#262626', fontSize: 11 },
          axisLine: { show: true, lineStyle: { color: '#262626', width: 1 } },
          axisTick: { show: true, inside: true, length: 5, lineStyle: { color: '#262626' } },
          splitLine: { lineStyle: { color: '#E2E2E2', type: 'dashed' } },
        },
        series,
      },
      true
    );

    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => ro.disconnect();
  }, [data, plotMode]);

  useEffect(() => {
    return () => {
      instRef.current?.dispose();
      instRef.current = null;
    };
  }, []);

  const getLastSaveDir = (): string | null => {
    try {
      return window.localStorage.getItem('holoresnet_last_save_dir');
    } catch {
      return null;
    }
  };

  const rememberSaveDir = (savedPath: string) => {
    const dir = savedPath.replace(/[\\/][^\\/]+$/, '');
    if (!dir) return;
    try {
      window.localStorage.setItem('holoresnet_last_save_dir', dir);
    } catch {
      // ignore
    }
  };

  const textToBase64 = (text: string): string => {
    const bytes = new TextEncoder().encode(text);
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  };

  const exportSvg = async () => {
    const chart = instRef.current;
    if (!chart) return;
    setSaveMenuOpen(false);
    setSaving(true);
    setSaveNotice(null);
    try {
      const svgUrl = chart.getDataURL({ type: 'svg', backgroundColor: '#ffffff' });
      const rawSvg = decodeURIComponent(svgUrl.replace(/^data:image\/svg\+xml;charset=UTF-8,/, ''));
      const res = await api.saveContentDialog({
        default_filename: `holoresnet_${plotMode}_comparison.svg`,
        file_ext: 'svg',
        content_base64: textToBase64(rawSvg),
        initial_dir: getLastSaveDir(),
        title: '保存矢量统计图 (.svg)',
      });
      if (!res.cancelled && res.saved_path) {
        rememberSaveDir(res.saved_path);
        setSaveNotice(`已保存 SVG → ${res.saved_path}`);
      }
    } finally {
      setSaving(false);
    }
  };

  const exportPng = async () => {
    const el = chartRef.current;
    if (!el || !data) return;
    setSaveMenuOpen(false);
    setSaving(true);
    setSaveNotice(null);
    const tmp = document.createElement('div');
    tmp.style.width = '1200px';
    tmp.style.height = '650px';
    tmp.style.position = 'fixed';
    tmp.style.left = '-9999px';
    document.body.appendChild(tmp);
    const c = echarts.init(tmp, undefined, { renderer: 'canvas', devicePixelRatio: 3 });
    try {
      const opt = instRef.current?.getOption();
      if (opt) {
        c.setOption({ ...opt, backgroundColor: '#ffffff' });
        const url = c.getDataURL({ type: 'png', pixelRatio: 3, backgroundColor: '#ffffff' });
        const b64 = url.replace(/^data:image\/png;base64,/, '');
        const res = await api.saveContentDialog({
          default_filename: `holoresnet_${plotMode}_300dpi.png`,
          file_ext: 'png',
          png_dpi: 300,
          content_base64: b64,
          initial_dir: getLastSaveDir(),
          title: '保存 300DPI 高清统计图 (.png)',
        });
        if (!res.cancelled && res.saved_path) {
          rememberSaveDir(res.saved_path);
          setSaveNotice(`已保存 300DPI PNG → ${res.saved_path}`);
        }
      }
    } finally {
      c.dispose();
      document.body.removeChild(tmp);
      setSaving(false);
    }
  };

  const exportSummaryCsv = async () => {
    if (!data || data.batches.length === 0) return;
    setSaveMenuOpen(false);
    setSaving(true);
    setSaveNotice(null);
    try {
      const header = ['batch_name', 'pipeline', 'optics', 'focus_mode', 'min_confidence', 'total_particles', 'sized_particles', 'd10_um', 'd50_um', 'd90_um', 'mean_um', 'std_um', 'smd_d32_um', 'min_z_mm', 'max_z_mm'];
      const rows = data.batches.map((b) =>
        [
          `"${b.name.replace(/"/g, '""')}"`,
          b.pipeline,
          b.optics,
          b.focus_mode,
          minConfidence.toFixed(2),
          b.total_particles,
          b.sized_particles,
          b.d10_um?.toFixed(4) ?? '',
          b.d50_um?.toFixed(4) ?? '',
          b.d90_um?.toFixed(4) ?? '',
          b.mean_um?.toFixed(4) ?? '',
          b.std_um?.toFixed(4) ?? '',
          b.smd_d32_um?.toFixed(4) ?? '',
          b.min_z_mm?.toFixed(3) ?? '',
          b.max_z_mm?.toFixed(3) ?? '',
        ].join(',')
      );
      const csvText = '\uFEFF' + [header.join(','), ...rows].join('\r\n');
      const res = await api.saveContentDialog({
        default_filename: `holoresnet_batch_summary.csv`,
        file_ext: 'csv',
        content_base64: textToBase64(csvText),
        initial_dir: getLastSaveDir(),
        title: '保存多批次统计汇总表 (.csv)',
      });
      if (!res.cancelled && res.saved_path) {
        rememberSaveDir(res.saved_path);
        setSaveNotice(`已保存统计汇总 CSV → ${res.saved_path}`);
      }
    } finally {
      setSaving(false);
    }
  };

  const exportDisabled = !data || data.batches.length === 0 || saving;

  return (
    <div className="h-full flex flex-col overflow-hidden select-none" style={{ background: 'var(--ml-figure)' }}>
      {/* MATLAB Ribbon Toolstrip */}
      <div className="ml-toolstrip">
        {/* Group 1: Plot Type */}
        <div className="ml-group">
          <div className="ml-group-body">
            {(
              [
                ['n_pdf', '数密度 N-PDF', <BarChart3 key="n" className="w-5 h-5 text-[#0072BD]" />],
                ['v_pdf', '体积密度 V-PDF', <LineChart key="v" className="w-5 h-5 text-[#D95319]" />],
                ['cdf', '累积分布 CDF', <TrendingUp key="c" className="w-5 h-5 text-[#2E7D32]" />],
              ] as [PlotMode, string, React.ReactNode][]
            ).map(([m, lbl, icon]) => (
              <button key={m} onClick={() => setPlotMode(m)} className={`ml-tool-lg ${plotMode === m ? 'is-on' : ''}`}>
                {icon}
                <span>{lbl}</span>
              </button>
            ))}
          </div>
          <div className="ml-group-label">分布曲线</div>
        </div>

        {/* Group 2: Parameters & Synchronized Confidence/Range Filter */}
        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-[#505050]">分箱 Bins</span>
                <NumericInput
                  min={8}
                  max={80}
                  step={2}
                  decimals={0}
                  value={binCount}
                  onChange={(v) => setBinCount(Math.round(v))}
                  className="ml-input w-[58px] font-mono-num !h-5 text-right"
                />
              </div>
              <label className="ml-check text-[11px]">
                <input type="checkbox" checked={validOnly} onChange={(e) => setValidOnly(e.target.checked)} />
                仅定径颗粒
              </label>
            </div>

            <div className="ml-stack pl-2 border-l" style={{ borderColor: 'var(--ml-line)' }}>
              <div className="flex items-center gap-1.5" title="与 2D 视图和 3D 颗粒云全局联动，实时重算 D10/D50/D90/SMD 与 PDF/CDF">
                <span className="text-[11px] font-semibold text-[#7E2F8E]">置信度 ≥</span>
                <input
                  type="range"
                  min={0}
                  max={0.95}
                  step={0.02}
                  value={minConfidence}
                  onChange={(e) => onMinConfidenceChange(Number(e.target.value))}
                  className="sci-slider w-20"
                />
                <NumericInput
                  min={0}
                  max={1}
                  step={0.02}
                  decimals={2}
                  value={minConfidence}
                  onChange={onMinConfidenceChange}
                  className="ml-input w-[64px] !h-5 font-mono-num text-right text-[11px]"
                  title="输入 0.00–1.00（与 2D/3D 全局联动）"
                />
              </div>
              <div className="flex items-center gap-1.5 text-[11px]">
                <span className="text-[#505050]">D(μm)</span>
                <input
                  type="number"
                  placeholder="min"
                  value={dMinInput}
                  onChange={(e) => setDMinInput(e.target.value)}
                  className="ml-input w-[60px] !h-5 font-mono-num text-right text-[11px]"
                />
                <span className="text-[#7a7a7a]">~</span>
                <input
                  type="number"
                  placeholder="max"
                  value={dMaxInput}
                  onChange={(e) => setDMaxInput(e.target.value)}
                  className="ml-input w-[60px] !h-5 font-mono-num text-right text-[11px]"
                />
                <span className="text-[#505050] ml-1">Z(mm)</span>
                <input
                  type="number"
                  placeholder="min"
                  value={zMinInput}
                  onChange={(e) => setZMinInput(e.target.value)}
                  className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
                />
                <span className="text-[#7a7a7a]">~</span>
                <input
                  type="number"
                  placeholder="max"
                  value={zMaxInput}
                  onChange={(e) => setZMaxInput(e.target.value)}
                  className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
                />
              </div>
            </div>

            <button onClick={fetchCompare} className="ml-tool-lg">
              <RefreshCw className={`w-5 h-5 text-[#0072BD] ${loading ? 'animate-spin' : ''}`} />
              <span>刷新统计</span>
            </button>
          </div>
          <div className="ml-group-label">统计筛选（全局置信度联动）</div>
        </div>

        {/* Group 3: Publication Export (Dropdown -> Native Explorer Save Dialog) */}
        <div className="ml-group">
          <div className="ml-group-body">
            <div ref={saveMenuRef} className="relative">
              <button
                type="button"
                onClick={() => setSaveMenuOpen((v) => !v)}
                disabled={exportDisabled}
                className={`ml-tool-lg ${saveMenuOpen ? 'is-on' : ''}`}
                title="点击展开下拉菜单并在文件浏览器中选择保存路径"
              >
                <Download className="w-5 h-5 text-[#0072BD]" />
                <span className="inline-flex items-center gap-0.5">
                  {saving ? '保存中…' : '保存结果'}
                  <ChevronDown className="w-3 h-3" />
                </span>
              </button>

              {saveMenuOpen && (
                <div
                  className="absolute left-0 top-full mt-0.5 w-60 z-50 bg-white border shadow-lg py-1 text-[11px]"
                  style={{ borderColor: 'var(--ml-line-strong)' }}
                >
                  <button
                    type="button"
                    onClick={exportPng}
                    className="w-full px-2.5 py-1.5 text-left hover:bg-[#E1EEF9] text-[#1a1a1a] flex items-center gap-2 cursor-pointer"
                  >
                    <ImageDown className="w-3.5 h-3.5 text-[#0072BD] shrink-0" />
                    <div>
                      <div className="font-medium leading-tight">在文件浏览器中保存 300DPI PNG…</div>
                      <div className="text-[10px] text-[#7a7a7a]">高清白底论文插图</div>
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={exportSvg}
                    className="w-full px-2.5 py-1.5 text-left hover:bg-[#E1EEF9] text-[#1a1a1a] flex items-center gap-2 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5 text-[#7E2F8E] shrink-0" />
                    <div>
                      <div className="font-medium leading-tight">在文件浏览器中保存矢量 SVG…</div>
                      <div className="text-[10px] text-[#7a7a7a]">无限缩放矢量图（可进 AI/Origin）</div>
                    </div>
                  </button>
                  <div className="my-0.5 border-t" style={{ borderColor: 'var(--ml-line)' }} />
                  <button
                    type="button"
                    onClick={exportSummaryCsv}
                    className="w-full px-2.5 py-1.5 text-left hover:bg-[#E1EEF9] text-[#1a1a1a] flex items-center gap-2 cursor-pointer"
                  >
                    <FileSpreadsheet className="w-3.5 h-3.5 text-[#2E7D32] shrink-0" />
                    <div>
                      <div className="font-medium leading-tight">在文件浏览器中保存汇总表 (.csv)…</div>
                      <div className="text-[10px] text-[#7a7a7a]">含 D10/D50/D90/Mean/SMD 指标</div>
                    </div>
                  </button>
                </div>
              )}
            </div>
          </div>
          <div className="ml-group-label">保存出图</div>
        </div>
      </div>

      {loadError && <div role="alert" className="px-3 py-2 text-sm text-red-700">统计加载失败：{loadError}</div>}
      {saveNotice && (
        <div
          className="px-3 py-1 border-b text-[11px] font-mono-num flex items-center justify-between gap-2 shrink-0"
          style={{ background: '#E6F4E6', borderColor: '#9CCB8C', color: '#2E6B1F' }}
        >
          <span className="truncate">{saveNotice}</span>
          <button type="button" onClick={() => setSaveNotice(null)} className="px-1 hover:bg-[#D2EBD2] cursor-pointer">
            ×
          </button>
        </div>
      )}

      {/* Batch Selector Bar (square MATLAB toggle chips) */}
      <div
        className="px-3 py-1.5 bg-white border-b flex flex-wrap items-center gap-1.5 text-[11px] shrink-0"
        style={{ borderColor: 'var(--ml-line-strong)' }}
      >
        <span className="text-[#505050] font-semibold mr-1">对比批次:</span>
        {completedJobs.length === 0 && <span className="text-[#7a7a7a]">暂无包含粒子数据的任务</span>}
        {completedJobs.map((j, idx) => {
          const active = effectiveIds.includes(j.job_id);
          const color = PALETTE[idx % PALETTE.length];
          return (
            <button
              key={j.job_id}
              onClick={() => onToggleCompare(j.job_id)}
              className="inline-flex items-center gap-1.5 px-2 h-5 border cursor-pointer"
              style={
                active
                  ? { background: 'var(--ml-select)', borderColor: 'var(--ml-blue)', color: '#212121' }
                  : { background: '#F8F8F8', borderColor: '#C8C8C8', color: '#505050' }
              }
            >
              <span className="w-2.5 h-2.5 shrink-0" style={{ background: active ? color : '#BDBDBD' }} />
              <span>
                {j.name} ({j.sized_particle_count})
              </span>
            </button>
          );
        })}
      </div>

      {/* Main Chart + Summary Table */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
          <div className="ml-panel-header">
            <span className="font-semibold">多批次粒径分布图 (MATLAB 论文级白底 · 屏幕与导出完全一致)</span>
            <span className="text-[11px] font-mono-num text-[#505050]">
              {plotMode.toUpperCase()} · {binCount} bins · Conf ≥ {minConfidence.toFixed(2)}
              {dMinInput || dMaxInput ? ` · D[${dMinInput || '0'},${dMaxInput || '∞'}]μm` : ''}
              {zMinInput || zMaxInput ? ` · Z[${zMinInput || '0'},${zMaxInput || '∞'}]mm` : ''}
            </span>
          </div>
          <div className="p-2 bg-white">
            <div ref={chartRef} className="w-full h-[380px]" />
          </div>
        </div>

        {/* Publication Summary Table (MATLAB uitable) */}
        {data && data.batches.length > 0 && (
          <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
            <div className="ml-panel-title-focus">
              <span>多批次粒径与景深汇总表 (Summary Metrics)</span>
              <span className="font-mono-num font-normal text-[11px] text-white/80">{data.batches.length} 批次</span>
            </div>
            <div className="overflow-x-auto">
              <table className="ml-table font-mono-num">
                <thead>
                  <tr>
                    <th className="font-sans">批次名称</th>
                    <th className="font-sans">模式</th>
                    <th className="font-sans">总颗粒 / 定径</th>
                    <th>D10 (μm)</th>
                    <th>D50 (μm)</th>
                    <th>D90 (μm)</th>
                    <th>Mean ± Std (μm)</th>
                    <th className="text-[#005A9E]">SMD D32 (μm)</th>
                    <th>Z 范围 (mm)</th>
                  </tr>
                </thead>
                <tbody>
                  {data.batches.map((b, idx) => (
                    <tr key={b.job_id}>
                      <td className="font-sans font-semibold text-[#212121]">
                        <span className="inline-flex items-center gap-2">
                          <span className="w-2.5 h-2.5 shrink-0" style={{ backgroundColor: PALETTE[idx % PALETTE.length] }} />
                          {b.name}
                        </span>
                      </td>
                      <td className="text-[#505050]">
                        {b.optics} · {b.focus_mode}
                      </td>
                      <td>
                        {b.total_particles} / <span className="text-[#2E6B1F] font-semibold">{b.sized_particles}</span>
                      </td>
                      <td>{b.d10_um?.toFixed(2) ?? '—'}</td>
                      <td className="text-[#2E6B1F] font-semibold">{b.d50_um?.toFixed(2) ?? '—'}</td>
                      <td>{b.d90_um?.toFixed(2) ?? '—'}</td>
                      <td>{b.mean_um != null && b.std_um != null ? `${b.mean_um.toFixed(2)} ± ${b.std_um.toFixed(2)}` : '—'}</td>
                      <td className="text-[#005A9E] font-semibold">{b.smd_d32_um?.toFixed(2) ?? '—'}</td>
                      <td className="text-[#505050]">
                        {b.min_z_mm != null && b.max_z_mm != null ? `${b.min_z_mm.toFixed(1)} – ${b.max_z_mm.toFixed(1)}` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
