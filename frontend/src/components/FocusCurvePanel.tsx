import React, { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import { Activity, AlertTriangle, Check, CheckCircle2, Crosshair, Loader2, ShieldAlert, Table2, Trash2, Undo2 } from 'lucide-react';
import { api } from '../api/client';
import type { FocusCurveResponse, ParticleRecheckResponse, ParticleRecord } from '../api/types';

interface FocusCurvePanelProps {
  jobId: string;
  frameIndex: number;
  particles: ParticleRecord[];
  minConfidence: number;
  selectedParticle: ParticleRecord | null;
  onSelectParticle: (p: ParticleRecord | null) => void;
  onJumpToZ: (zMm: number) => void;
  onParticlesMutated: (nextSelect?: ParticleRecord | null) => void;
}

interface FocusStatusBadgeMeta {
  label: string;
  bg: string;
  border: string;
  color: string;
}

const FOCUS_STATUS_META: Record<string, FocusStatusBadgeMeta> = {
  accepted_consensus_tog: {
    label: '共识精聚焦 (ToG+Dubois 一致)',
    bg: '#E6F4E6',
    border: '#81C784',
    color: '#1B5E20',
  },
  accepted_dubois_override: {
    label: '复场纠偏 (Dubois 否决跳峰)',
    bg: '#E8F3FC',
    border: '#64A6DF',
    color: '#00457C',
  },
  accepted_complex_tog: {
    label: '复场精聚焦 (ToG/GoG)',
    bg: '#EFF8F0',
    border: '#A5D6A7',
    color: '#2E6B1F',
  },
  accepted_complex_dubois: {
    label: '复场精聚焦 (Dubois)',
    bg: '#F0F6FC',
    border: '#8DB6DC',
    color: '#005A9E',
  },
  flat_keep_coarse: {
    label: '平峰保留粗深度',
    bg: '#FFF8E1',
    border: '#E3C36A',
    color: '#8A5A00',
  },
  suppressed_coplanar_duplicate: {
    label: '同平面重复轮廓合并',
    bg: '#FFF8E1',
    border: '#D9A326',
    color: '#8A5A00',
  },
  suppressed_large_particle_shadow: {
    label: '大颗粒离焦阴影剔除',
    bg: '#FCE7F3',
    border: '#DB2777',
    color: '#9D174D',
  },
  manual_refined: {
    label: '手动框选复算',
    bg: '#F3E8FF',
    border: '#C084FC',
    color: '#6B21A8',
  },
  accepted: {
    label: '传统光强精聚焦',
    bg: '#F5F5F5',
    border: '#BDBDBD',
    color: '#424242',
  },
  focus_without_contour: {
    label: '已聚焦 (无有效轮廓)',
    bg: '#FFF8E1',
    border: '#E3C36A',
    color: '#8A5A00',
  },
  board_consensus: {
    label: '标定板统一焦面',
    bg: '#F5F5F5',
    border: '#BDBDBD',
    color: '#424242',
  },
};

function getFocusStatusMeta(status?: string | null): FocusStatusBadgeMeta | null {
  if (!status) return null;
  return (
    FOCUS_STATUS_META[status] ?? {
      label: status,
      bg: '#F5F5F5',
      border: '#CCCCCC',
      color: '#404040',
    }
  );
}

function RoiPreview({ curve, focused = false }: { curve: FocusCurveResponse; focused?: boolean }) {
  const [x0, y0, x1, y1] = curve.roi_bbox_px;
  const width = x1 - x0;
  const height = y1 - y0;
  const { box_left_px, box_top_px, box_right_px, box_bottom_px } = curve.particle;
  const left = Math.max(x0, box_left_px);
  const top = Math.max(y0, box_top_px);
  const right = Math.min(x1, box_right_px);
  const bottom = Math.min(y1, box_bottom_px);
  const hasBox = width > 0 && height > 0 && right > left && bottom > top;
  const png = focused ? curve.roi_focused_base64_png : curve.roi_raw_base64_png;
  const label = focused ? '聚焦重建 ROI' : '原始全息 ROI';

  return (
    <div className="relative aspect-square bg-black border" style={{ borderColor: focused ? '#0072BD' : '#262626' }}>
      <img
        src={`data:image/png;base64,${png}`}
        alt={`${label} · 颗粒 #${curve.particle_id}`}
        className="absolute inset-0 h-full w-full object-contain"
        style={{ imageRendering: 'pixelated' }}
      />
      {hasBox && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 overflow-hidden"
          style={{ width: `${100 * Math.min(1, width / height)}%`, height: `${100 * Math.min(1, height / width)}%` }}
        >
          <div
            className="absolute border-2 border-[#FFD54F]"
            style={{
              left: `${100 * (left - x0) / width}%`,
              top: `${100 * (top - y0) / height}%`,
              width: `${100 * (right - left) / width}%`,
              height: `${100 * (bottom - top) / height}%`,
              boxShadow: '0 0 0 1px rgb(0 0 0 / 70%)',
            }}
          />
        </div>
      )}
    </div>
  );
}

export const FocusCurvePanel: React.FC<FocusCurvePanelProps> = ({
  jobId,
  frameIndex,
  particles,
  minConfidence,
  selectedParticle,
  onSelectParticle,
  onJumpToZ,
  onParticlesMutated,
}) => {
  const chartDivRef = useRef<HTMLDivElement>(null);
  const chartInstRef = useRef<echarts.ECharts | null>(null);
  const [curveResult, setCurve] = useState<FocusCurveResponse | null>(null);
  const curve = curveResult?.job_id === jobId && curveResult.frame_index === frameIndex
    && curveResult.particle_id === selectedParticle?.particle_id ? curveResult : null;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [spanMm, setSpanMm] = useState(6.0);
  const [focusMethod, setFocusMethod] = useState<'complex_algo004' | 'legacy'>('complex_algo004');
  const [subTab, setSubTab] = useState<'curve' | 'table'>('curve');
  const [onlyValid, setOnlyValid] = useState(true);

  // Recheck & review states
  const [rechecking, setRechecking] = useState(false);
  const [recheckRes, setRecheckRes] = useState<ParticleRecheckResponse | null>(null);
  const [actionBusy, setActionBusy] = useState(false);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [lastDeleted, setLastDeleted] = useState<{ frame_index: number; particle_id: number } | null>(null);

  // Clear stale recheck card when switching particle
  useEffect(() => {
    setRecheckRes(null);
    setActionNotice(null);
  }, [selectedParticle?.frame_index, selectedParticle?.particle_id]);

  // Fetch focus curve when selectedParticle changes
  useEffect(() => {
    if (!jobId || !selectedParticle) {
      setCurve(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .focusCurve(
        jobId,
        selectedParticle.frame_index,
        selectedParticle.particle_id,
        spanMm,
        focusMethod === 'legacy' ? 0.25 : 0.15,
        focusMethod
      )
      .then((res) => {
        if (!cancelled) setCurve(res);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, selectedParticle, spanMm, focusMethod]);

  // Render MATLAB-style pure-white boxed ECharts dual-axis focus curve
  useEffect(() => {
    const el = chartDivRef.current;
    if (!el || subTab !== 'curve' || loading || !curve) {
      return;
    }
    // Critical fix: if the DOM div was recreated after loading toggle, dispose stale ECharts instance first!
    if (chartInstRef.current && chartInstRef.current.getDom() !== el) {
      chartInstRef.current.dispose();
      chartInstRef.current = null;
    }
    if (!chartInstRef.current) {
      chartInstRef.current = echarts.init(el, undefined, { renderer: 'canvas' });
    }
    const chart = chartInstRef.current;

    const nearestZLabel = curve.z_mm
      .reduce((a, b) => (Math.abs(b - curve.z_focus_mm) < Math.abs(a - curve.z_focus_mm) ? b : a))
      .toFixed(2);
    const nearestPeakLabel = curve.z_mm
      .reduce((a, b) => (Math.abs(b - curve.peak_z_mm) < Math.abs(a - curve.peak_z_mm) ? b : a))
      .toFixed(2);
    const isComplex = (curve.method ?? focusMethod) !== 'legacy';
    const primaryName = isComplex ? 'Dubois (复场主峰)' : 'Focus Score (旧版)';
    const secondaryName = isComplex ? 'ToG/GoG (稀疏度)' : 'Tenengrad (旧版)';
    const markLines: Array<Record<string, unknown>> = [
      {
        xAxis: nearestZLabel,
        lineStyle: { color: '#2E7D32', type: 'dashed', width: 1.5 },
        label: {
          position: 'insideEndTop',
          formatter: `当前 z=${curve.z_focus_mm.toFixed(2)}`,
          color: '#2E6B1F',
          backgroundColor: 'rgba(255,255,255,0.92)',
          borderColor: '#9CCB8C',
          borderWidth: 1,
          padding: [1, 4],
          fontSize: 10,
        },
      },
    ];
    if (Math.abs(curve.peak_z_mm - curve.z_focus_mm) >= 0.15) {
      markLines.push({
        xAxis: nearestPeakLabel,
        lineStyle: { color: '#D95319', type: 'dotted', width: 1.6 },
        label: {
          position: 'insideStartTop',
          formatter: `Peak ${curve.peak_z_mm.toFixed(2)}`,
          color: '#B43E0F',
          backgroundColor: 'rgba(255,255,255,0.92)',
          borderColor: '#F0B69C',
          borderWidth: 1,
          padding: [1, 4],
          fontSize: 10,
        },
      });
    }

    const option: echarts.EChartsOption = {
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
        top: 4,
        left: 'center',
        itemWidth: 16,
        itemHeight: 8,
        itemGap: 14,
        textStyle: { color: '#262626', fontSize: 10 },
      },
      grid: {
        left: 46,
        right: 46,
        top: 42,
        bottom: 32,
        show: true,
        borderColor: '#262626',
        borderWidth: 1,
        backgroundColor: '#FFFFFF',
      },
      xAxis: {
        type: 'category',
        data: curve.z_mm.map((v) => v.toFixed(2)),
        name: 'z (mm)',
        nameLocation: 'middle',
        nameGap: 20,
        nameTextStyle: { color: '#262626', fontSize: 10, fontWeight: 600 },
        axisLabel: { color: '#262626', fontSize: 9, interval: Math.max(1, Math.floor(curve.z_mm.length / 6)) },
        axisLine: { lineStyle: { color: '#262626', width: 1 } },
        axisTick: { show: true, inside: true, length: 4, lineStyle: { color: '#262626' } },
      },
      yAxis: [
        {
          type: 'value',
          name: isComplex ? 'Dubois' : 'Focus',
          nameTextStyle: { color: '#0072BD', fontSize: 9, fontWeight: 600 },
          axisLabel: { color: '#0072BD', fontSize: 9 },
          axisLine: { show: true, lineStyle: { color: '#262626', width: 1 } },
          axisTick: { show: true, inside: true, length: 4, lineStyle: { color: '#262626' } },
          splitLine: { lineStyle: { color: '#E4E4E4', type: 'dashed' } },
        },
        {
          type: 'value',
          name: isComplex ? 'ToG/GoG' : 'Tenengrad',
          nameTextStyle: { color: '#7E2F8E', fontSize: 9, fontWeight: 600 },
          axisLabel: { color: '#7E2F8E', fontSize: 9 },
          axisLine: { show: true, lineStyle: { color: '#262626', width: 1 } },
          axisTick: { show: true, inside: true, length: 4, lineStyle: { color: '#262626' } },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: primaryName,
          type: 'line',
          yAxisIndex: 0,
          data: curve.focus_score,
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { color: '#0072BD', width: 2 },
          itemStyle: { color: '#0072BD' },
          areaStyle: { color: 'rgba(0, 114, 189, 0.10)' },
          markLine: {
            symbol: 'none',
            silent: true,
            data: markLines as never,
          },
        },
        {
          name: secondaryName,
          type: 'line',
          yAxisIndex: 1,
          data: curve.tenengrad_score,
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { color: '#7E2F8E', width: 1.6, type: 'dotted' },
          itemStyle: { color: '#7E2F8E' },
        },
      ],
    };

    chart.setOption(option, true);
    chart.resize();
    chart.off('click');
    chart.on('click', (params: { name?: string }) => {
      const zVal = Number(params.name);
      if (Number.isFinite(zVal)) onJumpToZ(zVal);
    });

    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
    };
  }, [curve, loading, onJumpToZ, subTab]);

  useEffect(() => {
    return () => {
      chartInstRef.current?.dispose();
      chartInstRef.current = null;
    };
  }, []);

  const handleRecheck = async () => {
    if (!selectedParticle) return;
    setRechecking(true);
    setActionNotice(null);
    try {
      const res = await api.recheckParticle(jobId, selectedParticle.frame_index, selectedParticle.particle_id, {
        span_mm: Math.min(8, spanMm),
        step_mm: 0.05,
        auto_flag: true,
        method: focusMethod,
      });
      setRecheckRes(res);
      onParticlesMutated(selectedParticle);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRechecking(false);
    }
  };

  const handleApplyRefined = async () => {
    if (!selectedParticle || !recheckRes) return;
    setActionBusy(true);
    try {
      const res = await api.reviewParticle(jobId, selectedParticle.frame_index, selectedParticle.particle_id, {
        review_status: 'confirmed',
        apply_refined_z_mm: recheckRes.refined_z_mm,
        apply_refined_diameter_um: recheckRes.refined_diameter_um,
        apply_refined_longest_diameter_um: recheckRes.refined_longest_diameter_um ?? null,
        apply_refined_shortest_diameter_um: recheckRes.refined_shortest_diameter_um ?? null,
        apply_refined_circularity: recheckRes.refined_circularity,
        apply_focus_status: recheckRes.focus_status ?? null,
      });
      setActionNotice(`已采纳 0.05 mm 加密复算结果 (z=${recheckRes.refined_z_mm.toFixed(2)} mm)，不满意可随时点击「撤销修改」恢复原值`);
      onJumpToZ(recheckRes.refined_z_mm);
      onParticlesMutated(res.particle);
    } finally {
      setActionBusy(false);
    }
  };

  const handleUndoEdit = async (toOriginal = false) => {
    if (!selectedParticle) return;
    setActionBusy(true);
    setActionNotice(null);
    try {
      const res = await api.undoParticle(jobId, selectedParticle.frame_index, selectedParticle.particle_id, toOriginal);
      const rz = res.particle.reconstruction_z_mm;
      if (rz != null) onJumpToZ(rz);
      setActionNotice(
        toOriginal
          ? `已恢复为最初模型结果 (z=${rz != null ? rz.toFixed(2) : '—'} mm)`
          : `已撤销上一步加密修改 (z=${rz != null ? rz.toFixed(2) : '—'} mm)`
      );
      onParticlesMutated(res.particle);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setActionBusy(false);
    }
  };

  const handleUndoLastDelete = async () => {
    if (!lastDeleted) return;
    setActionBusy(true);
    setActionNotice(null);
    try {
      const res = await api.undoParticle(jobId, lastDeleted.frame_index, lastDeleted.particle_id, false);
      setLastDeleted(null);
      if (res.particle.reconstruction_z_mm != null) onJumpToZ(res.particle.reconstruction_z_mm);
      setActionNotice(`已撤销删除，恢复颗粒 F${res.particle.frame_index} #${res.particle.particle_id}`);
      onParticlesMutated(res.particle);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setActionBusy(false);
    }
  };

  const handleSetStatus = async (status: 'confirmed' | 'deleted') => {
    if (!selectedParticle) return;
    setActionBusy(true);
    setActionNotice(null);
    try {
      const idx = particles.findIndex(
        (p) => p.particle_id === selectedParticle.particle_id && p.frame_index === selectedParticle.frame_index
      );
      const res = await api.reviewParticle(jobId, selectedParticle.frame_index, selectedParticle.particle_id, {
        review_status: status,
      });
      if (status === 'deleted') {
        const nextCand = particles[idx + 1] ?? particles[idx - 1] ?? null;
        setLastDeleted({ frame_index: selectedParticle.frame_index, particle_id: selectedParticle.particle_id });
        setRecheckRes(null);
        onParticlesMutated(nextCand);
      } else {
        setActionNotice('已确认该颗粒测量有效');
        onParticlesMutated(res.particle);
      }
    } finally {
      setActionBusy(false);
    }
  };

  const confParticles = particles.filter((p) => p.confidence >= minConfidence);
  const filteredParticles = onlyValid ? confParticles.filter((p) => p.measurement_valid) : confParticles;

  return (
    <div
      className="h-full flex flex-col bg-white border-l overflow-hidden"
      style={{ borderColor: 'var(--ml-line-strong)', color: 'var(--ml-text)' }}
    >
      {/* MATLAB Editor Document Tabs */}
      <div className="ml-doctabs justify-between pr-2">
        <div className="flex items-end">
          <button onClick={() => setSubTab('curve')} className={`ml-doctab ${subTab === 'curve' ? 'is-active' : ''}`}>
            <Activity className="w-3.5 h-3.5 text-[#0072BD]" />
            <span>单粒子聚焦曲线</span>
          </button>
          <button onClick={() => setSubTab('table')} className={`ml-doctab ${subTab === 'table' ? 'is-active' : ''}`}>
            <Table2 className="w-3.5 h-3.5 text-[#505050]" />
            <span>粒子表 ({particles.length})</span>
          </button>
        </div>

        {subTab === 'curve' && (
          <div className="flex items-center gap-1 self-center">
            <select
              value={focusMethod}
              onChange={(e) => setFocusMethod(e.target.value as 'complex_algo004' | 'legacy')}
              className="ml-select !h-5 text-[10px]"
              title="切换单粒子聚焦曲线与 0.05mm 加密复查所用的物理评分器"
            >
              <option value="complex_algo004">复场 ALGO-004 v2</option>
              <option value="legacy">旧版光强</option>
            </select>
            <select
              value={spanMm}
              onChange={(e) => setSpanMm(Number(e.target.value))}
              className="ml-select !h-5 font-mono-num text-[11px]"
              title="轴向扫描半宽"
            >
              <option value={3}>±3 mm</option>
              <option value={6}>±6 mm</option>
              <option value={12}>±12 mm</option>
            </select>
          </div>
        )}
      </div>

      {/* Panel 4: Single-Particle Focus Curve & ROI Comparison */}
      {subTab === 'curve' ? (
        <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5 bg-[#F5F5F5]">
          {!selectedParticle ? (
            <div className="h-full flex flex-col items-center justify-center text-center text-[12px] px-4 gap-2 bg-white border" style={{ borderColor: 'var(--ml-line)', color: 'var(--ml-text-3)' }}>
              <Crosshair className="w-7 h-7 text-[#A0A0A0]" />
              <p>请在左侧 2D 视图点击任意粒子框，或切换到「粒子表」选择目标颗粒，即可毫秒级实时绘制轴向聚焦曲线与 ROI 对比。</p>
            </div>
          ) : (
            <>
              {/* Particle Summary Docked Block (MATLAB focused navy header + flat grid) */}
              <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
                <div className="ml-panel-title-focus">
                  <div className="flex items-center gap-2">
                    <span className="font-mono-num">
                      F{selectedParticle.frame_index} · #{selectedParticle.particle_id}
                    </span>
                    <span
                      className="text-[10px] px-1.5 h-4 leading-4 font-normal"
                      style={
                        selectedParticle.measurement_valid
                          ? { background: '#2E7D32', color: '#FFFFFF' }
                          : selectedParticle.size_reason?.startsWith('soot_rejected')
                          ? { background: '#A21CAF', color: '#FFFFFF' }
                          : { background: '#B07800', color: '#FFFFFF' }
                      }
                    >
                      {selectedParticle.measurement_valid
                        ? '有效定径'
                        : selectedParticle.size_reason?.startsWith('soot_rejected')
                        ? 'LP-SRV 烟炱剔除'
                        : selectedParticle.size_reason || '未定径'}
                    </span>
                  </div>
                  {selectedParticle.reconstruction_z_mm != null && (
                    <button
                      onClick={() => onJumpToZ(selectedParticle.reconstruction_z_mm!)}
                      className="px-2 h-[18px] text-[11px] font-normal text-white border border-white/40 hover:bg-white/15 cursor-pointer"
                    >
                      定位焦面
                    </button>
                  )}
                </div>

                {/* 6-cell structured physics grid */}
                <div className="grid grid-cols-3 text-[11px] font-mono-num">
                  {[
                    {
                      label: '聚焦深度 z',
                      val: selectedParticle.reconstruction_z_mm != null ? `${selectedParticle.reconstruction_z_mm.toFixed(2)} mm` : '—',
                      color: '#005A9E',
                    },
                    {
                      label: '等效粒径 D_eq',
                      val:
                        selectedParticle.apparent_equivalent_diameter_um != null
                          ? `${selectedParticle.apparent_equivalent_diameter_um.toFixed(2)} μm`
                          : '—',
                      color: '#2E6B1F',
                    },
                    {
                      label: '置信度 Conf',
                      val: selectedParticle.confidence.toFixed(3),
                      color: '#212121',
                    },
                    {
                      label: '长/短轴 Feret',
                      val:
                        selectedParticle.longest_diameter_um != null && selectedParticle.shortest_diameter_um != null
                          ? `${selectedParticle.longest_diameter_um.toFixed(1)}/${selectedParticle.shortest_diameter_um.toFixed(1)}`
                          : '—',
                      color: '#212121',
                    },
                    {
                      label: '圆形度 Circ',
                      val: selectedParticle.circularity != null ? selectedParticle.circularity.toFixed(3) : '—',
                      color: '#212121',
                    },
                    {
                      label: '质心 (μm)',
                      val:
                        selectedParticle.centroid_x_um != null && selectedParticle.centroid_y_um != null
                          ? `${Math.round(selectedParticle.centroid_x_um)},${Math.round(selectedParticle.centroid_y_um)}`
                          : '—',
                      color: '#212121',
                    },
                  ].map((cell, idx) => (
                    <div
                      key={cell.label}
                      className={`px-2 py-1.5 border-[#E6E6E6] ${idx % 3 !== 2 ? 'border-r' : ''} ${idx < 3 ? 'border-b' : ''}`}
                    >
                      <span className="block font-sans text-[10px] text-[#666666]">{cell.label}</span>
                      <span className="font-semibold" style={{ color: cell.color }}>
                        {cell.val}
                      </span>
                    </div>
                  ))}
                </div>

                {(() => {
                  const fsMeta = getFocusStatusMeta(selectedParticle.focus_status);
                  if (!fsMeta) return null;
                  const dz =
                    selectedParticle.coarse_z_mm != null && selectedParticle.reconstruction_z_mm != null
                      ? selectedParticle.reconstruction_z_mm - selectedParticle.coarse_z_mm
                      : null;
                  return (
                    <div
                      className="border-t px-2 py-1 text-[10px] flex items-center justify-between gap-1.5 flex-wrap"
                      style={{ borderColor: '#E6E6E6', background: '#FAFAFA' }}
                    >
                      <span
                        className="px-1.5 py-0.5 border font-semibold"
                        style={{ background: fsMeta.bg, borderColor: fsMeta.border, color: fsMeta.color }}
                        title={`精聚焦原始状态：${selectedParticle.focus_status}`}
                      >
                        {fsMeta.label}
                      </span>
                      <span className="font-mono-num text-[#505050]">
                        {dz != null ? `Δz ${dz >= 0 ? '+' : ''}${dz.toFixed(2)} mm` : ''}
                        {selectedParticle.focus_prominence != null
                          ? `${dz != null ? ' · ' : ''}峰显 ${selectedParticle.focus_prominence.toFixed(2)}`
                          : ''}
                      </span>
                    </div>
                  );
                })()}

                {(selectedParticle.large_review_triggered || selectedParticle.size_reason?.startsWith('soot_rejected')) && (() => {
                  const isRej = !selectedParticle.measurement_valid && selectedParticle.size_reason?.startsWith('soot_rejected');
                  const reasonMap: Record<string, string> = {
                    soot_rejected_diffuse_boundary: '弥散边界 (diffuse_boundary)',
                    soot_rejected_diffuse_ghost: '极弱鬼影 (diffuse_ghost)',
                    soot_rejected_dark_overflow: '暗影溢出 (dark_overflow)',
                    soot_rejected_flat_axial_focus: '轴向平峰 (flat_axial_focus)',
                    soot_rejected_pga_scale_mismatch: '尺度/PGA 失配 (pga_scale_mismatch)',
                    soot_rejected_stationary_plume: '驻点烟炱 (stationary_plume)',
                  };
                  const statusLabel = isRej
                    ? reasonMap[selectedParticle.size_reason] ?? selectedParticle.size_reason
                    : selectedParticle.large_review_status === 'pass_fast'
                    ? '快筛通过 (pass_fast)'
                    : '复查通过 (accepted)';
                  return (
                    <div
                      className="border-t px-2 py-1.5 text-[11px] space-y-1"
                      style={{
                        borderColor: '#E6E6E6',
                        background: isRej ? '#FDF4FF' : '#F4FBF5',
                      }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold" style={{ color: isRej ? '#86198F' : '#1B5E20' }}>
                          LP-SRV v2 大颗粒复查 · {statusLabel}
                        </span>
                        {selectedParticle.soot_score != null && (
                          <span
                            className="font-mono-num text-[10px] px-1.5 py-0.5 border"
                            style={{
                              borderColor: isRej ? '#D946EF' : '#81C784',
                              color: isRej ? '#86198F' : '#1B5E20',
                              background: '#FFFFFF',
                            }}
                          >
                            烟炱分 {selectedParticle.soot_score.toFixed(2)}
                          </span>
                        )}
                      </div>
                      <div className="grid grid-cols-4 gap-1 font-mono-num text-[10px] text-[#404040]">
                        <span>
                          不透明度{' '}
                          <strong>
                            {selectedParticle.local_contrast_norm != null
                              ? selectedParticle.local_contrast_norm.toFixed(2)
                              : '—'}
                          </strong>
                        </span>
                        <span>
                          外暗比{' '}
                          <strong>
                            {selectedParticle.outer_dark_frac_global != null
                              ? selectedParticle.outer_dark_frac_global.toFixed(2)
                              : '—'}
                          </strong>
                        </span>
                        <span>
                          尺度比{' '}
                          <strong>
                            {selectedParticle.scale_inflation_ratio != null
                              ? `${selectedParticle.scale_inflation_ratio.toFixed(1)}×`
                              : '—'}
                          </strong>
                        </span>
                        <span>
                          轴向峰{' '}
                          <strong>
                            {selectedParticle.axial_tenengrad_prominence != null
                              ? selectedParticle.axial_tenengrad_prominence.toFixed(2)
                              : '—'}
                          </strong>
                        </span>
                      </div>
                    </div>
                  );
                })()}
              </div>

              {/* ROI Raw vs Focused Side-by-Side */}
              {loading ? (
                <div className="py-10 flex items-center justify-center gap-2 text-[12px] text-[#005A9E] bg-white border" style={{ borderColor: 'var(--ml-line-strong)' }}>
                  <Loader2 className="w-4 h-4 animate-spin" /> GPU 实时扫描 49 层聚焦曲线...
                </div>
              ) : error ? (
                <div className="p-2.5 border text-[12px]" style={{ background: '#FBE9E9', borderColor: '#E3A3A3', color: '#A2142F' }}>
                  {error}
                </div>
              ) : (
                curve && (
                  <>
                    <div className="grid grid-cols-2 gap-2">
                      <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
                        <div className="ml-colhead justify-between font-mono-num">
                          <span className="font-sans">原始全息 ROI</span>
                          <span className="font-normal text-[#505050]">z=0</span>
                        </div>
                        <div className="p-1 bg-[#F0F0F0]">
                          <RoiPreview curve={curve} />
                        </div>
                      </div>
                      <div className="border bg-white" style={{ borderColor: 'var(--ml-blue)' }}>
                        <div
                          className="ml-colhead justify-between font-mono-num"
                          style={{ background: 'var(--ml-select-soft)', color: '#00457C', borderColor: '#8DB6DC' }}
                        >
                          <span className="font-sans">聚焦重建 ROI</span>
                          <span className="font-normal">z={curve.z_focus_mm.toFixed(2)}mm</span>
                        </div>
                        <div className="p-1 bg-[#F0F0F0]">
                          <RoiPreview curve={curve} focused />
                        </div>
                      </div>
                    </div>

                    {/* Axial Focus Curve Chart (Pure White MATLAB Figure) */}
                    <div className="border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
                      <div className="ml-colhead justify-between font-mono-num">
                        <span className="font-sans flex items-center gap-1.5 min-w-0">
                          <span className="truncate">
                            {curve.method === 'legacy'
                              ? '轴向聚焦曲线 (旧版光强 · 点击跳转 Z)'
                              : '复数波前共识曲线 (ALGO-004 v2 · 点击跳转 Z)'}
                          </span>
                          {curve.method !== 'legacy' && curve.has_bg_eff_s2 && (
                            <span
                              className="px-1 text-[9px] border shrink-0"
                              style={{ background: '#E8F3FC', borderColor: '#8DB6DC', color: '#00457C' }}
                              title="已加载帧级 POD 同源背景 bg_eff_s2，与批处理 100% 同源"
                            >
                              POD同源
                            </span>
                          )}
                        </span>
                        <button
                          type="button"
                          onClick={() => onJumpToZ(curve.peak_z_mm)}
                          className="font-normal text-[#005A9E] hover:underline cursor-pointer shrink-0"
                          title={
                            curve.focus_status_label
                              ? `当前曲线判定：${curve.focus_status_label}（点击直接跳转 Z 切片到主峰）`
                              : '点击直接跳转 Z 切片到当前曲线主峰'
                          }
                        >
                          Peak {curve.peak_z_mm.toFixed(2)} mm · {curve.compute_ms.toFixed(1)} ms
                        </button>
                      </div>
                      {curve.method !== 'legacy' && curve.focus_status && (() => {
                        const cMeta = getFocusStatusMeta(curve.focus_status);
                        if (!cMeta) return null;
                        return (
                          <div
                            className="px-2 py-0.5 text-[10px] border-b flex items-center justify-between gap-2"
                            style={{ borderColor: '#E6E6E6', background: '#FAFAFA' }}
                          >
                            <span style={{ color: cMeta.color }} className="font-medium">
                              曲线判定：{cMeta.label}
                            </span>
                            <span className="font-mono-num text-[#666666]">
                              {curve.dubois_peak_z_mm != null ? `Dub ${curve.dubois_peak_z_mm.toFixed(2)}` : ''}
                              {curve.tog_peak_z_mm != null ? ` / ToG ${curve.tog_peak_z_mm.toFixed(2)} mm` : ''}
                            </span>
                          </div>
                        );
                      })()}
                      <div ref={chartDivRef} className="w-full h-56" />
                    </div>

                    {/* Manual Review Action Bar (Below Focus Curve: Doubtful Recheck / Delete FP / Confirm) */}
                    <div className="border bg-white p-2 space-y-2" style={{ borderColor: 'var(--ml-line-strong)' }}>
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-semibold text-[#262626]">人工复核与异常处置</span>
                        <span className="font-mono-num text-[10px] text-[#666666]">
                          状态: {selectedParticle.review_status === 'confirmed' ? '已确认' : selectedParticle.review_status === 'flagged' ? '存疑已标记' : '待复核'}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5">
                        <button
                          type="button"
                          onClick={handleRecheck}
                          disabled={rechecking || actionBusy}
                          className="ml-btn !h-7 text-[11px]"
                          style={{ borderColor: '#E3C36A', background: '#FFF9E8', color: '#8A5A00' }}
                          title="对该颗粒执行 0.05mm 超细步长加密扫焦与火焰烟炱风险筛查"
                        >
                          {rechecking ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <AlertTriangle className="w-3.5 h-3.5" />}
                          <span>存疑·加密复查</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSetStatus('deleted')}
                          disabled={actionBusy}
                          className="ml-btn !h-7 text-[11px]"
                          style={{ borderColor: '#E3A3A3', background: '#FBE9E9', color: '#A2142F' }}
                          title="将模型误识别的烟炱/背景噪声从 2D/3D/统计结果中删除"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                          <span>删除·误识别</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSetStatus('confirmed')}
                          disabled={actionBusy}
                          className="ml-btn !h-7 text-[11px]"
                          style={{ borderColor: '#9CCB8C', background: '#E6F4E6', color: '#2E6B1F' }}
                          title="标记该颗粒测量准确无误"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          <span>确认有效</span>
                        </button>
                      </div>

                      {selectedParticle.has_undo && (
                        <div
                          className="px-2 py-1.5 text-[11px] border flex items-center justify-between gap-2"
                          style={{ background: '#F0F6FC', borderColor: '#8DB6DC', color: '#00457C' }}
                        >
                          <div className="min-w-0 font-mono-num text-[10px]">
                            <span className="font-sans font-semibold">已修改 ({selectedParticle.undo_depth ?? 1}次)</span>
                            {selectedParticle.original_z_mm != null && (
                              <span className="ml-1.5 text-[#505050]">
                                原 z={selectedParticle.original_z_mm.toFixed(2)}mm
                                {selectedParticle.original_diameter_um != null
                                  ? ` · D=${selectedParticle.original_diameter_um.toFixed(1)}μm`
                                  : ''}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1 shrink-0">
                            <button
                              type="button"
                              onClick={() => handleUndoEdit(false)}
                              disabled={actionBusy}
                              className="ml-btn ml-btn-sm"
                              style={{ borderColor: '#0072BD', color: '#005A9E', background: '#FFFFFF' }}
                              title="撤销最近一次加密修改，恢复上一步结果"
                            >
                              <Undo2 className="w-3 h-3" /> 撤销修改
                            </button>
                            {(selectedParticle.undo_depth ?? 0) > 1 && (
                              <button
                                type="button"
                                onClick={() => handleUndoEdit(true)}
                                disabled={actionBusy}
                                className="ml-btn ml-btn-sm"
                                title="直接还原为最初模型输出"
                              >
                                还原初始
                              </button>
                            )}
                          </div>
                        </div>
                      )}

                      {lastDeleted && (
                        <div
                          className="px-2 py-1 text-[11px] border flex items-center justify-between gap-2"
                          style={{ background: '#FFF9E8', borderColor: '#E3C36A', color: '#8A5A00' }}
                        >
                          <span className="font-mono-num">
                            已删除 F{lastDeleted.frame_index} #{lastDeleted.particle_id}（统计/3D/导出已同步更新）
                          </span>
                          <button
                            type="button"
                            onClick={handleUndoLastDelete}
                            disabled={actionBusy}
                            className="ml-btn ml-btn-sm shrink-0"
                            style={{ borderColor: '#D9822B', background: '#FFFFFF', color: '#8A5A00' }}
                          >
                            <Undo2 className="w-3 h-3" /> 撤销删除
                          </button>
                        </div>
                      )}

                      {actionNotice && (
                        <div className="px-2 py-1 text-[11px] border" style={{ background: '#E6F4E6', borderColor: '#9CCB8C', color: '#2E6B1F' }}>
                          {actionNotice}
                        </div>
                      )}

                      {/* Dense Recheck Forensic Result Card */}
                      {recheckRes && (
                        <div
                          className="p-2 border space-y-1.5 text-[11px]"
                          style={{
                            background:
                              recheckRes.verdict === 'likely_soot_false_positive'
                                ? '#FBE9E9'
                                : recheckRes.verdict === 'uncertain'
                                  ? '#FFF9E8'
                                  : '#E6F4E6',
                            borderColor:
                              recheckRes.verdict === 'likely_soot_false_positive'
                                ? '#E3A3A3'
                                : recheckRes.verdict === 'uncertain'
                                  ? '#E3C36A'
                                  : '#9CCB8C',
                          }}
                        >
                          <div className="flex items-center justify-between gap-1 font-semibold">
                            <span className="flex items-center gap-1">
                              <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                              {recheckRes.verdict_label}
                            </span>
                            <span className="font-mono-num text-[10px]">{recheckRes.compute_ms.toFixed(0)} ms</span>
                          </div>
                          <div className="grid grid-cols-3 gap-1 font-mono-num text-[10px] bg-white/80 p-1.5 border border-black/10">
                            <div>
                              <span className="text-[#666] block">加密焦面 z</span>
                              <strong className="text-[#005A9E]">{recheckRes.refined_z_mm.toFixed(2)} mm</strong>
                            </div>
                            <div>
                              <span className="text-[#666] block">复算粒径 D</span>
                              <strong className="text-[#2E6B1F]">
                                {recheckRes.refined_diameter_um != null ? `${recheckRes.refined_diameter_um.toFixed(1)} μm` : '无轮廓'}
                              </strong>
                            </div>
                            <div>
                              <span className="text-[#666] block">烟炱风险/峰显</span>
                              <strong className={recheckRes.soot_risk_score >= 0.5 ? 'text-[#A2142F]' : 'text-[#262626]'}>
                                {(recheckRes.soot_risk_score * 100).toFixed(0)}% / {recheckRes.peak_prominence.toFixed(2)}
                              </strong>
                            </div>
                          </div>
                          {recheckRes.reasons.length > 0 && (
                            <ul className="list-disc pl-4 space-y-0.5 text-[10px] text-[#333]">
                              {recheckRes.reasons.map((r, i) => (
                                <li key={i}>{r}</li>
                              ))}
                            </ul>
                          )}
                          <div className="flex items-center justify-end gap-1.5 pt-0.5">
                            <button
                              type="button"
                              onClick={handleApplyRefined}
                              disabled={actionBusy}
                              className="ml-btn ml-btn-sm ml-btn-primary"
                            >
                              <Check className="w-3 h-3" /> 采纳复算参数
                            </button>
                            <button
                              type="button"
                              onClick={() => handleSetStatus('deleted')}
                              disabled={actionBusy}
                              className="ml-btn ml-btn-sm"
                              style={{ borderColor: '#E3A3A3', color: '#A2142F' }}
                            >
                              直接删除
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  </>
                )
              )}
            </>
          )}
        </div>
      ) : (
        /* Frame Particle Table (MATLAB uitable) */
        <div className="flex-1 flex flex-col min-h-0">
          <div className="ml-colhead justify-between">
            <span className="font-mono-num font-normal text-[#505050]">
              帧 #{frameIndex} · 显示 {filteredParticles.length}/{particles.length}
            </span>
            <label className="ml-check text-[11px] font-normal">
              <input type="checkbox" checked={onlyValid} onChange={(e) => setOnlyValid(e.target.checked)} />
              仅有效定径
            </label>
          </div>
          <div className="flex-1 overflow-y-auto bg-white">
            <table className="ml-table font-mono-num">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Z (mm)</th>
                  <th>D (μm)</th>
                  <th>Conf</th>
                  <th>Circ</th>
                </tr>
              </thead>
              <tbody>
                {filteredParticles.map((p) => {
                  const sel = selectedParticle?.particle_id === p.particle_id && selectedParticle?.frame_index === p.frame_index;
                  return (
                    <tr
                      key={`${p.frame_index}-${p.particle_id}`}
                      onClick={() => {
                        onSelectParticle(p);
                        if (p.reconstruction_z_mm != null) onJumpToZ(p.reconstruction_z_mm);
                        setSubTab('curve');
                      }}
                      className={`cursor-pointer ${sel ? 'is-selected' : ''}`}
                    >
                      <td className="text-[#505050]">#{p.particle_id}</td>
                      <td className="text-[#005A9E]">{p.reconstruction_z_mm?.toFixed(2) ?? '—'}</td>
                      <td className="text-[#2E6B1F]">{p.apparent_equivalent_diameter_um?.toFixed(1) ?? '—'}</td>
                      <td>{p.confidence.toFixed(2)}</td>
                      <td>{p.circularity?.toFixed(2) ?? '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
