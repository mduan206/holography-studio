import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Aperture,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Eye,
  Flame,
  Image as ImageIcon,
  Layers,
  Loader2,
  Maximize2,
  Pause,
  Play,
  SlidersHorizontal,
  SquareDashedMousePointer,
} from 'lucide-react';
import { api } from '../api/client';
import type { FrameSummary, ParticleRecord, RawDiagResult } from '../api/types';
import { NumericInput } from './NumericInput';

type BaseViewMode = 'zslice' | 'all_focus' | 'raw';
type DiagOverlayMode =
  | 'none'
  | 'alpha_pod'
  | 'alpha_static'
  | 'focus_attn'
  | 'k_eff'
  | 'w_raw'
  | 'w_static'
  | 'w_pod'
  | 'sheath_mov'
  | 'sheath_l2';

/** MATLAB-style axes margins around the image (room for tick labels). */
const AX_PAD_X = 44;
const AX_PAD_Y = 26;
const FIGURE_BG = '#F0F0F0';

function niceStep(range: number, target: number): number {
  const raw = range / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(Math.max(1e-9, raw))));
  const n = raw / mag;
  const s = n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10;
  return s * mag;
}

interface WebGL2HologramViewerProps {
  jobId: string;
  frames: FrameSummary[];
  frameIndex: number;
  onFrameIndexChange: (idx: number) => void;
  zMm: number;
  onZMmChange: (z: number) => void;
  particles: ParticleRecord[];
  minConfidence: number;
  onMinConfidenceChange: (v: number) => void;
  selectedParticle: ParticleRecord | null;
  onSelectParticle: (p: ParticleRecord) => void;
  onParticleCreated: (p: ParticleRecord) => void;
}

const VERT_SRC = `#version 300 es
in vec2 aPos;
in vec2 aUv;
out vec2 vUv;
uniform vec2 uScale;
uniform vec2 uOffset;
void main() {
  vUv = aUv;
  vec2 pos = aPos * uScale + uOffset;
  gl_Position = vec4(pos, 0.0, 1.0);
}`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uBaseTex;
uniform sampler2D uDiagTex;
uniform int uIsRgbBase;
uniform float uGain;
uniform float uBias;
uniform int uInvert;
uniform int uHasDiag;
uniform float uDiagOpacity;
uniform int uColormap; // 0=Inferno, 1=Viridis, 2=Turbo

vec3 inferno(float t) {
  vec3 c0 = vec3(0.001, 0.000, 0.014);
  vec3 c1 = vec3(0.341, 0.062, 0.429);
  vec3 c2 = vec3(0.735, 0.215, 0.330);
  vec3 c3 = vec3(0.978, 0.557, 0.035);
  vec3 c4 = vec3(0.988, 0.998, 0.645);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 viridis(float t) {
  vec3 c0 = vec3(0.267, 0.005, 0.329);
  vec3 c1 = vec3(0.229, 0.322, 0.545);
  vec3 c2 = vec3(0.127, 0.566, 0.550);
  vec3 c3 = vec3(0.369, 0.788, 0.382);
  vec3 c4 = vec3(0.993, 0.906, 0.144);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 turbo(float t) {
  vec3 c0 = vec3(0.189, 0.071, 0.232);
  vec3 c1 = vec3(0.172, 0.505, 0.945);
  vec3 c2 = vec3(0.184, 0.855, 0.565);
  vec3 c3 = vec3(0.953, 0.725, 0.145);
  vec3 c4 = vec3(0.663, 0.090, 0.055);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

void main() {
  vec3 baseCol;
  if (uIsRgbBase == 1) {
    baseCol = texture(uBaseTex, vUv).rgb;
    baseCol = clamp((baseCol - 0.5) * uGain + 0.5 + uBias, 0.0, 1.0);
  } else {
    float g = texture(uBaseTex, vUv).r;
    g = clamp((g - 0.5) * uGain + 0.5 + uBias, 0.0, 1.0);
    if (uInvert == 1) g = 1.0 - g;
    baseCol = vec3(g);
  }

  if (uHasDiag == 1 && uDiagOpacity > 0.001) {
    float d = texture(uDiagTex, vUv).r;
    vec3 heat = uColormap == 0 ? inferno(d) : (uColormap == 1 ? viridis(d) : turbo(d));
    float alpha = clamp(uDiagOpacity * smoothstep(0.02, 0.85, d), 0.0, 0.92);
    baseCol = mix(baseCol, heat, alpha);
  }

  fragColor = vec4(baseCol, 1.0);
}`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || 'Shader compile error');
  }
  return sh;
}

export const WebGL2HologramViewer: React.FC<WebGL2HologramViewerProps> = ({
  jobId,
  frames,
  frameIndex,
  onFrameIndexChange,
  zMm,
  onZMmChange,
  particles,
  minConfidence,
  onMinConfidenceChange,
  selectedParticle,
  onSelectParticle,
  onParticleCreated,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const glCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);

  const [baseMode, setBaseMode] = useState<BaseViewMode>('zslice');
  const [diagMode, setDiagMode] = useState<DiagOverlayMode>('none');
  const [diagOpacity, setDiagOpacity] = useState(0.55);
  const [diagColormap, setDiagColormap] = useState<0 | 1 | 2>(0);
  const [diagStats, setDiagStats] = useState<RawDiagResult | null>(null);

  const [showBoxes, setShowBoxes] = useState(true);
  const [tightContourBoxes, setTightContourBoxes] = useState(true);
  const [validOnlyBoxes, setValidOnlyBoxes] = useState(false);
  const [showSootRejected, setShowSootRejected] = useState(true);
  const [showSuppressedAlgo007, setShowSuppressedAlgo007] = useState(false);
  const [highlightNearZ, setHighlightNearZ] = useState(true);
  const [gain, setGain] = useState(1.1);
  const [bias, setBias] = useState(0.0);
  const [invert, setInvert] = useState(false);
  const [autoContrast, setAutoContrast] = useState(false);

  const [reconMs, setReconMs] = useState<number | null>(null);
  const [imgSize, setImgSize] = useState<{ w: number; h: number }>({ w: 1280, h: 1024 });
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [cursorPx, setCursorPx] = useState<{ x: number; y: number } | null>(null);
  const [playing, setPlaying] = useState(false);

  // Manual ROI box draw -> dense GPU recompute
  const [roiDrawMode, setRoiDrawMode] = useState(false);
  const [roiDraft, setRoiDraft] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [roiComputing, setRoiComputing] = useState(false);
  const [roiNotice, setRoiNotice] = useState<string | null>(null);

  // WebGL resources refs
  const glStateRef = useRef<{
    gl: WebGL2RenderingContext;
    prog: WebGLProgram;
    baseTex: WebGLTexture;
    diagTex: WebGLTexture;
    isRgbBase: boolean;
    hasDiag: boolean;
  } | null>(null);

  // Latest-wins Z-slice streaming queue (zero lag while dragging slider)
  const inFlightRef = useRef(false);
  const pendingZRef = useRef<number | null>(null);
  const draggingRef = useRef<{ active: boolean; startX: number; startY: number; panX: number; panY: number; moved: boolean }>({
    active: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
    moved: false,
  });

  const currentFrame = frames.find((f) => f.frame_index === frameIndex) ?? frames[0];

  // Initialize WebGL2 context once
  useEffect(() => {
    const canvas = glCanvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
    if (!gl) return;

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const quad = new Float32Array([
      -1, -1, 0, 1,
      1, -1, 1, 1,
      -1, 1, 0, 0,
      1, 1, 1, 0,
    ]);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

    const locPos = gl.getAttribLocation(prog, 'aPos');
    const locUv = gl.getAttribLocation(prog, 'aUv');
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(locUv);
    gl.vertexAttribPointer(locUv, 2, gl.FLOAT, false, 16, 8);

    const createTex = () => {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([16]));
      return tex;
    };

    const baseTex = createTex();
    const diagTex = createTex();
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    glStateRef.current = { gl, prog, baseTex, diagTex, isRgbBase: false, hasDiag: false };
    return () => {
      gl.deleteTexture(baseTex);
      gl.deleteTexture(diagTex);
      gl.deleteProgram(prog);
      glStateRef.current = null;
    };
  }, []);

  // Compute aspect-fit image box inside canvas
  const getRenderTransform = useCallback(() => {
    const el = containerRef.current;
    if (!el) return { scaleX: 1, scaleY: 1, cw: 1, ch: 1, fitW: 1, fitH: 1 };
    const cw = Math.max(1, el.clientWidth);
    const ch = Math.max(1, el.clientHeight);
    const imgAspect = imgSize.w / Math.max(1, imgSize.h);
    const availW = Math.max(1, cw - 2 * AX_PAD_X);
    const availH = Math.max(1, ch - 2 * AX_PAD_Y);
    const canvasAspect = availW / availH;
    let fitW = availW;
    let fitH = availH;
    if (canvasAspect > imgAspect) {
      fitH = availH;
      fitW = availH * imgAspect;
    } else {
      fitW = availW;
      fitH = availW / imgAspect;
    }
    const scaleX = (fitW / cw) * zoom;
    const scaleY = (fitH / ch) * zoom;
    return { scaleX, scaleY, cw, ch, fitW, fitH };
  }, [imgSize.h, imgSize.w, zoom]);

  // Draw WebGL2 + 2D Vector Overlay
  const renderFrame = useCallback(() => {
    const st = glStateRef.current;
    const glCanvas = glCanvasRef.current;
    const ovCanvas = overlayCanvasRef.current;
    const container = containerRef.current;
    if (!st || !glCanvas || !ovCanvas || !container) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, container.clientWidth);
    const ch = Math.max(1, container.clientHeight);
    if (glCanvas.width !== Math.round(cw * dpr) || glCanvas.height !== Math.round(ch * dpr)) {
      glCanvas.width = Math.round(cw * dpr);
      glCanvas.height = Math.round(ch * dpr);
      ovCanvas.width = Math.round(cw * dpr);
      ovCanvas.height = Math.round(ch * dpr);
    }

    const { scaleX, scaleY } = getRenderTransform();
    const { gl, prog } = st;
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);
    gl.clearColor(0.941, 0.941, 0.941, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(prog);

    gl.uniform2f(gl.getUniformLocation(prog, 'uScale'), scaleX, scaleY);
    gl.uniform2f(gl.getUniformLocation(prog, 'uOffset'), (2 * pan.x) / cw, (-2 * pan.y) / ch);
    gl.uniform1i(gl.getUniformLocation(prog, 'uIsRgbBase'), st.isRgbBase ? 1 : 0);
    gl.uniform1f(gl.getUniformLocation(prog, 'uGain'), gain);
    gl.uniform1f(gl.getUniformLocation(prog, 'uBias'), bias);
    gl.uniform1i(gl.getUniformLocation(prog, 'uInvert'), invert ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'uHasDiag'), st.hasDiag && diagMode !== 'none' ? 1 : 0);
    gl.uniform1f(gl.getUniformLocation(prog, 'uDiagOpacity'), diagOpacity);
    gl.uniform1i(gl.getUniformLocation(prog, 'uColormap'), diagColormap);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, st.baseTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'uBaseTex'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, st.diagTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'uDiagTex'), 1);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 2D Overlay: MATLAB axes (clip margins, box, inward ticks) + particle boxes
    const ctx = ovCanvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const imgLeft = cw * 0.5 + pan.x - cw * 0.5 * scaleX;
    const imgTop = ch * 0.5 + pan.y - ch * 0.5 * scaleY;
    const pxScaleX = (cw * scaleX) / Math.max(1, imgSize.w);
    const pxScaleY = (ch * scaleY) / Math.max(1, imgSize.h);

    const ax0 = Math.max(AX_PAD_X, imgLeft);
    const ay0 = Math.max(AX_PAD_Y, imgTop);
    const ax1 = Math.min(cw - AX_PAD_X, imgLeft + cw * scaleX);
    const ay1 = Math.min(ch - AX_PAD_Y, imgTop + ch * scaleY);
    const hasAxes = ax1 - ax0 > 4 && ay1 - ay0 > 4;

    // Clip image to axes area by painting figure background around it
    ctx.fillStyle = FIGURE_BG;
    if (hasAxes) {
      ctx.fillRect(0, 0, cw, ay0);
      ctx.fillRect(0, ay1, cw, ch - ay1);
      ctx.fillRect(0, ay0, ax0, ay1 - ay0);
      ctx.fillRect(ax1, ay0, cw - ax1, ay1 - ay0);
    } else {
      ctx.fillRect(0, 0, cw, ch);
    }

    if (hasAxes) {
      ctx.strokeStyle = '#262626';
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(ax0) + 0.5, Math.round(ay0) + 0.5, Math.round(ax1 - ax0) - 1, Math.round(ay1 - ay0) - 1);

      ctx.font = '10px Arial, Helvetica, sans-serif';
      ctx.fillStyle = '#262626';
      const tick = 5;
      // X ticks (image columns)
      const vx0 = (ax0 - imgLeft) / pxScaleX;
      const vx1 = (ax1 - imgLeft) / pxScaleX;
      const sx = niceStep(vx1 - vx0, (ax1 - ax0) / 80);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.beginPath();
      for (let v = Math.ceil(vx0 / sx) * sx; v <= vx1 + 1e-6; v += sx) {
        const x = Math.round(imgLeft + v * pxScaleX) + 0.5;
        ctx.moveTo(x, ay1);
        ctx.lineTo(x, ay1 - tick);
        ctx.moveTo(x, ay0);
        ctx.lineTo(x, ay0 + tick);
        ctx.fillText(String(Math.round(v)), x, ay1 + 4);
      }
      // Y ticks (image rows)
      const vy0 = (ay0 - imgTop) / pxScaleY;
      const vy1 = (ay1 - imgTop) / pxScaleY;
      const sy = niceStep(vy1 - vy0, (ay1 - ay0) / 60);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let v = Math.ceil(vy0 / sy) * sy; v <= vy1 + 1e-6; v += sy) {
        const y = Math.round(imgTop + v * pxScaleY) + 0.5;
        ctx.moveTo(ax0, y);
        ctx.lineTo(ax0 + tick, y);
        ctx.moveTo(ax1, y);
        ctx.lineTo(ax1 - tick, y);
        ctx.fillText(String(Math.round(v)), ax0 - 4, y);
      }
      ctx.stroke();
    }

    if (!showBoxes || particles.length === 0 || !hasAxes) return;

    ctx.save();
    ctx.beginPath();
    ctx.rect(ax0, ay0, ax1 - ax0, ay1 - ay0);
    ctx.clip();

    const getDisplayBox = (p: ParticleRecord) => {
      if (
        tightContourBoxes &&
        p.measurement_valid &&
        p.contour_left_px != null &&
        p.contour_top_px != null &&
        p.contour_right_px != null &&
        p.contour_bottom_px != null &&
        p.contour_right_px > p.contour_left_px &&
        p.contour_bottom_px > p.contour_top_px
      ) {
        const pad = 1;
        return {
          left: Math.max(0, p.contour_left_px - pad),
          top: Math.max(0, p.contour_top_px - pad),
          right: Math.min(imgSize.w, p.contour_right_px + pad),
          bottom: Math.min(imgSize.h, p.contour_bottom_px + pad),
        };
      }
      return {
        left: p.box_left_px,
        top: p.box_top_px,
        right: p.box_right_px,
        bottom: p.box_bottom_px,
      };
    };

    let selectedLabel: { x: number; y: number; text: string } | null = null;
    for (const p of particles) {
      if (p.confidence < minConfidence) continue;
      const isSootRej = !p.measurement_valid && (p.size_reason || '').startsWith('soot_rejected');
      const isCoplanarDup = p.focus_status === 'suppressed_coplanar_duplicate';
      const isShadowSupp = p.focus_status === 'suppressed_large_particle_shadow';
      const isAlgo007Supp = isCoplanarDup || isShadowSupp;
      if (isSootRej && !showSootRejected) continue;
      if (isAlgo007Supp && !showSuppressedAlgo007) continue;
      if (validOnlyBoxes && !p.measurement_valid && !(isSootRej && showSootRejected) && !(isAlgo007Supp && showSuppressedAlgo007)) continue;
      const isSelected = selectedParticle?.particle_id === p.particle_id && selectedParticle?.frame_index === p.frame_index;
      const zDiff = p.reconstruction_z_mm != null ? Math.abs(p.reconstruction_z_mm - zMm) : 999;
      const nearZ = baseMode === 'zslice' && highlightNearZ && zDiff <= 1.5;

      const db = getDisplayBox(p);
      const x0 = imgLeft + db.left * pxScaleX;
      const y0 = imgTop + db.top * pxScaleY;
      const w = (db.right - db.left) * pxScaleX;
      const h = (db.bottom - db.top) * pxScaleY;

      if (isSelected) {
        ctx.strokeStyle = '#D95319';
        ctx.lineWidth = 2.4;
        ctx.fillStyle = 'rgba(217, 83, 25, 0.12)';
        ctx.fillRect(x0, y0, w, h);
        ctx.strokeRect(x0, y0, w, h);
        selectedLabel = {
          x: x0,
          y: y0,
          text: `#${p.particle_id}  z=${p.reconstruction_z_mm?.toFixed(2) ?? '?'} mm${
            p.apparent_equivalent_diameter_um ? `  D=${p.apparent_equivalent_diameter_um.toFixed(1)} μm` : ''
          }${isSootRej ? '  [烟炱剔除]' : isCoplanarDup ? '  [重复合并]' : isShadowSupp ? '  [阴影剔除]' : ''}`,
        };
      } else if (isCoplanarDup) {
        // Subtle gold '+' marker for suppressed coplanar duplicate
        const mx = x0 + w * 0.5;
        const my = y0 + h * 0.5;
        const arm = 5;
        ctx.strokeStyle = 'rgba(217, 155, 16, 0.90)';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(mx - arm, my);
        ctx.lineTo(mx + arm, my);
        ctx.moveTo(mx, my - arm);
        ctx.lineTo(mx, my + arm);
        ctx.stroke();
      } else if (isShadowSupp) {
        // Subtle magenta 'x' marker for suppressed large-particle defocus shadow
        const mx = x0 + w * 0.5;
        const my = y0 + h * 0.5;
        const arm = 4.5;
        ctx.strokeStyle = 'rgba(219, 39, 119, 0.88)';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(mx - arm, my - arm);
        ctx.lineTo(mx + arm, my + arm);
        ctx.moveTo(mx + arm, my - arm);
        ctx.lineTo(mx - arm, my + arm);
        ctx.stroke();
      } else if (isSootRej) {
        ctx.strokeStyle = 'rgba(192, 38, 211, 0.85)';
        ctx.fillStyle = 'rgba(192, 38, 211, 0.08)';
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.4;
        ctx.fillRect(x0, y0, w, h);
        ctx.strokeRect(x0, y0, w, h);
        ctx.setLineDash([]);
      } else if (p.review_status === 'flagged') {
        ctx.strokeStyle = '#D97706';
        ctx.setLineDash([4, 2]);
        ctx.lineWidth = 1.6;
        ctx.strokeRect(x0, y0, w, h);
        ctx.setLineDash([]);
      } else if (p.candidate_source === 'manual_roi_refined') {
        ctx.strokeStyle = '#0072BD';
        ctx.lineWidth = 1.8;
        ctx.strokeRect(x0, y0, w, h);
      } else if (nearZ) {
        ctx.strokeStyle = p.measurement_valid ? '#2DBE4E' : '#EDB120';
        ctx.lineWidth = 1.9;
        ctx.strokeRect(x0, y0, w, h);
      } else {
        ctx.strokeStyle = p.measurement_valid ? 'rgba(45, 190, 78, 0.55)' : 'rgba(237, 177, 32, 0.42)';
        ctx.lineWidth = 1.0;
        ctx.strokeRect(x0, y0, w, h);
      }
    }

    // Active manual ROI draft rectangle
    if (roiDraft) {
      const rx0 = imgLeft + Math.min(roiDraft.x0, roiDraft.x1) * pxScaleX;
      const ry0 = imgTop + Math.min(roiDraft.y0, roiDraft.y1) * pxScaleY;
      const rw = Math.abs(roiDraft.x1 - roiDraft.x0) * pxScaleX;
      const rh = Math.abs(roiDraft.y1 - roiDraft.y0) * pxScaleY;
      ctx.save();
      ctx.strokeStyle = '#0072BD';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.fillStyle = 'rgba(0, 114, 189, 0.14)';
      ctx.fillRect(rx0, ry0, rw, rh);
      ctx.strokeRect(rx0, ry0, rw, rh);
      ctx.restore();
    }

    // MATLAB data-tip for the selected particle
    if (selectedLabel) {
      ctx.font = '11px Consolas, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      const tw = ctx.measureText(selectedLabel.text).width + 10;
      const th = 18;
      const lx = Math.min(Math.max(ax0 + 2, selectedLabel.x), ax1 - tw - 2);
      const ly = Math.max(ay0 + 2, selectedLabel.y - th - 4);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
      ctx.fillRect(lx, ly, tw, th);
      ctx.strokeStyle = '#7F7F7F';
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(lx) + 0.5, Math.round(ly) + 0.5, Math.round(tw), th);
      ctx.fillStyle = '#212121';
      ctx.fillText(selectedLabel.text, lx + 5, ly + th / 2 + 0.5);
    }
    ctx.restore();
  }, [
    baseMode,
    bias,
    diagColormap,
    diagMode,
    diagOpacity,
    gain,
    getRenderTransform,
    highlightNearZ,
    imgSize.h,
    imgSize.w,
    invert,
    minConfidence,
    pan.x,
    pan.y,
    particles,
    roiDraft,
    selectedParticle,
    showBoxes,
    showSootRejected,
    showSuppressedAlgo007,
    tightContourBoxes,
    validOnlyBoxes,
    zMm,
  ]);

  // Re-render whenever visual parameters or container size change
  const renderFrameRef = useRef(renderFrame);
  useEffect(() => {
    renderFrameRef.current = renderFrame;
    renderFrame();
  }, [renderFrame]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => renderFrameRef.current());
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Fetch & upload Z-slice raw_u8 texture with latest-wins coalescing
  const requestZSlice = useCallback(
    async (targetZ: number) => {
      if (!jobId || frameIndex < 1) return;
      if (inFlightRef.current) {
        pendingZRef.current = targetZ;
        return;
      }
      inFlightRef.current = true;
      try {
        const res = await api.fetchZSliceRaw(jobId, frameIndex, targetZ, { autoContrast });
        const st = glStateRef.current;
        if (st) {
          const { gl } = st;
          gl.bindTexture(gl.TEXTURE_2D, st.baseTex);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, res.width, res.height, 0, gl.RED, gl.UNSIGNED_BYTE, res.bytes);
          st.isRgbBase = false;
          setImgSize((prev) => (prev.w === res.width && prev.h === res.height ? prev : { w: res.width, h: res.height }));
          setReconMs(res.reconMs);
          renderFrame();
        }
      } catch {
        // ignore transient abort/error during fast scrub
      } finally {
        inFlightRef.current = false;
        if (pendingZRef.current !== null) {
          const next = pendingZRef.current;
          pendingZRef.current = null;
          requestZSlice(next);
        }
      }
    },
    [autoContrast, frameIndex, jobId, renderFrame]
  );

  // Load Base Texture when mode / frame / zMm changes (separate zslice vs static image so ALL FOCUS never flickers)
  useEffect(() => {
    if (!jobId || frameIndex < 1 || baseMode !== 'zslice') return;
    requestZSlice(zMm);
  }, [baseMode, frameIndex, jobId, requestZSlice, zMm]);

  useEffect(() => {
    if (!jobId || frameIndex < 1 || baseMode === 'zslice') return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const st = glStateRef.current;
      if (!st) return;
      const { gl } = st;
      gl.bindTexture(gl.TEXTURE_2D, st.baseTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      st.isRgbBase = true;
      setImgSize({ w: img.naturalWidth, h: img.naturalHeight });
      setReconMs(null);
      renderFrameRef.current();
    };
    img.src = api.frameImageUrl(jobId, frameIndex, baseMode === 'all_focus' ? 'all_focus_clean' : 'raw');
    return () => {
      cancelled = true;
    };
  }, [baseMode, frameIndex, jobId]);

  // Load Diagnostic Overlay Texture (Panel 2)
  useEffect(() => {
    const st = glStateRef.current;
    if (!jobId || frameIndex < 1 || diagMode === 'none') {
      if (st) st.hasDiag = false;
      setDiagStats(null);
      renderFrame();
      return;
    }
    const ac = new AbortController();
    api
      .fetchDiagnosticRaw(jobId, frameIndex, diagMode, ac.signal)
      .then((res) => {
        const cur = glStateRef.current;
        if (!cur) return;
        const { gl } = cur;
        gl.bindTexture(gl.TEXTURE_2D, cur.diagTex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, res.width, res.height, 0, gl.RED, gl.UNSIGNED_BYTE, res.bytes);
        cur.hasDiag = true;
        setDiagStats(res);
        renderFrame();
      })
      .catch(() => {
        if (glStateRef.current) glStateRef.current.hasDiag = false;
        setDiagStats(null);
        renderFrame();
      });
    return () => ac.abort();
  }, [diagMode, frameIndex, jobId, renderFrame]);

  // Sequence Autoplay
  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const timer = window.setInterval(() => {
      const curPos = frames.findIndex((f) => f.frame_index === frameIndex);
      const next = frames[(curPos + 1) % frames.length];
      if (next) onFrameIndexChange(next.frame_index);
    }, 650);
    return () => window.clearInterval(timer);
  }, [frameIndex, frames, onFrameIndexChange, playing]);

  // Mouse screen -> image pixel coordinate helper
  const screenToImage = (clientX: number, clientY: number) => {
    const el = containerRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const { scaleX, scaleY, cw, ch } = getRenderTransform();
    const imgLeft = cw * 0.5 + pan.x - cw * 0.5 * scaleX;
    const imgTop = ch * 0.5 + pan.y - ch * 0.5 * scaleY;
    const ix = ((sx - imgLeft) / (cw * scaleX)) * imgSize.w;
    const iy = ((sy - imgTop) / (ch * scaleY)) * imgSize.h;
    return { ix, iy };
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    setZoom((z) => Math.max(0.5, Math.min(24, z * factor)));
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    if (roiDrawMode) {
      const pt = screenToImage(e.clientX, e.clientY);
      if (pt) {
        const cx = Math.max(0, Math.min(imgSize.w - 1, pt.ix));
        const cy = Math.max(0, Math.min(imgSize.h - 1, pt.iy));
        setRoiDraft({ x0: cx, y0: cy, x1: cx, y1: cy });
      }
      return;
    }
    draggingRef.current = { active: true, startX: e.clientX, startY: e.clientY, panX: pan.x, panY: pan.y, moved: false };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const pt = screenToImage(e.clientX, e.clientY);
    if (pt && pt.ix >= 0 && pt.ix < imgSize.w && pt.iy >= 0 && pt.iy < imgSize.h) {
      setCursorPx({ x: Math.round(pt.ix), y: Math.round(pt.iy) });
    } else {
      setCursorPx(null);
    }
    if (roiDrawMode && roiDraft && pt) {
      const cx = Math.max(0, Math.min(imgSize.w - 1, pt.ix));
      const cy = Math.max(0, Math.min(imgSize.h - 1, pt.iy));
      setRoiDraft((prev) => (prev ? { ...prev, x1: cx, y1: cy } : null));
      return;
    }
    if (!draggingRef.current.active) return;
    const dx = e.clientX - draggingRef.current.startX;
    const dy = e.clientY - draggingRef.current.startY;
    if (Math.hypot(dx, dy) > 3) draggingRef.current.moved = true;
    setPan({ x: draggingRef.current.panX + dx, y: draggingRef.current.panY + dy });
  };

  const handleMouseUp = async (e: React.MouseEvent) => {
    if (roiDrawMode && roiDraft) {
      const box = { ...roiDraft };
      setRoiDraft(null);
      const w = Math.abs(box.x1 - box.x0);
      const h = Math.abs(box.y1 - box.y0);
      if (w >= 4 && h >= 4) {
        setRoiComputing(true);
        setRoiNotice(null);
        try {
          const res = await api.recomputeManualRoi(jobId, frameIndex, {
            x0_px: Math.min(box.x0, box.x1),
            y0_px: Math.min(box.y0, box.y1),
            x1_px: Math.max(box.x0, box.x1),
            y1_px: Math.max(box.y0, box.y1),
            z_hint_mm: zMm,
            span_mm: 8.0,
            step_mm: 0.1,
          });
          setRoiNotice(
            `手动 ROI 加密复算完成 (${res.scanned_planes} 层, ${res.compute_ms.toFixed(0)} ms): #${res.particle.particle_id} z=${res.particle.reconstruction_z_mm?.toFixed(2)} mm`
          );
          if (res.particle.reconstruction_z_mm != null) {
            onZMmChange(Number(res.particle.reconstruction_z_mm.toFixed(2)));
          }
          onParticleCreated(res.particle);
        } catch (err: unknown) {
          setRoiNotice(`手动复算失败: ${err instanceof Error ? err.message : String(err)}`);
        } finally {
          setRoiComputing(false);
          setRoiDrawMode(false);
        }
      }
      return;
    }

    const wasMoved = draggingRef.current.moved;
    draggingRef.current.active = false;
    if (wasMoved) return;
    // Pick nearest particle under cursor (using the same tight contour box shown on screen)
    const pt = screenToImage(e.clientX, e.clientY);
    if (!pt || particles.length === 0) return;
    let best: ParticleRecord | null = null;
    let bestScore = Number.POSITIVE_INFINITY;
    for (const p of particles) {
      if (p.confidence < minConfidence) continue;
      const isSootRej = !p.measurement_valid && (p.size_reason || '').startsWith('soot_rejected');
      const isAlgo007Supp =
        p.focus_status === 'suppressed_coplanar_duplicate' || p.focus_status === 'suppressed_large_particle_shadow';
      if (isSootRej && !showSootRejected) continue;
      if (isAlgo007Supp && !showSuppressedAlgo007) continue;
      if (validOnlyBoxes && !p.measurement_valid && !(isSootRej && showSootRejected) && !(isAlgo007Supp && showSuppressedAlgo007)) continue;
      const useContour =
        tightContourBoxes &&
        p.measurement_valid &&
        p.contour_left_px != null &&
        p.contour_top_px != null &&
        p.contour_right_px != null &&
        p.contour_bottom_px != null &&
        p.contour_right_px > p.contour_left_px &&
        p.contour_bottom_px > p.contour_top_px;
      const bl = useContour ? p.contour_left_px! - 1 : p.box_left_px;
      const bt = useContour ? p.contour_top_px! - 1 : p.box_top_px;
      const br = useContour ? p.contour_right_px! + 1 : p.box_right_px;
      const bb = useContour ? p.contour_bottom_px! + 1 : p.box_bottom_px;
      const cx = (bl + br) * 0.5;
      const cy = (bt + bb) * 0.5;
      const inside = pt.ix >= bl - 6 && pt.ix <= br + 6 && pt.iy >= bt - 6 && pt.iy <= bb + 6;
      const d = Math.hypot(pt.ix - cx, pt.iy - cy);
      if (!inside && d >= 28) continue;
      // Prefer tighter boxes when nested inside a large box
      const boxHalfSpan = 0.25 * ((br - bl) + (bb - bt));
      const score = inside ? d + 0.12 * boxHalfSpan : d + 32;
      if (score < bestScore) {
        bestScore = score;
        best = p;
      }
    }
    if (best) {
      onSelectParticle(best);
      if (best.reconstruction_z_mm != null && baseMode === 'zslice') {
        onZMmChange(Number(best.reconstruction_z_mm.toFixed(2)));
      }
    }
  };

  const resetView = () => {
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
  };

  const availableDiags = currentFrame?.available_diagnostics ?? [];

  return (
    <div className="flex flex-col h-full select-none" style={{ background: 'var(--ml-figure)' }}>
      {/* MATLAB Ribbon Toolstrip */}
      <div className="ml-toolstrip">
        {/* Group 1: Base View Mode */}
        <div className="ml-group">
          <div className="ml-group-body">
            {(
              [
                ['zslice', '实时 Z 切片', <Layers key="z" className="w-5 h-5 text-[#0072BD]" />],
                ['all_focus', 'ALL FOCUS', <Aperture key="a" className="w-5 h-5 text-[#2E7D32]" />],
                ['raw', '原始全息图', <ImageIcon key="r" className="w-5 h-5 text-[#505050]" />],
              ] as [BaseViewMode, string, React.ReactNode][]
            ).map(([m, label, icon]) => (
              <button
                key={m}
                onClick={() => setBaseMode(m)}
                className={`ml-tool-lg ${baseMode === m ? 'is-on' : ''}`}
              >
                {icon}
                <span>{label}</span>
              </button>
            ))}
          </div>
          <div className="ml-group-label">底图视图</div>
        </div>

        {/* Group 2: Panel 2 Explainable Diagnostic Heatmap */}
        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1.5">
                <Flame className="w-3.5 h-3.5 text-[#D95319] shrink-0" />
                <select
                  value={diagMode}
                  onChange={(e) => setDiagMode(e.target.value as DiagOverlayMode)}
                  className="ml-select w-[164px] text-[11px]"
                >
                  <option value="none">关闭叠加</option>
                  <option value="alpha_pod" disabled={!availableDiags.includes('alpha_pod')}>
                    α_pod (POD 物理门控)
                  </option>
                  <option value="alpha_static" disabled={!availableDiags.includes('alpha_static')}>
                    α_static (静态背景门控)
                  </option>
                  <option value="focus_attn" disabled={!availableDiags.includes('focus_attn')}>
                    focus_attn (聚焦注意力)
                  </option>
                  <option value="k_eff" disabled={!availableDiags.includes('k_eff')}>
                    K_eff (Plan B 自适应有效秩 0–6)
                  </option>
                  <option value="w_pod" disabled={!availableDiags.includes('w_pod')}>
                    w_pod (Simplex Clean-POD4 权重)
                  </option>
                  <option value="w_static" disabled={!availableDiags.includes('w_static')}>
                    w_static (Simplex 静态均值权重)
                  </option>
                  <option value="w_raw" disabled={!availableDiags.includes('w_raw')}>
                    w_raw (Simplex 原始帧锚点权重)
                  </option>
                  <option value="sheath_l2" disabled={!availableDiags.includes('sheath_l2')}>
                    sheath_l2 (纹影焰鞘 · Layer 2 并集)
                  </option>
                  <option value="sheath_mov" disabled={!availableDiags.includes('sheath_mov')}>
                    sheath_mov (纹影焰鞘 · Layer 1 运动态)
                  </option>
                </select>
              </div>
              <div className="flex items-center gap-1.5">
                <select
                  value={diagColormap}
                  onChange={(e) => setDiagColormap(Number(e.target.value) as 0 | 1 | 2)}
                  disabled={diagMode === 'none'}
                  className="ml-select w-[78px] text-[11px] disabled:opacity-45"
                >
                  <option value={0}>Inferno</option>
                  <option value={1}>Viridis</option>
                  <option value={2}>Turbo</option>
                </select>
                <span className="text-[11px] text-[#505050]">透明度</span>
                <input
                  type="range"
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  value={diagOpacity}
                  disabled={diagMode === 'none'}
                  onChange={(e) => setDiagOpacity(Number(e.target.value))}
                  className="sci-slider w-16"
                  title={`叠层透明度 ${Math.round(diagOpacity * 100)}%`}
                />
              </div>
            </div>
          </div>
          <div className="ml-group-label">可解释诊断热图</div>
        </div>

        {/* Group 3: Particle Overlay, Confidence Filter & Contrast */}
        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-2">
                <button onClick={() => setShowBoxes((v) => !v)} className={`ml-tool-sm ${showBoxes ? 'is-on' : ''}`}>
                  <Eye className="w-3.5 h-3.5 text-[#2E7D32]" />
                  <span>
                    粒子框 (
                    {
                      particles.filter(
                        (p) =>
                          p.confidence >= minConfidence &&
                          p.focus_status !== 'suppressed_coplanar_duplicate' &&
                          p.focus_status !== 'suppressed_large_particle_shadow' &&
                          (!validOnlyBoxes || p.measurement_valid)
                      ).length
                    }
                    /{particles.length})
                  </span>
                </button>
                <label className="ml-check text-[11px]">
                  <input type="checkbox" checked={validOnlyBoxes} onChange={(e) => setValidOnlyBoxes(e.target.checked)} />
                  仅定径
                </label>
                <label
                  className="ml-check text-[11px] text-[#005A9E]"
                  title="开启时已定径颗粒紧贴 ALGO-005 实测轮廓绘制（自动消除模型先验框过宽/不贴合）；取消勾选可切回原始先验框对照"
                >
                  <input
                    type="checkbox"
                    checked={tightContourBoxes}
                    onChange={(e) => setTightContourBoxes(e.target.checked)}
                  />
                  紧贴轮廓
                </label>
                {particles.some((p) => !p.measurement_valid && (p.size_reason || '').startsWith('soot_rejected')) && (
                  <label className="ml-check text-[11px] text-[#A21CAF]" title="叠加显示被 LP-SRV v2 复查剔除的烟炱大框（洋红虚线）">
                    <input
                      type="checkbox"
                      checked={showSootRejected}
                      onChange={(e) => setShowSootRejected(e.target.checked)}
                    />
                    烟炱剔除 ({particles.filter((p) => !p.measurement_valid && (p.size_reason || '').startsWith('soot_rejected')).length})
                  </label>
                )}
                {particles.some(
                  (p) =>
                    p.focus_status === 'suppressed_coplanar_duplicate' ||
                    p.focus_status === 'suppressed_large_particle_shadow'
                ) && (
                  <label
                    className="ml-check text-[11px] text-[#B45309]"
                    title="叠加显示 ALGO-007 自动去重/剔除标记：金色 + 为同平面重复轮廓合并，洋红 × 为大颗粒离焦阴影剔除"
                  >
                    <input
                      type="checkbox"
                      checked={showSuppressedAlgo007}
                      onChange={(e) => setShowSuppressedAlgo007(e.target.checked)}
                    />
                    去重/阴影 (
                    {
                      particles.filter(
                        (p) =>
                          p.focus_status === 'suppressed_coplanar_duplicate' ||
                          p.focus_status === 'suppressed_large_particle_shadow'
                      ).length
                    }
                    )
                  </label>
                )}
              </div>
              <div className="flex items-center gap-1.5 px-1">
                <span className="text-[11px] font-semibold text-[#7E2F8E]">置信度 ≥</span>
                <input
                  type="range"
                  min={0}
                  max={0.95}
                  step={0.02}
                  value={minConfidence}
                  onChange={(e) => onMinConfidenceChange(Number(e.target.value))}
                  className="sci-slider w-16"
                />
                <NumericInput
                  min={0}
                  max={1}
                  step={0.02}
                  decimals={2}
                  value={minConfidence}
                  onChange={onMinConfidenceChange}
                  className="ml-input w-[64px] !h-5 font-mono-num text-right text-[11px]"
                  title="输入 0.00–1.00（支持直接输入小数，回车确认）"
                />
                <SlidersHorizontal className="w-3 h-3 text-[#505050] ml-1" />
                <input
                  type="range"
                  min={0.5}
                  max={2.6}
                  step={0.05}
                  value={gain}
                  onChange={(e) => setGain(Number(e.target.value))}
                  className="sci-slider w-14"
                  title={`对比度增益 ${gain.toFixed(2)}×`}
                />
              </div>
            </div>
          </div>
          <div className="ml-group-label">置信度筛选与叠加</div>
        </div>

        {/* Group 4: Manual ROI Recompute & View Navigation */}
        <div className="ml-group">
          <div className="ml-group-body">
            <button
              onClick={() => {
                setRoiDrawMode((v) => !v);
                setRoiDraft(null);
              }}
              disabled={roiComputing}
              title="开启后在画布拖选任意 ROI 区域，围绕当前 Z 执行 0.1 mm GPU 加密复算定径"
              className={`ml-tool-lg ${roiDrawMode ? 'is-on' : ''}`}
            >
              {roiComputing ? (
                <Loader2 className="w-5 h-5 text-[#0072BD] animate-spin" />
              ) : (
                <SquareDashedMousePointer className="w-5 h-5 text-[#D95319]" />
              )}
              <span>{roiDrawMode ? '拖框复算中' : '框选复算'}</span>
            </button>
            <button onClick={resetView} title="重置缩放与位置 (双击画布亦可)" className="ml-tool-lg">
              <Maximize2 className="w-5 h-5 text-[#0072BD]" />
              <span>复位视图</span>
            </button>
          </div>
          <div className="ml-group-label">ROI 加密与视图</div>
        </div>
      </div>

      {particles.length > 0 &&
        showBoxes &&
        particles.every((p) => p.confidence < minConfidence) && (
          <div
            className="px-3 py-1 border-b text-[11px] flex items-center justify-between gap-2 shrink-0"
            style={{ background: '#FFF6DC', borderColor: '#E3C36A', color: '#8A5A00' }}
          >
            <span>
              当前置信度阈值 <strong>≥ {minConfidence.toFixed(2)}</strong> 已过滤掉本帧全部 {particles.length} 个粒子，因此画面无框且无法点选。
            </span>
            <button
              type="button"
              onClick={() => onMinConfidenceChange(0)}
              className="ml-btn ml-btn-sm shrink-0"
              style={{ borderColor: '#D9822B', background: '#FFFFFF', color: '#8A5A00' }}
            >
              重置置信度为 0.00
            </button>
          </div>
        )}

      {(roiDrawMode || roiNotice) && (
        <div
          className="px-3 py-1 border-b text-[11px] flex items-center justify-between gap-2 shrink-0"
          style={
            roiDrawMode
              ? { background: '#FFF6DC', borderColor: '#E3C36A', color: '#8A5A00' }
              : { background: '#E1EEF9', borderColor: '#8DB6DC', color: '#00457C' }
          }
        >
          <span>
            {roiDrawMode
              ? `手动 ROI 加密复算模式：按住左键在画布拖选目标区域，将围绕 z = ${zMm.toFixed(2)} ± 8 mm 以 0.1 mm 步长加密重算（再次点击按钮取消）`
              : roiNotice}
          </span>
          {!roiDrawMode && (
            <button type="button" onClick={() => setRoiNotice(null)} className="px-1 cursor-pointer">
              ×
            </button>
          )}
        </div>
      )}

      {/* Figure Title Strip (MATLAB Figure bar) */}
      <div className="ml-panel-header">
        <div className="flex items-center gap-2 min-w-0 font-mono-num text-[11px]">
          <span className="font-sans font-semibold text-[#212121]">
            {currentFrame ? `F${currentFrame.frame_index} · ${currentFrame.frame_name}` : '未选择帧'}
          </span>
          {baseMode === 'zslice' && (
            <span className="px-1.5 py-0 border text-[#005A9E]" style={{ background: 'var(--ml-select-soft)', borderColor: '#8DB6DC' }}>
              z = {zMm.toFixed(2)} mm{reconMs != null ? ` · GPU ${reconMs.toFixed(1)} ms` : ''}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3 font-mono-num text-[11px] text-[#505050] shrink-0">
          <span>缩放 {zoom.toFixed(2)}×</span>
          <span>{cursorPx ? `像素 (${cursorPx.x}, ${cursorPx.y})` : '像素 (—, —)'}</span>
        </div>
      </div>

      {/* Main WebGL2 + MATLAB Axes Viewport */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onDoubleClick={resetView}
        className="flex-1 relative overflow-hidden cursor-crosshair"
        style={{ background: 'var(--ml-figure)' }}
      >
        <canvas ref={glCanvasRef} className="absolute inset-0 w-full h-full" />
        <canvas ref={overlayCanvasRef} className="absolute inset-0 w-full h-full pointer-events-none" />

        {/* Diagnostic Heatmap Stats Data-Tip */}
        {diagMode !== 'none' && diagStats && (
          <div className="absolute bottom-8 left-12 ml-datatip font-mono-num pointer-events-none flex items-center gap-2.5">
            <span className="font-semibold text-[#D95319]">{diagMode}</span>
            <span>均值 {diagStats.mean.toFixed(3)}</span>
            <span>P90 {diagStats.p90.toFixed(3)}</span>
            <span>高激活 {(diagStats.activeFrac * 100).toFixed(1)}%</span>
          </div>
        )}

        {/* Quick Hint */}
        <div className="absolute bottom-1 right-2 text-[10px] text-[#666666] pointer-events-none">
          滚轮缩放 · 拖拽平移 · 点击颗粒诊断聚焦曲线 · 双击复位
        </div>
      </div>

      {/* Bottom Interactive Z-Slider + Frame Scrubber */}
      <div className="px-3 py-2 border-t space-y-1.5 shrink-0" style={{ background: 'var(--ml-toolstrip)', borderColor: 'var(--ml-line-strong)' }}>
        {/* Z-Axis Realtime Slider */}
        <div className="flex items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[#005A9E] whitespace-nowrap shrink-0">
            <Crosshair className="w-3.5 h-3.5 shrink-0" />
            <span>轴向深度 Z</span>
          </div>
          <input
            type="range"
            min={0}
            max={80}
            step={0.1}
            value={zMm}
            onChange={(e) => {
              if (baseMode !== 'zslice') setBaseMode('zslice');
              onZMmChange(Number(e.target.value));
            }}
            className="sci-slider flex-1"
          />
          <div className="flex items-center gap-1 shrink-0">
            <NumericInput
              min={0}
              max={120}
              step={0.1}
              decimals={2}
              value={zMm}
              onChange={(v) => {
                if (baseMode !== 'zslice') setBaseMode('zslice');
                onZMmChange(v);
              }}
              className="ml-input w-[74px] font-mono-num text-right !h-5"
            />
            <span className="text-[11px] text-[#505050] font-mono-num">mm</span>
          </div>
          <label className="hidden sm:inline-flex ml-check text-[11px] shrink-0">
            <input type="checkbox" checked={highlightNearZ} onChange={(e) => setHighlightNearZ(e.target.checked)} />
            邻域高亮
          </label>
          <label className="hidden md:inline-flex ml-check text-[11px] shrink-0">
            <input type="checkbox" checked={autoContrast} onChange={(e) => setAutoContrast(e.target.checked)} />
            自动色阶
          </label>
          <label className="hidden lg:inline-flex ml-check text-[11px] shrink-0">
            <input type="checkbox" checked={invert} onChange={(e) => setInvert(e.target.checked)} />
            反色
          </label>
        </div>

        {/* Frame Playback Bar */}
        <div className="flex items-center gap-1.5 text-[12px]">
          <button onClick={() => setPlaying((v) => !v)} disabled={frames.length <= 1} className="ml-btn ml-btn-sm">
            {playing ? <Pause className="w-3 h-3 text-[#B07800]" /> : <Play className="w-3 h-3 text-[#2E7D32]" />}
            {playing ? '暂停' : '轮播'}
          </button>
          <button
            onClick={() => {
              const i = frames.findIndex((f) => f.frame_index === frameIndex);
              if (i > 0) onFrameIndexChange(frames[i - 1].frame_index);
            }}
            disabled={frames.findIndex((f) => f.frame_index === frameIndex) <= 0}
            className="ml-btn ml-btn-sm ml-btn-icon !w-6"
            title="上一帧"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
          <input
            type="range"
            min={1}
            max={Math.max(1, frames.length)}
            step={1}
            value={Math.max(1, frames.findIndex((f) => f.frame_index === frameIndex) + 1)}
            onChange={(e) => {
              const target = frames[Number(e.target.value) - 1];
              if (target) onFrameIndexChange(target.frame_index);
            }}
            className="sci-slider flex-1"
          />
          <button
            onClick={() => {
              const i = frames.findIndex((f) => f.frame_index === frameIndex);
              if (i >= 0 && i < frames.length - 1) onFrameIndexChange(frames[i + 1].frame_index);
            }}
            disabled={frames.findIndex((f) => f.frame_index === frameIndex) >= frames.length - 1}
            className="ml-btn ml-btn-sm ml-btn-icon !w-6"
            title="下一帧"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
          <span className="text-[11px] font-mono-num text-[#333333] w-24 text-right shrink-0">
            帧 {frameIndex} / {frames.length || 0}
          </span>
        </div>
      </div>
    </div>
  );
};
