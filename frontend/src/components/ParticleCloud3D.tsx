import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import * as echarts from 'echarts';
import {
  Download,
  GitBranch,
  Loader2,
  Moon,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import { api } from '../api/client';
import type { PointCloudResponse, TrackSummaryItem } from '../api/types';
import { NumericInput } from './NumericInput';

type ColorBy = 'diameter' | 'confidence' | 'frame' | 'track' | 'speed';
type BgTheme = 'light' | 'dark';

interface ParticleCloud3DProps {
  jobId: string | null;
  totalFrames: number;
  minConfidence: number;
  onMinConfidenceChange: (v: number) => void;
  refreshTick: number;
}

function turboColor(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.min(1, Math.max(0, 0.1357 + x * (4.6154 + x * (-42.6603 + x * (132.1311 + x * (-152.9424 + x * 59.2864))))));
  const g = Math.min(1, Math.max(0, 0.0914 + x * (2.1942 + x * (4.8430 + x * (-14.1850 + x * (4.2773 + x * 2.8296))))));
  const b = Math.min(1, Math.max(0, 0.1067 + x * (12.6419 + x * (-60.5820 + x * (110.3628 + x * (-89.9031 + x * 27.3482))))));
  return [r, g, b];
}

const TRACK_COLORS = [
  0x0072bd, 0xd95319, 0x2e7d32, 0x7e2f8e, 0xedb120, 0x00a2c7, 0xa2142f, 0x4f46e5, 0x059669, 0xe11d48,
];

function makeTextSprite(text: string, color: string, scaleFactor = 1.0): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = '600 26px Consolas, Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = color;
  ctx.fillText(text, 128, 34);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(6.4 * scaleFactor, 1.6 * scaleFactor, 1);
  return sprite;
}

function disposeGroup(group: THREE.Group) {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    if (child instanceof THREE.Group) {
      disposeGroup(child);
    } else if (child instanceof THREE.Mesh || child instanceof THREE.Line || child instanceof THREE.LineSegments) {
      child.geometry.dispose();
      const mat = child.material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat.dispose();
    } else if (child instanceof THREE.Sprite) {
      child.material.map?.dispose();
      child.material.dispose();
    }
  }
}

export const ParticleCloud3D: React.FC<ParticleCloud3DProps> = ({
  jobId,
  totalFrames,
  minConfidence,
  onMinConfidenceChange,
  refreshTick,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const trackChartRef = useRef<HTMLDivElement>(null);
  const trackChartInstRef = useRef<echarts.ECharts | null>(null);

  const [cloud, setCloud] = useState<PointCloudResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [validOnly, setValidOnly] = useState(true);
  const [colorBy, setColorBy] = useState<ColorBy>('diameter');
  const [sphereScale, setSphereScale] = useState(1.2);
  const [playbackMode, setPlaybackMode] = useState<'all' | 'single' | 'cumulative'>('all');
  const [curFrame, setCurFrame] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [bgTheme, setBgTheme] = useState<BgTheme>('light');
  const [filterBarOpen, setFilterBarOpen] = useState(true);

  // Spatial + Diameter interactive range filters (Confidence is shared globally across 2D/3D/Analytics)
  const [xRange, setXRange] = useState<[number, number]>([0, 10]);
  const [yRange, setYRange] = useState<[number, number]>([0, 10]);
  const [zRange, setZRange] = useState<[number, number]>([0, 100]);
  const [dRange, setDRange] = useState<[number, number]>([0, 500]);
  const minConf = minConfidence;
  const setMinConf = onMinConfidenceChange;

  // Temporal 3D Tracking state (supports high-speed cameras up to 1,000,000 Hz)
  const [fpsHz, setFpsHz] = useState<number>(10000);
  const [fpsInput, setFpsInput] = useState<string>('10000');
  const [tracks, setTracks] = useState<TrackSummaryItem[]>([]);
  const [trackingBusy, setTrackingBusy] = useState(false);
  const [showTracks, setShowTracks] = useState(true);
  const [tracksPanelOpen, setTracksPanelOpen] = useState(true);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const cloudRequest = useRef(0);

  const sceneRefs = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    controls: OrbitControls;
    grid: THREE.GridHelper | null;
    contentGroup: THREE.Group;
  } | null>(null);

  const loadCloudAndTracks = (targetJobId: string, vOnly: boolean) => {
    const request = ++cloudRequest.current;
    setLoadError(null);
    setLoading(true);
    Promise.all([
      api.pointCloud(targetJobId, { valid_only: vOnly, max_points: 120000 }),
      api.listTracks(targetJobId),
    ])
      .then(([pc, tr]) => {
        if (cloudRequest.current !== request) return;
        setCloud(pc);
        setTracks(tr.tracks || []);
        if (tr.fps_hz) {
          setFpsHz(tr.fps_hz);
          setFpsInput(String(Math.round(tr.fps_hz)));
        }
      })
      .catch((err) => {
        if (cloudRequest.current !== request) return;
        setCloud(null);
        setTracks([]);
        setLoadError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => { if (cloudRequest.current === request) setLoading(false); });
  };

  // Load 3D point cloud & existing tracks (auto-refreshes when particles are deleted/added/refined/undone)
  useEffect(() => {
    setTrackingBusy(false);
    setLoadError(null);
    if (!jobId) {
      setLoading(false);
      setCloud(null);
      setTracks([]);
      setSelectedTrackId(null);
      return;
    }
    loadCloudAndTracks(jobId, validOnly);
    return () => { cloudRequest.current += 1; };
  }, [jobId, validOnly, refreshTick]);

  // Compute natural data bounds
  const dataBounds = useMemo(() => {
    if (!cloud || cloud.returned === 0) return null;
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;
    let minD = Infinity, maxD = -Infinity;
    for (let i = 0; i < cloud.returned; i++) {
      const x = cloud.x_um[i] / 1000.0;
      const y = cloud.y_um[i] / 1000.0;
      const z = cloud.z_mm[i];
      const d = cloud.diameter_um[i];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      if (d != null && d > 0) {
        if (d < minD) minD = d;
        if (d > maxD) maxD = d;
      }
    }
    return {
      minX: Math.floor(minX * 10) / 10,
      maxX: Math.ceil(maxX * 10) / 10,
      minY: Math.floor(minY * 10) / 10,
      maxY: Math.ceil(maxY * 10) / 10,
      minZ: Math.floor(minZ),
      maxZ: Math.ceil(maxZ),
      minD: Number.isFinite(minD) ? Math.floor(minD) : 0,
      maxD: Number.isFinite(maxD) ? Math.ceil(maxD) : 300,
    };
  }, [cloud]);

  // Reset interactive filter ranges whenever a new job loads
  useEffect(() => {
    if (!dataBounds) return;
    setXRange([dataBounds.minX, dataBounds.maxX]);
    setYRange([dataBounds.minY, dataBounds.maxY]);
    setZRange([dataBounds.minZ, dataBounds.maxZ]);
    setDRange([dataBounds.minD, dataBounds.maxD]);
  }, [jobId, dataBounds?.minZ, dataBounds?.maxZ, dataBounds?.maxD]);

  // Speed lookup map `(frame_index-particle_id) -> speed_mm_s`
  const speedLookup = useMemo(() => {
    const map = new Map<string, number>();
    let maxSpd = 1.0;
    for (const tr of tracks) {
      for (const pt of tr.points) {
        const s = pt.speed_mm_s ?? tr.mean_speed_mm_s;
        if (s != null) {
          map.set(`${pt.frame_index}-${pt.particle_id}`, s);
          if (s > maxSpd) maxSpd = s;
        }
      }
    }
    return { map, maxSpd };
  }, [tracks]);

  // Playback timer
  useEffect(() => {
    if (!playing || totalFrames <= 1) return;
    const t = window.setInterval(() => {
      setCurFrame((f) => (f >= totalFrames ? 1 : f + 1));
    }, 350);
    return () => window.clearInterval(t);
  }, [playing, totalFrames]);

  // Init Three.js Scene with lighting for 3D spheres
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#FFFFFF');

    const camera = new THREE.PerspectiveCamera(44, Math.max(1, el.clientWidth) / Math.max(1, el.clientHeight), 0.1, 2000);
    camera.position.set(28, 18, 92);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    el.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, 0);

    // Three-point scientific studio lighting so spheres look crisp and dimensional
    const amb = new THREE.AmbientLight(0xffffff, 0.72);
    scene.add(amb);
    const dir1 = new THREE.DirectionalLight(0xffffff, 0.75);
    dir1.position.set(40, 60, 50);
    scene.add(dir1);
    const dir2 = new THREE.DirectionalLight(0xcfe8ff, 0.35);
    dir2.position.set(-40, -25, -45);
    scene.add(dir2);

    const grid = new THREE.GridHelper(110, 22, 0xc0c0c0, 0xe8e8e8);
    grid.position.y = -11;
    scene.add(grid);

    const contentGroup = new THREE.Group();
    scene.add(contentGroup);

    sceneRefs.current = { scene, camera, renderer, controls, grid, contentGroup };

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      const w = Math.max(1, el.clientWidth);
      const h = Math.max(1, el.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(el);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      disposeGroup(contentGroup);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
      sceneRefs.current = null;
    };
  }, []);

  // Update background & floor grid theme
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    refs.scene.background = new THREE.Color(bgTheme === 'light' ? '#FFFFFF' : '#111A26');
    if (refs.grid) {
      refs.scene.remove(refs.grid);
      refs.grid.geometry.dispose();
      if (Array.isArray(refs.grid.material)) refs.grid.material.forEach((m) => m.dispose());
      else refs.grid.material.dispose();
    }
    const grid = new THREE.GridHelper(
      110,
      22,
      bgTheme === 'light' ? 0xb8b8b8 : 0x2b4b73,
      bgTheme === 'light' ? 0xe8e8e8 : 0x1b293d
    );
    grid.position.y = -11;
    refs.scene.add(grid);
    refs.grid = grid;
  }, [bgTheme]);

  // Count visible filtered spheres
  const [visibleCount, setVisibleCount] = useState(0);

  // Render Proportional 3D Spheres + 3D Physical Rulers + Trajectory Lines
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    disposeGroup(refs.contentGroup);

    if (!cloud || !dataBounds || cloud.returned === 0) {
      setVisibleCount(0);
      return;
    }

    const xyScale = 2.6; // Amplifies X/Y mm relative to 100mm Z depth for ergonomic viewing
    const cx = 0.5 * (xRange[0] + xRange[1]);
    const cy = 0.5 * (yRange[0] + yRange[1]);
    const cz = 0.5 * (zRange[0] + zRange[1]);

    const toScene = (xMm: number, yMm: number, zMm: number): [number, number, number] => [
      (xMm - cx) * xyScale,
      (yMm - cy) * xyScale,
      zMm - cz,
    ];

    // 1. Filter particles by spatial ROI, diameter range, confidence threshold, and frame playback
    const keptIndices: number[] = [];
    for (let i = 0; i < cloud.returned; i++) {
      const f = cloud.frame_index[i];
      if (playbackMode === 'single' && f !== curFrame) continue;
      if (playbackMode === 'cumulative' && f > curFrame) continue;
      const conf = cloud.confidence[i];
      if (conf < minConf) continue;
      const xMm = cloud.x_um[i] / 1000.0;
      const yMm = cloud.y_um[i] / 1000.0;
      const zMm = cloud.z_mm[i];
      if (xMm < xRange[0] || xMm > xRange[1] || yMm < yRange[0] || yMm > yRange[1] || zMm < zRange[0] || zMm > zRange[1]) {
        continue;
      }
      const d = cloud.diameter_um[i];
      if (d != null && (d < dRange[0] || d > dRange[1])) continue;
      if (d == null && validOnly) continue;
      keptIndices.push(i);
    }
    setVisibleCount(keptIndices.length);

    // 2. Build Proportional 3D Spheres via InstancedMesh
    if (keptIndices.length > 0) {
      const sphGeom = new THREE.SphereGeometry(1, 14, 10);
      const sphMat = new THREE.MeshStandardMaterial({
        roughness: 0.36,
        metalness: 0.08,
      });
      const mesh = new THREE.InstancedMesh(sphGeom, sphMat, keptIndices.length);
      const dummy = new THREE.Object3D();
      const col = new THREE.Color();
      const maxF = Math.max(1, totalFrames);
      const dSpan = Math.max(1e-3, dRange[1] - dRange[0]);

      for (let idx = 0; idx < keptIndices.length; idx++) {
        const i = keptIndices[idx];
        const xMm = cloud.x_um[i] / 1000.0;
        const yMm = cloud.y_um[i] / 1000.0;
        const zMm = cloud.z_mm[i];
        const [sx, sy, sz] = toScene(xMm, yMm, zMm);
        const dUm = cloud.diameter_um[i] ?? 20.0;
        const tid = cloud.track_id?.[i] ?? null;

        // Radius proportional to physical diameter (scaled visibly so 10um..300um span crisp radii)
        // Base physical radius = dUm / 2000 mm; visual exaggeration keeps exact relative proportions
        const baseR = Math.max(0.14, Math.min(2.6, (dUm / 1000.0) * 5.2 * sphereScale));
        const isHighlightedTrack = selectedTrackId !== null && tid === selectedTrackId;
        const rFinal = isHighlightedTrack ? baseR * 1.45 : baseR;

        dummy.position.set(sx, sy, sz);
        dummy.scale.set(rFinal, rFinal, rFinal);
        dummy.updateMatrix();
        mesh.setMatrixAt(idx, dummy.matrix);

        if (selectedTrackId !== null && !isHighlightedTrack) {
          col.set(bgTheme === 'light' ? 0xcbd5e1 : 0x334155);
        } else if (colorBy === 'track') {
          if (tid != null) {
            col.setHex(TRACK_COLORS[(tid - 1) % TRACK_COLORS.length]);
          } else {
            col.set(bgTheme === 'light' ? 0xb8c0cc : 0x475569);
          }
        } else if (colorBy === 'speed') {
          const spd = speedLookup.map.get(`${cloud.frame_index[i]}-${cloud.particle_id[i]}`) ?? 0;
          const [r, g, b] = turboColor(spd / Math.max(1e-3, speedLookup.maxSpd));
          col.setRGB(r, g, b);
        } else {
          let t = 0.5;
          if (colorBy === 'diameter') {
            t = (dUm - dRange[0]) / dSpan;
          } else if (colorBy === 'confidence') {
            t = (cloud.confidence[i] - minConf) / Math.max(1e-3, 1.0 - minConf);
          } else {
            t = (cloud.frame_index[i] - 1) / Math.max(1, maxF - 1);
          }
          const [r, g, b] = turboColor(t);
          col.setRGB(r, g, b);
        }
        mesh.setColorAt(idx, col);
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      refs.contentGroup.add(mesh);
    }

    // 3. Bounding Box Wireframe + 3D Physical Axis Rulers & Tick Labels
    const bw = Math.max(1.5, (xRange[1] - xRange[0]) * xyScale);
    const bh = Math.max(1.5, (yRange[1] - yRange[0]) * xyScale);
    const bd = Math.max(2.0, zRange[1] - zRange[0]);
    const boxGeom = new THREE.EdgesGeometry(new THREE.BoxGeometry(bw, bh, bd));
    const boxMat = new THREE.LineBasicMaterial({
      color: bgTheme === 'light' ? 0x0072bd : 0x4dbeee,
      transparent: true,
      opacity: bgTheme === 'light' ? 0.55 : 0.4,
    });
    refs.contentGroup.add(new THREE.LineSegments(boxGeom, boxMat));

    const labelCol = bgTheme === 'light' ? '#262626' : '#CBD5E1';
    const tickCol = bgTheme === 'light' ? 0x262626 : 0x94a3b8;
    const x0s = -bw * 0.5, x1s = bw * 0.5;
    const y0s = -bh * 0.5, y1s = bh * 0.5;
    const z0s = -bd * 0.5, z1s = bd * 0.5;

    const tickPositions: number[] = [];
    const tickLen = 0.9;

    // X ruler along bottom-front edge (y0s, z1s)
    const nX = 4;
    for (let k = 0; k <= nX; k++) {
      const f = k / nX;
      const sx = x0s + f * bw;
      const val = xRange[0] + f * (xRange[1] - xRange[0]);
      tickPositions.push(sx, y0s, z1s, sx, y0s, z1s + tickLen);
      const sp = makeTextSprite(`${val.toFixed(1)}`, labelCol, 0.72);
      sp.position.set(sx, y0s - 0.8, z1s + 2.2);
      refs.contentGroup.add(sp);
    }
    const xTitle = makeTextSprite('X (mm)', '#0072BD', 0.9);
    xTitle.position.set(0, y0s - 1.9, z1s + 3.8);
    refs.contentGroup.add(xTitle);

    // Y ruler along left-front edge (x0s, z1s)
    const nY = 4;
    for (let k = 0; k <= nY; k++) {
      const f = k / nY;
      const sy = y0s + f * bh;
      const val = yRange[0] + f * (yRange[1] - yRange[0]);
      tickPositions.push(x0s, sy, z1s, x0s - tickLen, sy, z1s);
      const sp = makeTextSprite(`${val.toFixed(1)}`, labelCol, 0.72);
      sp.position.set(x0s - 2.6, sy, z1s);
      refs.contentGroup.add(sp);
    }
    const yTitle = makeTextSprite('Y (mm)', '#2E7D32', 0.9);
    yTitle.position.set(x0s - 4.8, 0, z1s);
    refs.contentGroup.add(yTitle);

    // Z ruler along bottom-right edge (x1s, y0s)
    const nZ = 6;
    for (let k = 0; k <= nZ; k++) {
      const f = k / nZ;
      const sz = z0s + f * bd;
      const val = zRange[0] + f * (zRange[1] - zRange[0]);
      tickPositions.push(x1s, y0s, sz, x1s + tickLen, y0s, sz);
      const sp = makeTextSprite(`${val.toFixed(0)}`, labelCol, 0.72);
      sp.position.set(x1s + 2.6, y0s - 0.5, sz);
      refs.contentGroup.add(sp);
    }
    const zTitle = makeTextSprite('Z (mm)', '#D95319', 0.95);
    zTitle.position.set(x1s + 5.2, y0s - 1.0, 0);
    refs.contentGroup.add(zTitle);

    const ticksGeom = new THREE.BufferGeometry();
    ticksGeom.setAttribute('position', new THREE.Float32BufferAttribute(tickPositions, 3));
    refs.contentGroup.add(new THREE.LineSegments(ticksGeom, new THREE.LineBasicMaterial({ color: tickCol })));

    // 4. 3D Trajectory Polylines
    if (showTracks && tracks.length > 0) {
      for (const tr of tracks) {
        const isSel = selectedTrackId === tr.track_id;
        if (selectedTrackId !== null && !isSel) continue;
        const pts3: THREE.Vector3[] = [];
        for (const pt of tr.points) {
          if (playbackMode === 'cumulative' && pt.frame_index > curFrame) continue;
          const xMm = pt.x_um / 1000.0;
          const yMm = pt.y_um / 1000.0;
          if (
            xMm < xRange[0] || xMm > xRange[1] ||
            yMm < yRange[0] || yMm > yRange[1] ||
            pt.z_mm < zRange[0] || pt.z_mm > zRange[1]
          ) {
            continue;
          }
          const [sx, sy, sz] = toScene(xMm, yMm, pt.z_mm);
          pts3.push(new THREE.Vector3(sx, sy, sz));
        }
        if (pts3.length < 2) continue;
        const lineGeom = new THREE.BufferGeometry().setFromPoints(pts3);
        const lineMat = new THREE.LineBasicMaterial({
          color: isSel ? 0xd95319 : TRACK_COLORS[(tr.track_id - 1) % TRACK_COLORS.length],
          transparent: true,
          opacity: isSel ? 1.0 : 0.78,
        });
        refs.contentGroup.add(new THREE.Line(lineGeom, lineMat));
      }
    }
  }, [
    bgTheme,
    cloud,
    colorBy,
    curFrame,
    dRange,
    dataBounds,
    minConf,
    playbackMode,
    selectedTrackId,
    showTracks,
    speedLookup,
    sphereScale,
    totalFrames,
    tracks,
    validOnly,
    xRange,
    yRange,
    zRange,
  ]);

  // Selected track kinematics ECharts (Velocity & Diameter vs Time)
  const selectedTrack = useMemo(
    () => tracks.find((t) => t.track_id === selectedTrackId) ?? null,
    [tracks, selectedTrackId]
  );

  useEffect(() => {
    const el = trackChartRef.current;
    if (!el || !tracksPanelOpen || !selectedTrack) {
      if (trackChartInstRef.current) {
        trackChartInstRef.current.dispose();
        trackChartInstRef.current = null;
      }
      return;
    }
    if (trackChartInstRef.current && trackChartInstRef.current.getDom() !== el) {
      trackChartInstRef.current.dispose();
      trackChartInstRef.current = null;
    }
    if (!trackChartInstRef.current) {
      trackChartInstRef.current = echarts.init(el, undefined, { renderer: 'canvas' });
    }
    const chart = trackChartInstRef.current;
    chart.setOption(
      {
        backgroundColor: '#FFFFFF',
        animation: false,
        tooltip: { trigger: 'axis', textStyle: { fontSize: 10, fontFamily: 'Consolas, monospace' } },
        legend: { top: 2, textStyle: { fontSize: 10, color: '#262626' }, itemWidth: 12, itemHeight: 7 },
        grid: { left: 42, right: 42, top: 28, bottom: 24, show: true, borderColor: '#262626', borderWidth: 1 },
        xAxis: {
          type: 'category',
          data: selectedTrack.points.map((p) => `F${p.frame_index}`),
          axisLabel: { fontSize: 9, color: '#262626' },
        },
        yAxis: [
          {
            type: 'value',
            name: 'D(μm)',
            nameTextStyle: { fontSize: 9, color: '#0072BD' },
            axisLabel: { fontSize: 9, color: '#0072BD' },
            splitLine: { lineStyle: { color: '#EAEAEA', type: 'dashed' } },
          },
          {
            type: 'value',
            name: 'v(mm/s)',
            nameTextStyle: { fontSize: 9, color: '#D95319' },
            axisLabel: { fontSize: 9, color: '#D95319' },
            splitLine: { show: false },
          },
        ],
        series: [
          {
            name: '粒径 D (μm)',
            type: 'line',
            yAxisIndex: 0,
            data: selectedTrack.points.map((p) => p.diameter_um),
            lineStyle: { color: '#0072BD', width: 2 },
            itemStyle: { color: '#0072BD' },
          },
          {
            name: '3D 速度 (mm/s)',
            type: 'line',
            yAxisIndex: 1,
            data: selectedTrack.points.map((p) => p.speed_mm_s),
            lineStyle: { color: '#D95319', width: 1.8, type: 'dashed' },
            itemStyle: { color: '#D95319' },
          },
        ],
      },
      true
    );
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => ro.disconnect();
  }, [selectedTrack, tracksPanelOpen]);

  const handleComputeTracks = async () => {
    if (!jobId) return;
    const request = ++cloudRequest.current;
    setTrackingBusy(true);
    setLoading(false);
    setLoadError(null);
    setSaveNotice(null);
    try {
      const res = await api.computeTracks(jobId, {
        fps_hz: Math.max(1, fpsHz),
        valid_only: validOnly,
        min_confidence: minConf,
        min_track_len: 2,
      });
      if (cloudRequest.current !== request) return;
      setTracks(res.tracks);
      setShowTracks(true);
      setTracksPanelOpen(true);
      if (res.tracks.length > 0) setSelectedTrackId(res.tracks[0].track_id);
      // Reload point cloud so track_id is synced onto every sphere
      const pc = await api.pointCloud(jobId, { valid_only: validOnly, max_points: 120000 });
      if (cloudRequest.current === request) setCloud(pc);
    } catch (err) {
      if (cloudRequest.current === request) setLoadError(err instanceof Error ? err.message : String(err));
    } finally {
      if (cloudRequest.current === request) setTrackingBusy(false);
    }
  };

  const handleSaveTracks = async () => {
    if (!jobId) return;
    setSaveNotice(null);
    let initDir: string | null = null;
    try {
      initDir = window.localStorage.getItem('holoresnet_last_save_dir');
    } catch {
      // ignore
    }
    const res = await api.saveTracksDialog(jobId, initDir);
    if (!res.cancelled && res.saved_path) {
      setSaveNotice(`已保存轨迹表 → ${res.saved_path}`);
    }
  };

  const resetFilters = () => {
    if (!dataBounds) return;
    setXRange([dataBounds.minX, dataBounds.maxX]);
    setYRange([dataBounds.minY, dataBounds.maxY]);
    setZRange([dataBounds.minZ, dataBounds.maxZ]);
    setDRange([dataBounds.minD, dataBounds.maxD]);
    setMinConf(0.0);
    setSelectedTrackId(null);
  };

  const resetCamera = () => {
    const refs = sceneRefs.current;
    if (!refs) return;
    refs.camera.position.set(28, 18, 92);
    refs.controls.target.set(0, 0, 0);
    refs.controls.update();
  };

  return (
    <div className="h-full flex flex-col select-none overflow-hidden" style={{ background: 'var(--ml-figure)' }}>
      {/* MATLAB Ribbon Toolstrip */}
      <div className="ml-toolstrip">
        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-[#505050] w-12">着色维度</span>
                <select value={colorBy} onChange={(e) => setColorBy(e.target.value as ColorBy)} className="ml-select w-[156px] text-[11px]">
                  <option value="diameter">等效粒径 (Diameter μm)</option>
                  <option value="confidence">模型置信度 (Confidence)</option>
                  <option value="frame">时间帧序号 (Frame)</option>
                  <option value="track">独立轨迹 ID (Track ID)</option>
                  <option value="speed">运动速度 (Speed mm/s)</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label className="ml-check text-[11px]">
                  <input type="checkbox" checked={validOnly} onChange={(e) => setValidOnly(e.target.checked)} />
                  仅定径
                </label>
                <button
                  type="button"
                  onClick={() => setFilterBarOpen((v) => !v)}
                  className="ml-btn ml-btn-sm"
                  title="展开或收起空间、粒径与置信度筛选条"
                >
                  <SlidersHorizontal className="w-3 h-3 text-[#0072BD]" />
                  {filterBarOpen ? '收起筛选' : '空间/粒径筛选'}
                </button>
              </div>
            </div>
          </div>
          <div className="ml-group-label">着色与筛选</div>
        </div>

        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-[#505050] w-12">时序模式</span>
                <select
                  value={playbackMode}
                  onChange={(e) => setPlaybackMode(e.target.value as 'all' | 'single' | 'cumulative')}
                  className="ml-select w-[116px] text-[11px]"
                >
                  <option value="all">全部帧叠加</option>
                  <option value="single">单帧切片播放</option>
                  <option value="cumulative">时间累积轨迹</option>
                </select>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-[#505050] w-12">球体比例</span>
                <input
                  type="range"
                  min={0.4}
                  max={3.0}
                  step={0.1}
                  value={sphereScale}
                  onChange={(e) => setSphereScale(Number(e.target.value))}
                  className="sci-slider w-20"
                />
                <span className="font-mono-num text-[11px] text-[#505050] w-7 text-right">{sphereScale.toFixed(1)}×</span>
              </div>
            </div>
          </div>
          <div className="ml-group-label">球体与时序</div>
        </div>

        <div className="ml-group">
          <div className="ml-group-body">
            <div className="ml-stack">
              <div className="flex items-center gap-1">
                <span className="text-[11px] text-[#505050]">帧率</span>
                <input
                  type="number"
                  list="holo-fps-presets"
                  min={1}
                  max={1000000}
                  step={1000}
                  value={fpsInput}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setFpsInput(raw);
                    const n = Number(raw);
                    if (Number.isFinite(n) && n >= 1) {
                      setFpsHz(Math.min(1000000, n));
                    }
                  }}
                  onBlur={() => {
                    const clamped = Math.max(1, Math.min(1000000, Number(fpsInput) || fpsHz || 10000));
                    setFpsHz(clamped);
                    setFpsInput(String(clamped));
                  }}
                  className="ml-input w-[96px] !h-5 font-mono-num text-right text-[11px]"
                  title="高速相机采样帧率 (1–1,000,000 Hz，支持万帧/十万帧级)，用于换算 3D 速度 mm/s 与粒径变化率"
                />
                <datalist id="holo-fps-presets">
                  <option value="2000" />
                  <option value="5000" />
                  <option value="10000" />
                  <option value="20000" />
                  <option value="50000" />
                  <option value="100000" />
                  <option value="200000" />
                </datalist>
                <span className="text-[10px] font-mono-num text-[#7a7a7a]">Hz</span>
              </div>
              <div className="flex items-center gap-2">
                <label className="ml-check text-[11px]">
                  <input type="checkbox" checked={showTracks} onChange={(e) => setShowTracks(e.target.checked)} />
                  显示 3D 轨迹 ({tracks.length})
                </label>
                <div className="flex items-center gap-0.5 text-[10px]">
                  {[10000, 20000, 50000].map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => {
                        setFpsHz(preset);
                        setFpsInput(String(preset));
                      }}
                      className="px-1 h-4 border font-mono-num cursor-pointer"
                      style={
                        fpsHz === preset
                          ? { background: '#E1EEF9', borderColor: '#0072BD', color: '#00457C' }
                          : { background: '#FFFFFF', borderColor: '#CCCCCC', color: '#505050' }
                      }
                      title={`设为 ${preset.toLocaleString()} Hz`}
                    >
                      {preset / 10000}w
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <button onClick={handleComputeTracks} disabled={!jobId || trackingBusy} className="ml-tool-lg">
              {trackingBusy ? <Loader2 className="w-5 h-5 text-[#0072BD] animate-spin" /> : <GitBranch className="w-5 h-5 text-[#0072BD]" />}
              <span>轨迹匹配</span>
            </button>

            <button onClick={handleSaveTracks} disabled={tracks.length === 0} className="ml-tool-lg">
              <Download className="w-5 h-5 text-[#2E7D32]" />
              <span>保存轨迹</span>
            </button>
          </div>
          <div className="ml-group-label">关联追踪与动力学</div>
        </div>

        <div className="ml-group">
          <div className="ml-group-body">
            <button onClick={() => setBgTheme('light')} className={`ml-tool-lg ${bgTheme === 'light' ? 'is-on' : ''}`}>
              <Sun className="w-5 h-5 text-[#0072BD]" />
              <span>科研白底</span>
            </button>
            <button onClick={() => setBgTheme('dark')} className={`ml-tool-lg ${bgTheme === 'dark' ? 'is-on' : ''}`}>
              <Moon className="w-5 h-5 text-[#505050]" />
              <span>深色暗场</span>
            </button>
            <button onClick={resetCamera} className="ml-tool-lg">
              <RotateCcw className="w-5 h-5 text-[#0072BD]" />
              <span>重置视角</span>
            </button>
          </div>
          <div className="ml-group-label">视窗与相机</div>
        </div>
      </div>

      {/* Collapsible Spatial + Diameter + Confidence Interactive Range Bar */}
      {filterBarOpen && dataBounds && (
        <div
          className="px-3 py-1.5 bg-white border-b flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] shrink-0"
          style={{ borderColor: 'var(--ml-line-strong)' }}
        >
          {/* Diameter Range (Slider + Numeric inputs) */}
          <div className="flex items-center gap-1.5">
            <span className="font-semibold text-[#0072BD]">粒径 D (μm):</span>
            <NumericInput
              min={0}
              step={1}
              decimals={1}
              value={dRange[0]}
              onChange={(v) => setDRange([v, Math.max(v, dRange[1])])}
              className="ml-input w-[64px] !h-5 font-mono-num text-right text-[11px]"
            />
            <input
              type="range"
              min={dataBounds.minD}
              max={dataBounds.maxD}
              step={1}
              value={dRange[0]}
              onChange={(e) => setDRange([Math.min(Number(e.target.value), dRange[1]), dRange[1]])}
              className="sci-slider w-16"
              title="最小粒径"
            />
            <span className="text-[#7a7a7a]">~</span>
            <input
              type="range"
              min={dataBounds.minD}
              max={dataBounds.maxD}
              step={1}
              value={dRange[1]}
              onChange={(e) => setDRange([dRange[0], Math.max(Number(e.target.value), dRange[0])])}
              className="sci-slider w-16"
              title="最大粒径"
            />
            <NumericInput
              min={0}
              step={1}
              decimals={1}
              value={dRange[1]}
              onChange={(v) => setDRange([Math.min(dRange[0], v), v])}
              className="ml-input w-[64px] !h-5 font-mono-num text-right text-[11px]"
            />
          </div>

          {/* Confidence Threshold (Slider + Numeric input) */}
          <div className="flex items-center gap-1.5">
            <span className="font-semibold text-[#7E2F8E]">置信度 ≥</span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.02}
              value={minConf}
              onChange={(e) => setMinConf(Number(e.target.value))}
              className="sci-slider w-20"
            />
            <NumericInput
              min={0}
              max={1}
              step={0.02}
              decimals={2}
              value={minConf}
              onChange={setMinConf}
              className="ml-input w-[64px] !h-5 font-mono-num text-right text-[11px]"
              title="输入 0.00–1.00（与 2D 及统计页全局联动）"
            />
          </div>

          {/* Spatial X / Y / Z Range Crop */}
          <div className="flex items-center gap-1.5">
            <span className="font-semibold text-[#262626]">空间 (mm):</span>
            <span className="text-[#0072BD] font-mono-num">X</span>
            <NumericInput
              step={0.2}
              decimals={2}
              value={xRange[0]}
              onChange={(v) => setXRange([v, xRange[1]])}
              className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
            />
            <span>-</span>
            <NumericInput
              step={0.2}
              decimals={2}
              value={xRange[1]}
              onChange={(v) => setXRange([xRange[0], v])}
              className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
            />

            <span className="text-[#2E7D32] font-mono-num ml-1">Y</span>
            <NumericInput
              step={0.2}
              decimals={2}
              value={yRange[0]}
              onChange={(v) => setYRange([v, yRange[1]])}
              className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
            />
            <span>-</span>
            <NumericInput
              step={0.2}
              decimals={2}
              value={yRange[1]}
              onChange={(v) => setYRange([yRange[0], v])}
              className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
            />

            <span className="text-[#D95319] font-mono-num ml-1">Z</span>
            <NumericInput
              step={1}
              decimals={1}
              value={zRange[0]}
              onChange={(v) => setZRange([v, zRange[1]])}
              className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
            />
            <span>-</span>
            <NumericInput
              step={1}
              decimals={1}
              value={zRange[1]}
              onChange={(v) => setZRange([zRange[0], v])}
              className="ml-input w-[58px] !h-5 font-mono-num text-right text-[11px]"
            />
          </div>

          <button type="button" onClick={resetFilters} className="ml-btn ml-btn-sm ml-auto">
            重置筛选
          </button>
        </div>
      )}

      {loadError && <div role="alert" className="px-3 py-2 text-sm text-red-700">点云或轨迹加载失败：{loadError}</div>}
      {saveNotice && (
        <div
          className="px-3 py-1 border-b text-[11px] font-mono-num flex items-center justify-between shrink-0"
          style={{ background: '#E6F4E6', borderColor: '#9CCB8C', color: '#2E6B1F' }}
        >
          <span>{saveNotice}</span>
          <button type="button" onClick={() => setSaveNotice(null)} className="px-1 cursor-pointer">
            ×
          </button>
        </div>
      )}

      {/* Main Split: 3D Canvas + Right Track Kinematics Drawer */}
      <div className="flex-1 flex min-h-0 overflow-hidden p-2 gap-2">
        {/* 3D Figure Container */}
        <div className="flex-1 flex flex-col min-w-0 min-h-0 border bg-white" style={{ borderColor: 'var(--ml-line-strong)' }}>
          <div className="ml-panel-header">
            <span className="font-semibold">3D 燃烧颗粒场视窗（等比例球体 · 物理三维标尺 · 轨迹追踪）</span>
            <div className="flex items-center gap-3 text-[11px] font-mono-num" style={{ color: 'var(--ml-text-2)' }}>
              <span>
                显示球体: <strong>{visibleCount}</strong> / {cloud?.returned ?? 0}
              </span>
              <span>
                Z [{zRange[0].toFixed(0)}, {zRange[1].toFixed(0)}] mm
              </span>
              <button
                type="button"
                onClick={() => setTracksPanelOpen((v) => !v)}
                className="ml-btn ml-btn-sm"
              >
                {tracksPanelOpen ? '隐藏轨迹面板' : `轨迹面板 (${tracks.length})`}
              </button>
            </div>
          </div>

          <div className="flex-1 relative min-h-0">
            <div ref={mountRef} className="w-full h-full" />
            {!jobId && (
              <div className="absolute inset-0 flex items-center justify-center text-[13px] pointer-events-none text-[#7a7a7a]">
                请先在左侧选择一个任务以渲染 3D 粒子球与轨迹。
              </div>
            )}
            {loading && (
              <div
                className="absolute top-2.5 left-2.5 px-2.5 py-1 border text-[11px]"
                style={{ background: 'rgba(255,255,255,0.92)', borderColor: 'var(--ml-blue)', color: '#005A9E' }}
              >
                正在加载 3D 粒子场...
              </div>
            )}

            {/* Colorbar */}
            {dataBounds && (
              <div
                className="absolute bottom-2.5 right-2.5 px-2.5 py-1.5 border text-[10px] font-mono-num space-y-1"
                style={
                  bgTheme === 'light'
                    ? { background: 'rgba(255,255,255,0.94)', borderColor: '#A0A0A0', color: '#212121' }
                    : { background: 'rgba(17,26,38,0.88)', borderColor: '#3B516E', color: '#E2E8F0' }
                }
              >
                <div>
                  {colorBy === 'diameter'
                    ? '等效粒径 (μm · 颜色+球径)'
                    : colorBy === 'confidence'
                      ? '模型置信度'
                      : colorBy === 'speed'
                        ? '3D 运动速度 (mm/s)'
                        : colorBy === 'track'
                          ? '独立颗粒轨迹 ID'
                          : '时间帧序号'}
                </div>
                <div
                  className="w-36 h-2 border"
                  style={{
                    borderColor: bgTheme === 'light' ? '#7F7F7F' : '#475569',
                    background:
                      'linear-gradient(90deg, #30123b 0%, #28bbec 25%, #a2fc3c 50%, #fb8022 75%, #7a0403 100%)',
                  }}
                />
                <div className="flex justify-between">
                  <span>
                    {colorBy === 'diameter'
                      ? dRange[0].toFixed(0)
                      : colorBy === 'confidence'
                        ? minConf.toFixed(2)
                        : colorBy === 'speed'
                          ? '0'
                          : '1'}
                  </span>
                  <span>
                    {colorBy === 'diameter'
                      ? dRange[1].toFixed(0)
                      : colorBy === 'confidence'
                        ? '1.00'
                        : colorBy === 'speed'
                          ? speedLookup.maxSpd.toFixed(1)
                          : colorBy === 'track'
                            ? String(Math.max(1, tracks.length))
                            : String(totalFrames)}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Drawer: Independent Particle Tracks & Kinematics */}
        {tracksPanelOpen && (
          <div
            className="w-[340px] shrink-0 flex flex-col border bg-white overflow-hidden"
            style={{ borderColor: 'var(--ml-line-strong)' }}
          >
            <div className="ml-panel-header">
              <span className="font-semibold">
                独立颗粒轨迹序列 ({tracks.length})
              </span>
              {selectedTrackId !== null && (
                <button
                  type="button"
                  onClick={() => setSelectedTrackId(null)}
                  className="text-[11px] text-[#0072BD] hover:underline cursor-pointer"
                >
                  显示全部
                </button>
              )}
            </div>

            {tracks.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center p-5 text-center text-[12px] text-[#7a7a7a] gap-2">
                <GitBranch className="w-7 h-7 text-[#A0A0A0]" />
                <p>点击上方工具栏「轨迹匹配」，基于三维坐标与粒径连续性自动匹配各帧颗粒，分配独立 Track ID 并计算速度与粒径演化。</p>
              </div>
            ) : (
              <>
                <div className="flex-1 overflow-y-auto min-h-0">
                  <table className="ml-table font-mono-num text-[11px]">
                    <thead>
                      <tr>
                        <th>Track</th>
                        <th>帧段</th>
                        <th>速度 mm/s</th>
                        <th>D₀→D₁ (ΔD μm)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tracks.map((tr) => {
                        const sel = selectedTrackId === tr.track_id;
                        const deltaStr =
                          tr.delta_diam_um != null
                            ? `${tr.delta_diam_um >= 0 ? '+' : ''}${tr.delta_diam_um.toFixed(1)}`
                            : '—';
                        return (
                          <tr
                            key={tr.track_id}
                            onClick={() => setSelectedTrackId((cur) => (cur === tr.track_id ? null : tr.track_id))}
                            className={`cursor-pointer ${sel ? 'is-selected' : ''}`}
                          >
                            <td className="font-semibold text-[#0072BD]">T{tr.track_id}</td>
                            <td>
                              {tr.frame_start}-{tr.frame_end} ({tr.frame_count}f)
                            </td>
                            <td className="text-[#D95319]">{tr.mean_speed_mm_s.toFixed(1)}</td>
                            <td>
                              {tr.start_diam_um?.toFixed(0) ?? '-'}→{tr.end_diam_um?.toFixed(0) ?? '-'} ({deltaStr})
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Selected Track Velocity & Diameter Evolution Chart */}
                {selectedTrack && (
                  <div className="border-t p-2 bg-[#FAFAFA] shrink-0 space-y-1" style={{ borderColor: 'var(--ml-line-strong)' }}>
                    <div className="flex items-center justify-between text-[11px] font-mono-num">
                      <span className="font-semibold text-[#00457C]">
                        轨迹 T{selectedTrack.track_id} 动力学演化
                      </span>
                      <span className="text-[#505050]">
                        dD/dt: {selectedTrack.diam_rate_um_per_ms != null ? `${selectedTrack.diam_rate_um_per_ms.toFixed(2)} μm/ms` : '—'}
                      </span>
                    </div>
                    <div className="text-[10px] font-mono-num text-[#505050] flex justify-between">
                      <span>总位移 {selectedTrack.total_disp_mm.toFixed(2)} mm</span>
                      <span>
                        v̄=({selectedTrack.mean_vx_mm_s.toFixed(0)}, {selectedTrack.mean_vy_mm_s.toFixed(0)}, {selectedTrack.mean_vz_mm_s.toFixed(0)}) mm/s
                      </span>
                    </div>
                    <div ref={trackChartRef} className="w-full h-36 bg-white border" style={{ borderColor: 'var(--ml-line)' }} />
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>

      {/* Time-Series Playback Bar */}
      {playbackMode !== 'all' && totalFrames > 1 && (
        <div
          className="px-3 py-1.5 border-t flex items-center gap-2.5 text-[11px] shrink-0"
          style={{ background: 'var(--ml-toolstrip)', borderColor: 'var(--ml-line-strong)' }}
        >
          <button onClick={() => setPlaying((v) => !v)} className="ml-btn ml-btn-sm">
            {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            {playing ? '暂停' : '播放'}
          </button>
          <input
            type="range"
            min={1}
            max={totalFrames}
            step={1}
            value={curFrame}
            onChange={(e) => setCurFrame(Number(e.target.value))}
            className="sci-slider flex-1"
          />
          <span className="font-mono-num text-[#005A9E] w-24 text-right">
            帧 {curFrame} / {totalFrames}
          </span>
        </div>
      )}
    </div>
  );
};
