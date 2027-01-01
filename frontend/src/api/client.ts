import type {
  BatchCompareResponse,
  FocusCurveResponse,
  FrameSummary,
  JobCreateRequest,
  JobDetail,
  JobSummary,
  ParticlePageResponse,
  PointCloudResponse,
  RawDiagResult,
  RawPlaneResult,
  SequenceScanResponse,
  SystemCapabilities,
  TelemetrySnapshot,
} from './types';

function resolveDefaultBase(): string {
  // In Tauri desktop shell (tauri:// or http://tauri.localhost), connect directly to local FastAPI
  if (typeof window !== 'undefined') {
    const desktop = window as Window & { __STUDIO_API_PORT__?: number };
    const proto = window.location.protocol;
    const inDesktop = proto === 'tauri:' || window.location.hostname === 'tauri.localhost';
    const desktopPort = desktop.__STUDIO_API_PORT__ ?? Number(new URLSearchParams(window.location.search).get('studio_port'));
    if (inDesktop && Number.isInteger(desktopPort) && desktopPort > 0 && desktopPort <= 65535 && desktopPort !== 8765) {
      return `http://127.0.0.1:${desktopPort}`;
    }
    const stored = window.localStorage.getItem('holoresnet_api_base');
    if (stored) return stored.replace(/\/+$/, '');
    if (inDesktop) {
      return 'http://127.0.0.1:8765';
    }
    return ''; // Same origin, including Vite development proxy.
  }
  return 'http://127.0.0.1:8765';
}

let apiBase = resolveDefaultBase();

export function getApiBase(): string {
  return apiBase;
}

export function setApiBase(url: string): void {
  apiBase = url.trim().replace(/\/+$/, '');
  if (typeof window !== 'undefined') {
    if (apiBase) {
      window.localStorage.setItem('holoresnet_api_base', apiBase);
    } else {
      window.localStorage.removeItem('holoresnet_api_base');
    }
  }
}

export function getWsUrl(): string {
  if (apiBase) {
    return apiBase.replace(/^http/, 'ws') + '/ws/telemetry';
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/telemetry`;
}

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${apiBase}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => reqJson<{ status: string; version: string; gpu_available: boolean; gpu_name: string | null }>('/api/health'),
  capabilities: () => reqJson<SystemCapabilities>('/api/system/capabilities'),
  telemetry: () => reqJson<TelemetrySnapshot>('/api/system/telemetry'),
  releaseVram: () => reqJson<{ released: boolean; telemetry: TelemetrySnapshot }>('/api/system/release-vram', { method: 'POST' }),

  scanSequence: (body: {
    directory: string;
    pattern?: string;
    regex?: string | null;
    sort_by?: 'natural' | 'name' | 'mtime';
    start_index?: number;
    limit?: number | null;
  }) => reqJson<SequenceScanResponse>('/api/files/scan-sequence', { method: 'POST', body: JSON.stringify(body) }),

  browseDirectory: (path?: string) => {
    const qs = path ? `?path=${encodeURIComponent(path)}` : '';
    return reqJson<import('./types').DirectoryBrowseResponse>(`/api/files/browse${qs}`);
  },

  pickDialog: (body: { mode: 'folder' | 'files' | 'file'; initial_dir?: string | null; title?: string | null }) =>
    reqJson<import('./types').FilePickResponse>('/api/files/pick-dialog', { method: 'POST', body: JSON.stringify(body) }),

  saveJobDialog: (
    jobId: string,
    body: {
      artifact: 'all_bundle' | 'csv' | 'parquet' | 'batch_summary' | 'hybrid_summary' | 'run_manifest';
      initial_dir?: string | null;
    }
  ) =>
    reqJson<import('./types').SaveDialogResponse>(`/api/jobs/${encodeURIComponent(jobId)}/save-dialog`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  saveContentDialog: (body: {
    default_filename: string;
    file_ext: 'png' | 'svg' | 'csv' | 'json';
    content_base64: string;
    initial_dir?: string | null;
    title?: string | null;
    png_dpi?: number;
  }) =>
    reqJson<import('./types').SaveDialogResponse>('/api/files/save-content-dialog', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  listJobs: async () => {
    const pageSize = 500;
    const jobs = new Map<string, JobSummary>();
    for (let offset = 0; ; offset += pageSize) {
      const page = await reqJson<JobSummary[]>(`/api/jobs?limit=${pageSize}&offset=${offset}`);
      for (const job of page) jobs.set(job.job_id, job);
      if (page.length < pageSize) return [...jobs.values()];
    }
  },
  getJob: (jobId: string) => reqJson<JobDetail>(`/api/jobs/${encodeURIComponent(jobId)}`),
  createJob: (body: JobCreateRequest) => reqJson<JobDetail>('/api/jobs', { method: 'POST', body: JSON.stringify(body) }),
  pauseJob: (jobId: string) => reqJson<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}/pause`, { method: 'POST' }),
  resumeJob: (jobId: string) => reqJson<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}/resume`, { method: 'POST' }),
  cancelJob: (jobId: string) => reqJson<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' }),
  deleteJob: (jobId: string, deleteFiles = false) =>
    reqJson<{ deleted: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}?delete_files=${deleteFiles}`, { method: 'DELETE' }),

  listFrames: (jobId: string) => reqJson<FrameSummary[]>(`/api/jobs/${encodeURIComponent(jobId)}/frames`),

  queryParticles: (
    jobId: string,
    params: {
      frame_index?: number;
      valid_only?: boolean;
      z_min_mm?: number;
      z_max_mm?: number;
      min_confidence?: number;
      sort_by?: string;
      sort_desc?: boolean;
      limit?: number;
      offset?: number;
    } = {}
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null) qs.set(k, String(v));
    });
    return reqJson<ParticlePageResponse>(`/api/jobs/${encodeURIComponent(jobId)}/particles?${qs.toString()}`);
  },

  pointCloud: (
    jobId: string,
    params: { frame_start?: number; frame_end?: number; valid_only?: boolean; min_confidence?: number; max_points?: number } = {}
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null) qs.set(k, String(v));
    });
    return reqJson<PointCloudResponse>(`/api/jobs/${encodeURIComponent(jobId)}/point-cloud?${qs.toString()}`);
  },

  focusCurve: (
    jobId: string,
    frameIndex: number,
    particleId: number,
    spanMm = 6.0,
    stepMm = 0.25,
    method: 'complex_algo004' | 'legacy' = 'complex_algo004'
  ) =>
    reqJson<FocusCurveResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/particles/${particleId}/focus-curve?span_mm=${spanMm}&step_mm=${stepMm}&method=${method}`
    ),

  reviewParticle: (
    jobId: string,
    frameIndex: number,
    particleId: number,
    body: {
      review_status: 'unreviewed' | 'confirmed' | 'flagged' | 'deleted';
      apply_refined_z_mm?: number | null;
      apply_refined_diameter_um?: number | null;
      apply_refined_longest_diameter_um?: number | null;
      apply_refined_shortest_diameter_um?: number | null;
      apply_refined_circularity?: number | null;
      apply_focus_status?: string | null;
    }
  ) =>
    reqJson<{ particle: import('./types').ParticleRecord; job_aggregate: Record<string, unknown> }>(
      `/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/particles/${particleId}/review`,
      { method: 'PATCH', body: JSON.stringify(body) }
    ),

  undoParticle: (jobId: string, frameIndex: number, particleId: number, toOriginal = false) =>
    reqJson<{ particle: import('./types').ParticleRecord; job_aggregate: Record<string, unknown>; undone: boolean }>(
      `/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/particles/${particleId}/undo`,
      { method: 'POST', body: JSON.stringify({ to_original: toOriginal }) }
    ),

  compactJob: (jobId: string, storageProfile: 'balanced' | 'compact' = 'balanced') =>
    reqJson<import('./types').JobCompactResponse>(`/api/jobs/${encodeURIComponent(jobId)}/compact`, {
      method: 'POST',
      body: JSON.stringify({ storage_profile: storageProfile }),
    }),

  discoverBatchSuite: (body: {
    root_dir: string;
    max_frame_gap?: number;
    min_segment_frames?: number;
    max_frames_per_segment?: number | null;
    sample_mode?: 'center' | 'head' | 'stride';
    filename_regex?: string | null;
  }) =>
    reqJson<import('./types').BatchSuiteDiscoverResponse>('/api/batch-suite/discover', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  submitBatchSuite: (body: import('./types').BatchSuiteSubmitRequest) =>
    reqJson<import('./types').BatchSuiteDetail>('/api/batch-suite/submit', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  listBatchSuites: () => reqJson<import('./types').BatchSuiteDetail[]>('/api/batch-suite?limit=50'),

  getBatchSuite: (suiteId: string) =>
    reqJson<import('./types').BatchSuiteDetail>(`/api/batch-suite/${encodeURIComponent(suiteId)}`),

  cancelBatchSuite: (suiteId: string) =>
    reqJson<{ suite_id: string; cancelled_jobs: number; suite: import('./types').BatchSuiteDetail }>(
      `/api/batch-suite/${encodeURIComponent(suiteId)}/cancel`,
      { method: 'POST' }
    ),

  compactBatchSuite: (suiteId: string, storageProfile: 'balanced' | 'compact' = 'balanced') =>
    reqJson<{ suite_id: string; compacted_jobs: number; freed_mb: number; profile: string; suite: import('./types').BatchSuiteDetail }>(
      `/api/batch-suite/${encodeURIComponent(suiteId)}/compact`,
      { method: 'POST', body: JSON.stringify({ storage_profile: storageProfile }) }
    ),

  exportSuiteSummaryDialog: (suiteId: string, initialDir?: string | null) => {
    const qs = initialDir ? `?initial_dir=${encodeURIComponent(initialDir)}` : '';
    return reqJson<import('./types').SaveDialogResponse>(
      `/api/batch-suite/${encodeURIComponent(suiteId)}/export-summary${qs}`,
      { method: 'POST' }
    );
  },

  recheckParticle: (
    jobId: string,
    frameIndex: number,
    particleId: number,
    body: { span_mm?: number; step_mm?: number; auto_flag?: boolean; method?: 'complex_algo004' | 'legacy' } = {}
  ) =>
    reqJson<import('./types').ParticleRecheckResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/particles/${particleId}/recheck`,
      { method: 'POST', body: JSON.stringify(body) }
    ),

  recomputeManualRoi: (
    jobId: string,
    frameIndex: number,
    body: { x0_px: number; y0_px: number; x1_px: number; y1_px: number; z_hint_mm: number; span_mm?: number; step_mm?: number }
  ) =>
    reqJson<import('./types').ManualRoiRecomputeResponse>(
      `/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/roi-recompute`,
      { method: 'POST', body: JSON.stringify(body) }
    ),

  computeTracks: (
    jobId: string,
    body: {
      fps_hz?: number;
      max_disp_xy_um?: number;
      max_disp_z_mm?: number;
      max_diam_ratio?: number;
      max_frame_gap?: number;
      min_track_len?: number;
      valid_only?: boolean;
      min_confidence?: number;
    } = {}
  ) =>
    reqJson<import('./types').TrackListResponse>(`/api/jobs/${encodeURIComponent(jobId)}/tracks/compute`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  listTracks: (jobId: string) => reqJson<import('./types').TrackListResponse>(`/api/jobs/${encodeURIComponent(jobId)}/tracks`),

  saveTracksDialog: (jobId: string, initialDir?: string | null) => {
    const qs = initialDir ? `?initial_dir=${encodeURIComponent(initialDir)}` : '';
    return reqJson<import('./types').SaveDialogResponse>(`/api/jobs/${encodeURIComponent(jobId)}/tracks/save-dialog${qs}`, {
      method: 'POST',
    });
  },

  compareBatches: (body: {
    job_ids: string[];
    bin_count?: number;
    d_min_um?: number | null;
    d_max_um?: number | null;
    z_min_mm?: number | null;
    z_max_mm?: number | null;
    min_confidence?: number | null;
    valid_only?: boolean;
  }) => reqJson<BatchCompareResponse>('/api/analytics/compare', { method: 'POST', body: JSON.stringify(body) }),

  frameImageUrl: (jobId: string, frameIndex: number, kind: 'raw' | 'all_focus' | 'all_focus_clean' | 'particles' | 'substrate_mask') =>
    `${apiBase}/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/image?kind=${kind}`,

  exportUrl: (jobId: string, artifact: 'csv' | 'parquet' | 'batch_summary' | 'hybrid_summary' | 'run_manifest') =>
    `${apiBase}/api/jobs/${encodeURIComponent(jobId)}/export/${artifact}`,

  async fetchZSliceRaw(
    jobId: string,
    frameIndex: number,
    zMm: number,
    opts: { vmin?: number; vmax?: number; autoContrast?: boolean; downsample?: number; signal?: AbortSignal } = {}
  ): Promise<RawPlaneResult> {
    const qs = new URLSearchParams({
      z_mm: zMm.toFixed(3),
      fmt: 'raw_u8',
      downsample: String(opts.downsample ?? 1),
      auto_contrast: String(Boolean(opts.autoContrast)),
    });
    if (opts.vmin !== undefined) qs.set('vmin', String(opts.vmin));
    if (opts.vmax !== undefined) qs.set('vmax', String(opts.vmax));
    const res = await fetch(`${apiBase}/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/z-slice?${qs.toString()}`, {
      signal: opts.signal,
    });
    if (!res.ok) throw new Error(`Z-slice failed: ${res.status}`);
    const buf = await res.arrayBuffer();
    return {
      bytes: new Uint8Array(buf),
      width: Number(res.headers.get('x-image-width') || 1280),
      height: Number(res.headers.get('x-image-height') || 1024),
      reconMs: Number(res.headers.get('x-recon-ms') || 0),
      totalMs: Number(res.headers.get('x-total-ms') || 0),
      zMm: Number(res.headers.get('x-z-mm') || zMm),
    };
  },

  async fetchDiagnosticRaw(
    jobId: string,
    frameIndex: number,
    mapName:
      | 'alpha_pod'
      | 'alpha_static'
      | 'focus_attn'
      | 'k_eff'
      | 'w_raw'
      | 'w_static'
      | 'w_pod'
      | 'sheath_mov'
      | 'sheath_l2',
    signal?: AbortSignal
  ): Promise<RawDiagResult> {
    const res = await fetch(
      `${apiBase}/api/jobs/${encodeURIComponent(jobId)}/frames/${frameIndex}/diagnostics/${mapName}?fmt=raw_u8&full_res=true`,
      { signal }
    );
    if (!res.ok) throw new Error(`Diagnostic map '${mapName}' unavailable (${res.status})`);
    const buf = await res.arrayBuffer();
    return {
      bytes: new Uint8Array(buf),
      width: Number(res.headers.get('x-image-width') || 1280),
      height: Number(res.headers.get('x-image-height') || 1024),
      mean: Number(res.headers.get('x-mean') || 0),
      p50: Number(res.headers.get('x-p50') || 0),
      p90: Number(res.headers.get('x-p90') || 0),
      activeFrac: Number(res.headers.get('x-active-frac') || 0),
    };
  },
};
