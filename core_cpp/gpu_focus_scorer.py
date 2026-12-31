"""Strike #2: Fused CUDA FocusScorer kernel, batched OpenMP measure_at_focus, and GPU compose_focus."""

from __future__ import annotations

from collections import defaultdict
from math import ceil, isfinite

import cupy as cp
import numpy as np

import core_cpp


_PROPAGATE_KERNELS_SRC = r'''
extern "C" __global__ void build_spectra_batch_kernel(
    const float2* __restrict__ spectrum,      // (Hp * Wp)
    const float* __restrict__ kz_offset,      // (Hp * Wp)
    const unsigned char* __restrict__ prop,   // (Hp * Wp)
    const float* __restrict__ samp_rate,      // (Hp * Wp)
    const float* __restrict__ z_m_arr,        // (B,)
    const int B,
    const int HW,
    const int bandlimit,
    float2* __restrict__ out_spectra          // (B * Hp * Wp)
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HW) return;
    const unsigned char is_prop = prop[idx];
    if (!is_prop) {
        for (int b = 0; b < B; ++b) {
            out_spectra[(size_t)b * HW + idx] = make_float2(0.0f, 0.0f);
        }
        return;
    }
    const float2 sp = spectrum[idx];
    const float kz = kz_offset[idx];
    const float sr = samp_rate[idx];
    for (int b = 0; b < B; ++b) {
        const float zm = z_m_arr[b];
        if (bandlimit && (sr * fabsf(zm) > 1.0f)) {
            out_spectra[(size_t)b * HW + idx] = make_float2(0.0f, 0.0f);
        } else {
            float s, c;
            sincosf(kz * zm, &s, &c);
            out_spectra[(size_t)b * HW + idx] = make_float2(
                sp.x * c - sp.y * s,
                sp.x * s + sp.y * c
            );
        }
    }
}

extern "C" __global__ void crop_intensity_batch_kernel(
    const float2* __restrict__ fields,   // (B, Hp, Wp)
    const int B,
    const int Hp,
    const int Wp,
    const int y0,
    const int x0,
    const int H,
    const int W,
    float* __restrict__ out_intensity    // (B, H, W)
) {
    const int total = B * H * W;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const int hw = H * W;
    const int b = gid / hw;
    const int rem = gid - b * hw;
    const int r = rem / W;
    const int c = rem - r * W;
    const float2 f = fields[((size_t)b * Hp + (y0 + r)) * Wp + (x0 + c)];
    out_intensity[gid] = f.x * f.x + f.y * f.y;
}
'''

_PROP_BUILD_KERNEL = None
_PROP_CROP_KERNEL = None


def _get_prop_kernels():
    global _PROP_BUILD_KERNEL, _PROP_CROP_KERNEL
    if _PROP_BUILD_KERNEL is None:
        _PROP_BUILD_KERNEL = cp.RawKernel(_PROPAGATE_KERNELS_SRC, "build_spectra_batch_kernel")
        _PROP_CROP_KERNEL = cp.RawKernel(_PROPAGATE_KERNELS_SRC, "crop_intensity_batch_kernel")
    return _PROP_BUILD_KERNEL, _PROP_CROP_KERNEL


def fast_propagate_intensity_batches(recon, depths_mm, batch_size: int | None = None):
    """Fused CUDA angular-spectrum batch propagator yielding (batch_depths, planes_bhw_f32).

    Automatically caps `batch_size` to the active GPU's VRAM tier and recovers gracefully
    from CuPy/PyTorch OOM by releasing memory pools and halving the batch size.
    """
    from core_cpp.gpu_vram_profile import get_gpu_vram_profile, release_gpu_memory_pools

    depths = np.asarray(list(depths_mm), dtype=np.float64)
    if depths.size == 0:
        return
    dev_idx = int(getattr(recon.config, "gpu_device", 0))
    prof = get_gpu_vram_profile(dev_idx)
    eff_bs = int(prof.asm_intensity_batch_size if batch_size is None else min(int(batch_size), prof.asm_intensity_batch_size))
    eff_bs = max(1, eff_bs)

    if not (recon.use_gpu and recon.config.output_quantity == "intensity"):
        for batch_depths, fields in recon.propagate_field_batches_device(depths, batch_size=eff_bs):
            B = len(batch_depths)
            planes_list = [recon._to_quantity_device(fields[b], float(batch_depths[b])) for b in range(B)]
            planes_bhw = cp.ascontiguousarray(cp.stack(planes_list, axis=0), dtype=cp.float32) if recon.use_gpu else np.stack(planes_list, axis=0)
            yield batch_depths, planes_bhw
            del planes_list, fields
        return

    build_k, crop_k = _get_prop_kernels()
    Hp, Wp = recon.padded_shape
    H, W = recon.original_shape
    y0 = (Hp - H) // 2
    x0 = (Wp - W) // 2
    HW_pad = Hp * Wp
    bandlimit = 1 if recon.config.angular_spectrum_bandlimit else 0

    spec = cp.ascontiguousarray(recon._spectrum, dtype=cp.complex64)
    kz = cp.ascontiguousarray(recon.kz_offset, dtype=cp.float32)
    prop = cp.ascontiguousarray(recon.propagating, dtype=cp.uint8)
    srate = cp.ascontiguousarray(recon._sampling_rate, dtype=cp.float32)

    threads = 256
    blocks_spec = (HW_pad + threads - 1) // threads

    # Reuse one scratch spectra buffer across batches; halve automatically if low-VRAM OOM occurs
    max_b = min(eff_bs, int(depths.size))
    spectra_buf = None
    start = 0
    while start < int(depths.size):
        batch_depths = depths[start : start + max_b]
        B = int(batch_depths.size)
        try:
            if spectra_buf is None or spectra_buf.shape[0] < B:
                spectra_buf = cp.empty((max_b, Hp, Wp), dtype=cp.complex64)
            z_m_gpu = cp.asarray((batch_depths * 1e-3).astype(np.float32))
            sp_view = spectra_buf[:B]
            build_k(
                (blocks_spec,), (threads,),
                (spec, kz, prop, srate, z_m_gpu, np.int32(B), np.int32(HW_pad), np.int32(bandlimit), sp_view),
            )
            fields = cp.fft.ifft2(sp_view, axes=(-2, -1))
            out_bhw = cp.empty((B, H, W), dtype=cp.float32)
            total_out = B * H * W
            blocks_out = (total_out + threads - 1) // threads
            crop_k(
                (blocks_out,), (threads,),
                (fields, np.int32(B), np.int32(Hp), np.int32(Wp), np.int32(y0), np.int32(x0), np.int32(H), np.int32(W), out_bhw),
            )
            del fields
        except cp.cuda.memory.OutOfMemoryError:
            spectra_buf = None
            release_gpu_memory_pools(dev_idx)
            if max_b <= 1:
                raise
            max_b = max(1, max_b // 2)
            continue
        yield batch_depths, out_bhw
        del out_bhw
        start += B


# Fused CUDA kernel: 1 block (256 threads) per (plane_in_batch, member_roi) pair.
# Computes exact bilinear sampling (order=1, mode='nearest'), exact IEEE-754 median of
# background ring via 512-element shared-memory bitonic sort, and weighted core/edge score.
_FOCUS_SCORE_KERNEL_SRC = r'''
extern "C" __global__ void focus_score_batch_kernel(
    const float* __restrict__ planes,       // (B, H, W)
    const int H,
    const int W,
    const int* __restrict__ plane_ids,      // (P,)
    const int* __restrict__ member_ids,     // (P,)
    const int P,
    const float* __restrict__ roi_params,   // (M, 4): cx, cy, hx, hy
    const float* __restrict__ w_core_625,   // (M, 625)
    const float* __restrict__ w_edge_576,   // (M, 576)
    const int* __restrict__ bg_idx,         // (N_bg,)
    const int N_bg,
    const float* __restrict__ w_inside_625, // (625,) 1/N_in inside mask else 0
    const float* __restrict__ w_outside_625,// (625,) 1/N_out inside mask else 0
    const float* __restrict__ w_outer_576,  // (576,) 1/N_oe inside mask else 0
    float* __restrict__ out_scores          // (P,)
) {
    const int pid = blockIdx.x;
    if (pid >= P) return;

    const int tid = threadIdx.x;
    const int b = plane_ids[pid];
    const int m = member_ids[pid];

    const float* plane = planes + ((size_t)b * H * W);
    const float cx = roi_params[m * 4 + 0];
    const float cy = roi_params[m * 4 + 1];
    const float hx = roi_params[m * 4 + 2];
    const float hy = roi_params[m * 4 + 3];

    __shared__ float pix[625];
    __shared__ float bg_buf[512];
    __shared__ float red_core[256];
    __shared__ float red_in[256];
    __shared__ float red_out[256];
    __shared__ float red_ein[256];
    __shared__ float red_eout[256];

    const float fH1 = (float)(H - 1);
    const float fW1 = (float)(W - 1);

    // 1. Sample 25x25 bilinear pixels (exact map_coordinates order=1, mode='nearest')
    for (int p = tid; p < 625; p += 256) {
        const int iy = p / 25;
        const int ix = p - iy * 25;
        const float gx = -1.5f + 0.125f * (float)ix;
        const float gy = -1.5f + 0.125f * (float)iy;
        float r = cy + hy * gy;
        float c = cx + hx * gx;
        if (r < 0.0f) r = 0.0f; else if (r > fH1) r = fH1;
        if (c < 0.0f) c = 0.0f; else if (c > fW1) c = fW1;
        const int r0 = (int)floorf(r);
        const int c0 = (int)floorf(c);
        const int r1 = (r0 + 1 < H) ? (r0 + 1) : (H - 1);
        const int c1 = (c0 + 1 < W) ? (c0 + 1) : (W - 1);
        const float dr = r - (float)r0;
        const float dc = c - (float)c0;
        const float v00 = plane[r0 * W + c0];
        const float v01 = plane[r0 * W + c1];
        const float v10 = plane[r1 * W + c0];
        const float v11 = plane[r1 * W + c1];
        pix[p] = (1.0f - dr) * ((1.0f - dc) * v00 + dc * v01)
               + dr * ((1.0f - dc) * v10 + dc * v11);
    }
    __syncthreads();

    // 2. Load background pixels into 512-slot shared buffer & run exact bitonic sort
    for (int i = tid; i < 512; i += 256) {
        bg_buf[i] = (i < N_bg) ? pix[bg_idx[i]] : 3.402823466e+38f;
    }
    __syncthreads();

    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < 256; idx += 256) {
                // Map idx in [0, 256) to pair (i, ixj) with (i & j) == 0
                const int lo = idx & (j - 1);
                const int hi = (idx - lo) << 1;
                const int i = hi + lo;
                const int ixj = i | j;
                const bool ascending = ((i & k) == 0);
                const float a = bg_buf[i];
                const float bval = bg_buf[ixj];
                if ((ascending && a > bval) || (!ascending && a < bval)) {
                    bg_buf[i] = bval;
                    bg_buf[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    // 3. Accumulate core_mean, inside_edge_mean, outside_edge_mean, edge_in, outer_edge_mean
    const float* wc = w_core_625 + ((size_t)m * 625);
    const float* we = w_edge_576 + ((size_t)m * 576);
    float s_core = 0.0f;
    float s_in = 0.0f;
    float s_out = 0.0f;
    for (int p = tid; p < 625; p += 256) {
        const float pv = pix[p];
        s_core += pv * wc[p];
        s_in += pv * w_inside_625[p];
        s_out += pv * w_outside_625[p];
    }
    float s_ein = 0.0f;
    float s_eout = 0.0f;
    for (int e = tid; e < 576; e += 256) {
        const int r = e / 24;
        const int c = e - r * 24;
        const int p00 = r * 25 + c;
        const float base = pix[p00];
        const float dy = pix[p00 + 25] - base;
        const float dx = pix[p00 + 1] - base;
        const float emag = hypotf(dy, dx);
        s_ein += emag * we[e];
        s_eout += emag * w_outer_576[e];
    }
    red_core[tid] = s_core;
    red_in[tid] = s_in;
    red_out[tid] = s_out;
    red_ein[tid] = s_ein;
    red_eout[tid] = s_eout;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red_core[tid] += red_core[tid + stride];
            red_in[tid] += red_in[tid + stride];
            red_out[tid] += red_out[tid + stride];
            red_ein[tid] += red_ein[tid + stride];
            red_eout[tid] += red_eout[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float background = (N_bg & 1)
            ? bg_buf[N_bg >> 1]
            : 0.5f * (bg_buf[(N_bg >> 1) - 1] + bg_buf[N_bg >> 1]);
        const float contrast = fmaxf(0.0f, background - red_core[0]);
        const float signed_edge = fmaxf(0.0f, red_out[0] - red_in[0]);
        const float structure = fmaxf(0.0f, red_ein[0] - red_eout[0]);
        const float denom = fmaxf(background, 0.2f);
        out_scores[pid] = contrast * signed_edge * sqrtf(structure) / denom;
    }
}
'''

_KERNEL_CACHE = None


def _get_focus_kernel():
    global _KERNEL_CACHE
    if _KERNEL_CACHE is None:
        _KERNEL_CACHE = cp.RawKernel(_FOCUS_SCORE_KERNEL_SRC, "focus_score_batch_kernel")
    return _KERNEL_CACHE


# Precomputed static 25x25 / 24x24 mask tables on GPU
_STATIC_MASKS_CACHE = None


def _get_static_masks():
    global _STATIC_MASKS_CACHE
    if _STATIC_MASKS_CACHE is None:
        grid = np.linspace(-1.5, 1.5, 25)
        xx, yy = np.meshgrid(grid, grid)
        radius = np.hypot(xx, yy)
        core = (radius <= 0.85)
        background = (radius >= 1.1)
        inside_edge = ((radius >= 0.60) & (radius <= 0.94))
        outside_edge = ((radius > 1.03) & (radius <= 1.30))
        edge_radius = np.hypot(xx[:-1, :-1] + 0.0625, yy[:-1, :-1] + 0.0625)
        edge_band = ((edge_radius >= 0.72) & (edge_radius <= 1.18))
        outer_edge = (edge_radius > 1.23)

        bg_idx = np.flatnonzero(background.ravel()).astype(np.int32)
        assert len(bg_idx) <= 512, f"Expected N_bg <= 512, got {len(bg_idx)}"

        w_in = np.where(inside_edge.ravel(), 1.0 / inside_edge.sum(), 0.0).astype(np.float32)
        w_out = np.where(outside_edge.ravel(), 1.0 / outside_edge.sum(), 0.0).astype(np.float32)
        w_oe = np.where(outer_edge.ravel(), 1.0 / outer_edge.sum(), 0.0).astype(np.float32)
        w_core_unif = np.where(core.ravel(), 1.0 / core.sum(), 0.0).astype(np.float32)
        w_edge_unif = np.where(edge_band.ravel(), 1.0 / edge_band.sum(), 0.0).astype(np.float32)

        _STATIC_MASKS_CACHE = {
            "core_np": core,
            "edge_band_np": edge_band,
            "focus_zone_np": (radius <= 1.18),
            "bg_idx_gpu": cp.asarray(bg_idx),
            "n_bg": int(len(bg_idx)),
            "w_in_gpu": cp.asarray(w_in),
            "w_out_gpu": cp.asarray(w_out),
            "w_oe_gpu": cp.asarray(w_oe),
            "w_core_unif_gpu": cp.asarray(w_core_unif),
            "w_edge_unif_gpu": cp.asarray(w_edge_unif),
            "core_flat_idx_gpu": cp.asarray(np.flatnonzero(core.ravel()).astype(np.int32)),
            "edge_flat_idx_gpu": cp.asarray(np.flatnonzero(edge_band.ravel()).astype(np.int32)),
        }
    return _STATIC_MASKS_CACHE


class FastFocusScorer:
    """Drop-in GPU-fused replacement for `hybrid_physical_focus.FocusScorer`."""

    def __init__(self, reconstructor, boxes, board, *, attention_map=None, attn_threshold=0.20):
        self.use_fast_cuda = bool(reconstructor.use_gpu and not board)
        self.board = board
        self.xp = cp if reconstructor.use_gpu else np

        if not self.use_fast_cuda:
            # Fallback to original FocusScorer for board mode or CPU backend
            from hybrid_physical_focus import FocusScorer as OrigFocusScorer
            self._fallback = OrigFocusScorer(
                reconstructor, boxes, board, attention_map=attention_map, attn_threshold=attn_threshold
            )
            return

        self._fallback = None
        masks = _get_static_masks()
        self._masks = masks
        self._kernel = _get_focus_kernel()

        boxes_f = np.asarray(boxes, dtype=np.float64)
        M = len(boxes_f)
        center = (boxes_f[:, :2] + boxes_f[:, 2:]) / 2.0
        half_wh = (boxes_f[:, 2:] - boxes_f[:, :2]) / 2.0
        roi_params = np.column_stack((center[:, 0], center[:, 1], half_wh[:, 0], half_wh[:, 1])).astype(np.float32)
        self.roi_params_gpu = cp.asarray(roi_params)

        if attention_map is None:
            self.w_core_625_gpu = cp.broadcast_to(masks["w_core_unif_gpu"][None, :], (M, 625)).copy()
            self.w_edge_576_gpu = cp.broadcast_to(masks["w_edge_unif_gpu"][None, :], (M, 576)).copy()
        else:
            from cupyx.scipy.ndimage import map_coordinates

            grid = np.linspace(-1.5, 1.5, 25)
            xx, yy = np.meshgrid(grid, grid)
            col = center[:, 0, None, None] + half_wh[:, 0, None, None] * xx
            row = center[:, 1, None, None] + half_wh[:, 1, None, None] * yy
            coords = cp.asarray(np.stack((row, col)).astype(np.float32))
            attn_xp = cp.asarray(np.asarray(attention_map, dtype=np.float32))
            raw_w = cp.maximum(0.0, map_coordinates(attn_xp, coords, order=1, mode="nearest"))
            focus_zone = cp.asarray(masks["focus_zone_np"])
            z_max = cp.maximum(raw_w[:, focus_zone].max(axis=1), 1e-6)
            norm_w = raw_w / z_max[:, None, None]
            pruned_w = cp.where(norm_w >= float(attn_threshold), norm_w, 0.0).astype(cp.float32)

            core_mask = cp.asarray(masks["core_np"])
            core_w = pruned_w[:, core_mask]
            core_cnt = (core_w > 0).sum(axis=1)
            core_sum = core_w.sum(axis=1)
            n_core = core_w.shape[1]
            core_ok = (core_cnt >= 4) & (core_sum >= 1e-6)
            w_core_compact = cp.where(
                core_ok[:, None],
                core_w / cp.maximum(core_sum, 1e-6)[:, None],
                cp.full_like(core_w, 1.0 / max(n_core, 1)),
            ).astype(cp.float32)

            stagger = 0.25 * (
                pruned_w[:, :-1, :-1] + pruned_w[:, 1:, :-1] +
                pruned_w[:, :-1, 1:] + pruned_w[:, 1:, 1:]
            )
            edge_mask = cp.asarray(masks["edge_band_np"])
            edge_w = stagger[:, edge_mask]
            edge_cnt = (edge_w > 0).sum(axis=1)
            edge_sum = edge_w.sum(axis=1)
            n_edge = edge_w.shape[1]
            edge_ok = (edge_cnt >= 4) & (edge_sum >= 1e-6)
            w_edge_compact = cp.where(
                edge_ok[:, None],
                edge_w / cp.maximum(edge_sum, 1e-6)[:, None],
                cp.full_like(edge_w, 1.0 / max(n_edge, 1)),
            ).astype(cp.float32)

            self.w_core_625_gpu = cp.zeros((M, 625), dtype=cp.float32)
            self.w_core_625_gpu[:, masks["core_flat_idx_gpu"]] = w_core_compact
            self.w_edge_576_gpu = cp.zeros((M, 576), dtype=cp.float32)
            self.w_edge_576_gpu[:, masks["edge_flat_idx_gpu"]] = w_edge_compact

    def score(self, plane, members):
        if not self.use_fast_cuda:
            return self._fallback.score(plane, members)
        m_arr = cp.asarray(np.asarray(members, dtype=np.int32))
        p_ids = cp.zeros(len(m_arr), dtype=cp.int32)
        planes_b = cp.ascontiguousarray(plane[None, :, :], dtype=cp.float32)
        return self.score_batch(planes_b, p_ids, m_arr)

    def score_batch(self, planes_bhw: cp.ndarray, plane_ids_gpu: cp.ndarray, member_ids_gpu: cp.ndarray) -> cp.ndarray:
        P = int(plane_ids_gpu.size)
        if P == 0:
            return cp.empty(0, dtype=cp.float32)
        B, H, W = planes_bhw.shape
        out = cp.empty(P, dtype=cp.float32)
        m = self._masks
        self._kernel(
            (P,), (256,),
            (
                planes_bhw, np.int32(H), np.int32(W),
                plane_ids_gpu, member_ids_gpu, np.int32(P),
                self.roi_params_gpu,
                self.w_core_625_gpu, self.w_edge_576_gpu,
                m["bg_idx_gpu"], np.int32(m["n_bg"]),
                m["w_in_gpu"], m["w_out_gpu"], m["w_oe_gpu"],
                out,
            ),
        )
        return out


def scan_curves_fast(recon, scorer, requests, direction, check_stop, flow_recon=None):
    """Batched GPU propagation + fused CUDA FocusScorer with ONE single D2H sync per scan."""
    depths = sorted(requests)
    if not depths:
        return
    if not getattr(scorer, "use_fast_cuda", False):
        # Fallback to original behavior
        data = recon.propagate_layers_device((direction * z for z in depths), batch_size=4)
        flow = (flow_recon.propagate_layers_device((direction * z for z in depths), batch_size=2)
                if flow_recon is not None else None)
        for z, plane in zip(depths, data, strict=True):
            check_stop()
            members = np.asarray(requests[z], dtype=np.intp)
            values = scorer.score(plane, members)
            if flow is not None:
                values = scorer.xp.maximum(0.0, values - 0.5 * scorer.score(next(flow), members))
            yield z, members, values.get() if recon.use_gpu else values
        return

    # Pre-pack member lists on CPU once
    members_per_z = [np.asarray(requests[z], dtype=np.int32) for z in depths]
    signed_depths = [direction * z for z in depths]

    batch_sz = 24
    flow_iter = (
        fast_propagate_intensity_batches(flow_recon, signed_depths, batch_size=batch_sz)
        if flow_recon is not None else None
    )

    gpu_chunks: list[cp.ndarray] = []
    chunk_meta: list[list[tuple[float, np.ndarray, int, int]]] = []

    idx_offset = 0
    for batch_depths, planes_bhw in fast_propagate_intensity_batches(recon, signed_depths, batch_size=batch_sz):
        check_stop()
        B = len(batch_depths)

        # Build flat (plane_id, member_id) arrays for this batch
        p_id_parts = []
        m_id_parts = []
        local_spans = []
        cursor = 0
        for b in range(B):
            m_arr = members_per_z[idx_offset + b]
            cnt = len(m_arr)
            p_id_parts.append(np.full(cnt, b, dtype=np.int32))
            m_id_parts.append(m_arr)
            local_spans.append((depths[idx_offset + b], m_arr.astype(np.intp, copy=False), cursor, cursor + cnt))
            cursor += cnt

        p_ids_gpu = cp.asarray(np.concatenate(p_id_parts))
        m_ids_gpu = cp.asarray(np.concatenate(m_id_parts))
        scores_gpu = scorer.score_batch(planes_bhw, p_ids_gpu, m_ids_gpu)
        del planes_bhw

        if flow_iter is not None:
            _f_depths, flow_bhw = next(flow_iter)
            flow_scores = scorer.score_batch(flow_bhw, p_ids_gpu, m_ids_gpu)
            del flow_bhw
            scores_gpu = cp.maximum(0.0, scores_gpu - 0.5 * flow_scores)

        gpu_chunks.append(scores_gpu)
        chunk_meta.append(local_spans)
        idx_offset += B

    # ONE single D2H transfer for the entire coarse or fine scan!
    if gpu_chunks:
        all_scores_host = cp.concatenate(gpu_chunks).get()
    else:
        all_scores_host = np.empty(0, dtype=np.float32)

    base = 0
    for local_spans in chunk_meta:
        batch_total = 0
        for z, members_intp, s, e in local_spans:
            yield z, members_intp, all_scores_host[base + s : base + e]
            batch_total = e
        base += batch_total


def measure_at_focus_fast(recon, boxes, results, pitch, direction, check_stop):
    """GPU tight-ROI crop + 32-thread OpenMP C++ contour sizing for `measure_at_focus`."""
    contours = [None] * len(boxes)
    by_depth = defaultdict(list)
    for index, result in enumerate(results):
        if result.depth is not None:
            by_depth[direction * result.depth].append(index)
    depths = sorted(by_depth)
    if not depths:
        return contours

    height, width = recon.original_shape

    # Pass 1: fused batch propagation + ONE single D2H transfer for all tight ROIs in frame!
    pass1_meta = []  # (particle_idx, x, y, span, radius, z)
    pass1_gpu_flats = []
    pass1_shapes = []  # (ph, pw, cx, cy, left, top, span)

    for batch_depths, planes_bhw in fast_propagate_intensity_batches(recon, depths, batch_size=16):
        check_stop()
        for b, z in enumerate(batch_depths):
            plane = planes_bhw[b]
            for i in by_depth[float(z)]:
                x0, y0, x1, y1 = boxes[i]
                x, y = np.rint(((x0 + x1) / 2, (y0 + y1) / 2)).astype(int)
                span = float(max(x1 - x0, y1 - y0))
                radius = max(24, ceil(1.6 * span))
                left, top = max(0, int(x) - radius), max(0, int(y) - radius)
                right, bottom = min(width, int(x) + radius), min(height, int(y) + radius)
                ph, pw = bottom - top, right - left
                if recon.use_gpu:
                    pass1_gpu_flats.append(cp.ascontiguousarray(plane[top:bottom, left:right], dtype=cp.float32).ravel())
                else:
                    pass1_gpu_flats.append(np.ascontiguousarray(plane[top:bottom, left:right], dtype=np.float32).ravel())
                pass1_meta.append((i, int(x), int(y), span, radius, float(z)))
                pass1_shapes.append((ph, pw, int(x) - left, int(y) - top, left, top, span))

    # Single bulk D2H transfer for Pass 1!
    if recon.use_gpu:
        flat_host_1 = cp.concatenate(pass1_gpu_flats).get()
    else:
        flat_host_1 = np.concatenate(pass1_gpu_flats)
    del pass1_gpu_flats

    pass1_items = []
    cur = 0
    for ph, pw, cx, cy, left, top, span in pass1_shapes:
        n_el = ph * pw
        patch_view = flat_host_1[cur : cur + n_el].reshape(ph, pw)
        pass1_items.append((patch_view, cx, cy, left, top, span))
        cur += n_el

    # Run all Pass 1 particles in parallel across 32 OpenMP threads!
    pass1_res = core_cpp.batch_contour_metrics_varpatches(
        pass1_items, (height, width), pitch, adaptive=True, include_bbox=True
    )

    # Collect only particles that need r2 retry
    retry_by_depth = defaultdict(list)
    for (i, x, y, span, radius, z), res in zip(pass1_meta, pass1_res, strict=True):
        contours[i] = res
        if (res is None or res["longest_diameter_um"] / pitch > 0.38 * (2 * radius)) and radius < 256:
            r2 = min(256, max(radius * 2, 160))
            retry_by_depth[z].append((i, x, y, span, r2))

    if retry_by_depth:
        retry_depths = sorted(retry_by_depth)
        pass2_indices = []
        pass2_gpu_flats = []
        pass2_shapes = []
        for batch_depths, planes_bhw in fast_propagate_intensity_batches(recon, retry_depths, batch_size=16):
            check_stop()
            for b, z in enumerate(batch_depths):
                plane = planes_bhw[b]
                for i, x, y, span, r2 in retry_by_depth[float(z)]:
                    left2, top2 = max(0, x - r2), max(0, y - r2)
                    right2, bottom2 = min(width, x + r2), min(height, y + r2)
                    ph, pw = bottom2 - top2, right2 - left2
                    if recon.use_gpu:
                        pass2_gpu_flats.append(cp.ascontiguousarray(plane[top2:bottom2, left2:right2], dtype=cp.float32).ravel())
                    else:
                        pass2_gpu_flats.append(np.ascontiguousarray(plane[top2:bottom2, left2:right2], dtype=np.float32).ravel())
                    pass2_indices.append(i)
                    pass2_shapes.append((ph, pw, x - left2, y - top2, left2, top2, max(span, r2 * 0.5)))

        if recon.use_gpu:
            flat_host_2 = cp.concatenate(pass2_gpu_flats).get()
        else:
            flat_host_2 = np.concatenate(pass2_gpu_flats)
        del pass2_gpu_flats

        pass2_items = []
        cur = 0
        for ph, pw, cx, cy, left2, top2, span2 in pass2_shapes:
            n_el = ph * pw
            pass2_items.append((flat_host_2[cur : cur + n_el].reshape(ph, pw), cx, cy, left2, top2, span2))
            cur += n_el

        pass2_res = core_cpp.batch_contour_metrics_varpatches(
            pass2_items, (height, width), pitch, adaptive=True, include_bbox=True
        )
        for i, res2 in zip(pass2_indices, pass2_res, strict=True):
            if res2 is not None:
                contours[i] = res2

    return contours


def compose_focus_fast(reconstructor, records, direction, check_stop, *, unified_depth=None, feather=False):
    """GPU-resident ALL_FOCUS compositing (eliminates 4,200+ per-ROI CuPy .get() stalls)."""
    from hybrid_all_focus import clipped_box

    finite = [
        i for i, row in enumerate(records)
        if row["reconstruction_z_mm"] is not None and isfinite(row["reconstruction_z_mm"])
    ]
    depths = [direction * float(records[i]["reconstruction_z_mm"]) for i in finite]
    median = float(np.median(depths)) if depths else None
    if unified_depth is not None:
        check_stop()
        z = direction * unified_depth
        return reconstructor.propagate(z), z, 1
    base = median if median is not None else 0.0
    check_stop()

    if not reconstructor.use_gpu:
        orig_compose = getattr(compose_focus_fast, "_orig_compose_focus", None)
        if orig_compose is not None and orig_compose is not compose_focus_fast:
            return orig_compose(reconstructor, records, direction, check_stop, unified_depth=unified_depth, feather=feather)
        raise RuntimeError("compose_focus_fast CPU fallback unavailable: original compose_focus reference not captured.")

    _, median_bhw = next(fast_propagate_intensity_batches(reconstructor, [base], batch_size=1))
    median_plane_gpu = median_bhw[0]
    canvas_gpu = median_plane_gpu.copy()
    height, width = canvas_gpu.shape
    owner_gpu = cp.full((height, width), len(records), dtype=cp.int32)
    priority = {i: order for order, i in enumerate(sorted(finite, key=lambda i: (-records[i]["confidence"], i)))}

    per_depth = defaultdict(list)
    for i, depth in zip(finite, depths, strict=True):
        per_depth[depth].append(i)

    for i in per_depth.get(base, ()):
        left, top, right, bottom = clipped_box(records[i], (height, width))
        if left < right and top < bottom:
            roi = (slice(top, bottom), slice(left, right))
            cp.minimum(owner_gpu[roi], priority[i], out=owner_gpu[roi])

    layers = sorted(per_depth.keys() - {base})
    for batch_depths, planes_bhw in fast_propagate_intensity_batches(reconstructor, layers, batch_size=16):
        check_stop()
        for b, depth in enumerate(batch_depths):
            plane = planes_bhw[b]
            for i in per_depth[float(depth)]:
                left, top, right, bottom = clipped_box(records[i], (height, width))
                if left >= right or top >= bottom:
                    continue
                roi = (slice(top, bottom), slice(left, right))
                pixels = plane[roi]
                prio = priority[i]
                chosen = owner_gpu[roi] > prio
                if feather:
                    h_px, w_px = pixels.shape
                    rows = cp.arange(h_px, dtype=cp.float32)[:, None]
                    cols = cp.arange(w_px, dtype=cp.float32)[None, :]
                    ramp = float(max(1.0, min(5.0, min(h_px, w_px) / 4.0)))
                    alpha = cp.minimum(
                        1.0,
                        cp.minimum(cp.minimum(rows + 1.0, h_px - rows), cp.minimum(cols + 1.0, w_px - cols)) / ramp,
                    )
                    pixels = alpha * pixels + (1.0 - alpha) * median_plane_gpu[roi]
                canvas_gpu[roi] = cp.where(chosen, pixels, canvas_gpu[roi])
                owner_gpu[roi] = cp.where(chosen, prio, owner_gpu[roi])

    # ONE single D2H transfer for the final composited canvas!
    return canvas_gpu.get(), median, len(per_depth)
