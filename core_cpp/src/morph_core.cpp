#include "contour_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace holo {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

double median_vec(std::vector<float>& buf) {
    const size_t n = buf.size();
    if (n == 0) return 0.0;
    const size_t mid = n / 2;
    std::nth_element(buf.begin(), buf.begin() + mid, buf.end());
    if (n & 1U) return static_cast<double>(buf[mid]);
    const float hi = buf[mid];
    const float lo = *std::max_element(buf.begin(), buf.begin() + mid);
    return 0.5 * (static_cast<double>(lo) + static_cast<double>(hi));
}

double percentile_vec(std::vector<float>& buf, double q) {
    const size_t n = buf.size();
    if (n == 0) return 0.0;
    if (n == 1) return static_cast<double>(buf[0]);
    const double pos = (q / 100.0) * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    std::nth_element(buf.begin(), buf.begin() + lo, buf.end());
    const double vlo = static_cast<double>(buf[lo]);
    if (lo == hi) return vlo;
    const double vhi = static_cast<double>(*std::min_element(buf.begin() + lo + 1, buf.end()));
    return vlo + (pos - static_cast<double>(lo)) * (vhi - vlo);
}

bool solve_3x3(const double A[3][3], const double b[3], double x[3]) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = A[i][j];
        M[i][3] = b[i];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::fabs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(M[r][col]) > best) {
                best = std::fabs(M[r][col]);
                piv = r;
            }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int j = col; j < 4; ++j) std::swap(M[col][j], M[piv][j]);
        }
        const double inv = 1.0 / M[col][col];
        for (int j = col; j < 4; ++j) M[col][j] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            for (int j = col; j < 4; ++j) M[r][j] -= f * M[col][j];
        }
    }
    x[0] = M[0][3];
    x[1] = M[1][3];
    x[2] = M[2][3];
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

void fit_2d_bg_plane(
    const float* patch, const uint8_t* exc_mask, int ph, int pw, std::vector<float>& out_plane
) {
    const size_t sz = static_cast<size_t>(ph) * pw;
    out_plane.resize(sz);
    std::vector<float> vals;
    vals.reserve(sz);
    for (size_t i = 0; i < sz; ++i) {
        if (!exc_mask[i]) vals.push_back(patch[i]);
    }
    if (vals.size() < 24) {
        std::vector<float> allv(patch, patch + sz);
        const float fill = static_cast<float>(std::max(percentile_vec(allv, 80.0), 0.20));
        std::fill(out_plane.begin(), out_plane.end(), fill);
        return;
    }
    std::vector<float> vcopy = vals;
    const double thr_lo = percentile_vec(vcopy, 45.0);
    const double thr_hi = percentile_vec(vcopy, 92.0);

    std::vector<int> ys, xs;
    ys.reserve(vals.size());
    xs.reserve(vals.size());
    for (int r = 0; r < ph; ++r) {
        for (int c = 0; c < pw; ++c) {
            const size_t idx = static_cast<size_t>(r) * pw + c;
            if (!exc_mask[idx] && patch[idx] >= thr_lo && patch[idx] <= thr_hi) {
                ys.push_back(r);
                xs.push_back(c);
            }
        }
    }
    if (ys.size() < 24) {
        ys.clear();
        xs.clear();
        for (int r = 0; r < ph; ++r) {
            for (int c = 0; c < pw; ++c) {
                if (!exc_mask[static_cast<size_t>(r) * pw + c]) {
                    ys.push_back(r);
                    xs.push_back(c);
                }
            }
        }
    }

    const size_t m_raw = ys.size();
    std::vector<double> xc, yc, z;
    const double half_w = pw * 0.5;
    const double half_h = ph * 0.5;
    if (m_raw > 1200) {
        xc.resize(1200);
        yc.resize(1200);
        z.resize(1200);
        for (int k = 0; k < 1200; ++k) {
            const size_t idx = static_cast<size_t>(static_cast<double>(k) * (m_raw - 1) / 1199.0);
            xc[k] = static_cast<double>(xs[idx]) - half_w;
            yc[k] = static_cast<double>(ys[idx]) - half_h;
            z[k] = static_cast<double>(patch[static_cast<size_t>(ys[idx]) * pw + xs[idx]]);
        }
    } else {
        xc.resize(m_raw);
        yc.resize(m_raw);
        z.resize(m_raw);
        for (size_t k = 0; k < m_raw; ++k) {
            xc[k] = static_cast<double>(xs[k]) - half_w;
            yc[k] = static_cast<double>(ys[k]) - half_h;
            z[k] = static_cast<double>(patch[static_cast<size_t>(ys[k]) * pw + xs[k]]);
        }
    }

    auto fit_subset = [&](const std::vector<uint8_t>* mask_keep, double coef[3]) -> bool {
        double ATA[3][3] = {{0}};
        double ATb[3] = {0};
        const size_t n = z.size();
        for (size_t k = 0; k < n; ++k) {
            if (mask_keep && !(*mask_keep)[k]) continue;
            const double a0 = xc[k], a1 = yc[k], a2 = 1.0, zv = z[k];
            ATA[0][0] += a0 * a0; ATA[0][1] += a0 * a1; ATA[0][2] += a0;
            ATA[1][1] += a1 * a1; ATA[1][2] += a1;
            ATA[2][2] += 1.0;
            ATb[0] += a0 * zv; ATb[1] += a1 * zv; ATb[2] += zv;
        }
        ATA[1][0] = ATA[0][1];
        ATA[2][0] = ATA[0][2];
        ATA[2][1] = ATA[1][2];
        return solve_3x3(ATA, ATb, coef);
    };

    double coef[3] = {0, 0, 0};
    if (!fit_subset(nullptr, coef)) {
        std::vector<float> zv(z.begin(), z.end());
        const float fill = static_cast<float>(std::max(median_vec(zv), 0.20));
        std::fill(out_plane.begin(), out_plane.end(), fill);
        return;
    }

    std::vector<float> resid(z.size());
    for (size_t k = 0; k < z.size(); ++k) {
        resid[k] = static_cast<float>(std::fabs(z[k] - (coef[0] * xc[k] + coef[1] * yc[k] + coef[2])));
    }
    std::vector<float> rcopy = resid;
    const double mad = median_vec(rcopy) + 1e-4;
    std::vector<uint8_t> keep(z.size(), 0);
    int n_keep = 0;
    for (size_t k = 0; k < z.size(); ++k) {
        if (resid[k] <= 2.5 * mad) {
            keep[k] = 1;
            ++n_keep;
        }
    }
    if (n_keep >= 20) {
        double coef2[3];
        if (fit_subset(&keep, coef2)) {
            coef[0] = coef2[0]; coef[1] = coef2[1]; coef[2] = coef2[2];
        }
    }
    std::vector<float> zv(z.begin(), z.end());
    const double med_v = median_vec(zv);
    const float lo_c = static_cast<float>(std::max(0.20, 0.65 * med_v));
    const float hi_c = static_cast<float>(std::min(2.50, 1.40 * med_v));
    for (int r = 0; r < ph; ++r) {
        const double dy = static_cast<double>(r) - half_h;
        float* row = out_plane.data() + static_cast<size_t>(r) * pw;
        for (int c = 0; c < pw; ++c) {
            const double v = coef[0] * (static_cast<double>(c) - half_w) + coef[1] * dy + coef[2];
            row[c] = clamp_f(static_cast<float>(v), lo_c, hi_c);
        }
    }
}

std::pair<int, int> snap_dark_seed(
    const float* abs_map, const float* attn_patch, int ph, int pw, int pcx, int pcy, double pred_d_px,
    double max_r_snap = -1.0
) {
    double r_snap = std::max(3.5, std::min(std::min(ph, pw) * 0.32, 0.48 * std::max(pred_d_px, 5.0)));
    double sig = std::max(3.0, 0.40 * std::max(pred_d_px, 5.0));
    if (max_r_snap >= 0.0) {
        r_snap = std::min(r_snap, max_r_snap);
        if (r_snap <= 0.5) {
            return {clamp_i(pcx, 0, pw - 1), clamp_i(pcy, 0, ph - 1)};
        }
        sig = std::max(2.0, std::min(sig, std::max(2.0, 0.85 * r_snap)));
    }
    const double r2_max = r_snap * r_snap;
    const double inv_2sig2 = -0.5 / (sig * sig);
    double best = -1.0;
    int bsx = clamp_i(pcx, 0, pw - 1);
    int bsy = clamp_i(pcy, 0, ph - 1);
    const int r0 = std::max(0, pcy - static_cast<int>(std::ceil(r_snap)));
    const int r1 = std::min(ph - 1, pcy + static_cast<int>(std::ceil(r_snap)));
    const int c0 = std::max(0, pcx - static_cast<int>(std::ceil(r_snap)));
    const int c1 = std::min(pw - 1, pcx + static_cast<int>(std::ceil(r_snap)));
    for (int r = r0; r <= r1; ++r) {
        const double dy = static_cast<double>(r - pcy);
        const double dy2 = dy * dy;
        for (int c = c0; c <= c1; ++c) {
            const double dx = static_cast<double>(c - pcx);
            const double r2 = dx * dx + dy2;
            if (r2 > r2_max) continue;
            const size_t idx = static_cast<size_t>(r) * pw + c;
            const double av = abs_map[idx] > 0.0f ? static_cast<double>(abs_map[idx]) : 0.0;
            const double aw = attn_patch ? (0.35 + 0.65 * clamp_d(attn_patch[idx], 0.0, 1.0)) : 1.0;
            const double sc = av * std::exp(r2 * inv_2sig2) * aw;
            if (sc > best) {
                best = sc;
                bsx = c;
                bsy = r;
            }
        }
    }
    return {bsx, bsy};
}

bool has_interior_valley_cpp(
    const float* abs_sm, int ph, int pw,
    int sx, int sy, int nsx, int nsy,
    double dist_snapped, double valley_ratio
) {
    const int n_pts = std::max(7, static_cast<int>(std::nearbyint(dist_snapped)));
    const int i0 = std::max(1, static_cast<int>(std::floor(0.20 * static_cast<double>(n_pts - 1))));
    const int i1 = std::min(n_pts - 1, static_cast<int>(std::ceil(0.80 * static_cast<double>(n_pts - 1))) + 1);
    if (i1 <= i0) return true;
    const double end_min = std::min(
        static_cast<double>(abs_sm[static_cast<size_t>(sy) * pw + sx]),
        static_cast<double>(abs_sm[static_cast<size_t>(nsy) * pw + nsx])
    );
    if (end_min <= 1e-6) return false;
    double v_min = std::numeric_limits<double>::infinity();
    const double inv_den = 1.0 / static_cast<double>(n_pts - 1);
    const double dx = static_cast<double>(nsx - sx);
    const double dy = static_cast<double>(nsy - sy);
    for (int k = i0; k < i1; ++k) {
        const double t = static_cast<double>(k) * inv_den;
        const int xk = clamp_i(static_cast<int>(std::nearbyint(static_cast<double>(sx) + t * dx)), 0, pw - 1);
        const int yk = clamp_i(static_cast<int>(std::nearbyint(static_cast<double>(sy) + t * dy)), 0, ph - 1);
        const double v = static_cast<double>(abs_sm[static_cast<size_t>(yk) * pw + xk]);
        if (v < v_min) v_min = v;
    }
    return v_min < valley_ratio * end_min;
}

// 4-connected exterior flood fill -> exact scipy.ndimage.binary_fill_holes
void binary_fill_holes_8to4(std::vector<uint8_t>& mask, int H, int W) {
    const size_t sz = static_cast<size_t>(H) * W;
    std::vector<uint8_t> ext(sz, 0);
    std::vector<int> q;
    q.reserve(sz / 2);
    auto push_if = [&](int r, int c) {
        const size_t idx = static_cast<size_t>(r) * W + c;
        if (!mask[idx] && !ext[idx]) {
            ext[idx] = 1;
            q.push_back(static_cast<int>(idx));
        }
    };
    for (int c = 0; c < W; ++c) { push_if(0, c); push_if(H - 1, c); }
    for (int r = 1; r < H - 1; ++r) { push_if(r, 0); push_if(r, W - 1); }
    size_t head = 0;
    while (head < q.size()) {
        const int cur = q[head++];
        const int r = cur / W;
        const int c = cur - r * W;
        if (r > 0) push_if(r - 1, c);
        if (r + 1 < H) push_if(r + 1, c);
        if (c > 0) push_if(r, c - 1);
        if (c + 1 < W) push_if(r, c + 1);
    }
    for (size_t i = 0; i < sz; ++i) {
        if (!ext[i]) mask[i] = 1;
    }
}

bool hysteresis_component(
    const float* abs_sm, int H, int W, int sx, int sy, float arm_thr,
    std::vector<uint8_t>& out_mask, int& out_area
) {
    const size_t sz = static_cast<size_t>(H) * W;
    out_mask.assign(sz, 0);
    out_area = 0;
    if (abs_sm[static_cast<size_t>(sy) * W + sx] < arm_thr) return false;
    std::vector<int> q;
    q.reserve(256);
    const int sidx = sy * W + sx;
    out_mask[sidx] = 1;
    q.push_back(sidx);
    size_t head = 0;
    while (head < q.size()) {
        const int cur = q[head++];
        const int r = cur / W;
        const int c = cur - r * W;
        for (int dr = -1; dr <= 1; ++dr) {
            const int nr = r + dr;
            if (nr < 0 || nr >= H) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                const int nc = c + dc;
                if (nc < 0 || nc >= W) continue;
                const int nidx = nr * W + nc;
                if (!out_mask[nidx] && abs_sm[nidx] >= arm_thr) {
                    out_mask[nidx] = 1;
                    q.push_back(nidx);
                }
            }
        }
    }
    binary_fill_holes_8to4(out_mask, H, W);
    int area = 0;
    for (uint8_t v : out_mask) area += v ? 1 : 0;
    out_area = area;
    return area >= 2;
}

bool touches_border(const std::vector<uint8_t>& m, int H, int W) {
    for (int c = 0; c < W; ++c) {
        if (m[c] || m[static_cast<size_t>(H - 1) * W + c]) return true;
    }
    for (int r = 0; r < H; ++r) {
        if (m[static_cast<size_t>(r) * W] || m[static_cast<size_t>(r) * W + (W - 1)]) return true;
    }
    return false;
}

void binary_erode_3x3(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int H, int W) {
    dst.assign(static_cast<size_t>(H) * W, 0);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            uint8_t ok = 1;
            for (int dr = -1; dr <= 1 && ok; ++dr) {
                const int nr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    const int nc = c + dc;
                    if (nr < 0 || nr >= H || nc < 0 || nc >= W) {
                        ok = 0;
                        break;
                    }
                    if (!src[static_cast<size_t>(nr) * W + nc]) {
                        ok = 0;
                        break;
                    }
                }
            }
            dst[static_cast<size_t>(r) * W + c] = ok;
        }
    }
}

void binary_dilate_3x3(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int H, int W, int iters = 1) {
    std::vector<uint8_t> cur = src;
    dst.assign(static_cast<size_t>(H) * W, 0);
    for (int it = 0; it < iters; ++it) {
        std::fill(dst.begin(), dst.end(), 0);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                if (!cur[static_cast<size_t>(r) * W + c]) continue;
                for (int dr = -1; dr <= 1; ++dr) {
                    const int nr = r + dr;
                    if (nr < 0 || nr >= H) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        const int nc = c + dc;
                        if (nc >= 0 && nc < W) dst[static_cast<size_t>(nr) * W + nc] = 1;
                    }
                }
            }
        }
        if (it + 1 < iters) cur.swap(dst);
    }
}

void binary_dilate_cross(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int H, int W, int iters = 2) {
    // Matches scipy.ndimage.binary_dilation default 4-connected structure
    std::vector<uint8_t> cur = src;
    dst.assign(static_cast<size_t>(H) * W, 0);
    for (int it = 0; it < iters; ++it) {
        std::fill(dst.begin(), dst.end(), 0);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const size_t idx = static_cast<size_t>(r) * W + c;
                if (!cur[idx]) continue;
                dst[idx] = 1;
                if (r > 0) dst[idx - W] = 1;
                if (r + 1 < H) dst[idx + W] = 1;
                if (c > 0) dst[idx - 1] = 1;
                if (c + 1 < W) dst[idx + 1] = 1;
            }
        }
        if (it + 1 < iters) cur.swap(dst);
    }
}

bool check_boundary_step_cpp(
    const std::vector<float>& i_flat, const std::vector<uint8_t>& mask_1x, int H, int W, bool focus_accepted
) {
    const size_t sz = static_cast<size_t>(H) * W;
    std::vector<uint8_t> eroded, dil2;
    binary_erode_3x3(mask_1x, eroded, H, W);
    binary_dilate_3x3(mask_1x, dil2, H, W, 2);

    std::vector<float> m_vals, rim_in_vals, rim_out_vals;
    m_vals.reserve(256);
    rim_in_vals.reserve(128);
    rim_out_vals.reserve(256);
    for (size_t i = 0; i < sz; ++i) {
        if (mask_1x[i]) {
            m_vals.push_back(i_flat[i]);
            if (!eroded[i]) rim_in_vals.push_back(i_flat[i]);
        } else if (dil2[i]) {
            rim_out_vals.push_back(i_flat[i]);
        }
    }
    if (m_vals.empty() || rim_out_vals.size() < 3) return false;
    if (rim_in_vals.empty()) rim_in_vals = m_vals;
    const double bg_med = median_vec(rim_out_vals);
    const double core_contrast = bg_med - median_vec(m_vals);
    const double edge_step = bg_med - median_vec(rim_in_vals);
    if (focus_accepted) return (core_contrast >= 0.08) && (edge_step >= 0.035);
    return (core_contrast >= 0.14) && (edge_step >= 0.065);
}

// Exact OpenCV INTER_CUBIC (Keys a=-0.75) 2x resize
inline void cubic_weights(double d, double w[4]) {
    const double A = -0.75;
    w[0] = ((A * (d + 1.0) - 5.0 * A) * (d + 1.0) + 8.0 * A) * (d + 1.0) - 4.0 * A;
    w[1] = ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0;
    const double d2 = 1.0 - d;
    w[2] = ((A + 2.0) * d2 - (A + 3.0)) * d2 * d2 + 1.0;
    w[3] = 1.0 - w[0] - w[1] - w[2];
}

void resize_2x_bicubic_cv(const float* src, int sh, int sw, std::vector<float>& dst) {
    const int dh = sh * 2;
    const int dw = sw * 2;
    std::vector<float> tmp(static_cast<size_t>(sh) * dw);
    // Horizontal pass
    for (int c = 0; c < dw; ++c) {
        const double fx = (static_cast<double>(c) + 0.5) * 0.5 - 0.5;
        const int ix = static_cast<int>(std::floor(fx));
        double wx[4];
        cubic_weights(fx - ix, wx);
        const int x0 = clamp_i(ix - 1, 0, sw - 1);
        const int x1 = clamp_i(ix, 0, sw - 1);
        const int x2 = clamp_i(ix + 1, 0, sw - 1);
        const int x3 = clamp_i(ix + 2, 0, sw - 1);
        for (int r = 0; r < sh; ++r) {
            const float* srow = src + static_cast<size_t>(r) * sw;
            tmp[static_cast<size_t>(r) * dw + c] = static_cast<float>(
                wx[0] * srow[x0] + wx[1] * srow[x1] + wx[2] * srow[x2] + wx[3] * srow[x3]
            );
        }
    }
    // Vertical pass
    dst.resize(static_cast<size_t>(dh) * dw);
    for (int r = 0; r < dh; ++r) {
        const double fy = (static_cast<double>(r) + 0.5) * 0.5 - 0.5;
        const int iy = static_cast<int>(std::floor(fy));
        double wy[4];
        cubic_weights(fy - iy, wy);
        const float* r0 = tmp.data() + static_cast<size_t>(clamp_i(iy - 1, 0, sh - 1)) * dw;
        const float* r1 = tmp.data() + static_cast<size_t>(clamp_i(iy, 0, sh - 1)) * dw;
        const float* r2 = tmp.data() + static_cast<size_t>(clamp_i(iy + 1, 0, sh - 1)) * dw;
        const float* r3 = tmp.data() + static_cast<size_t>(clamp_i(iy + 2, 0, sh - 1)) * dw;
        float* drow = dst.data() + static_cast<size_t>(r) * dw;
        for (int c = 0; c < dw; ++c) {
            drow[c] = static_cast<float>(wy[0] * r0[c] + wy[1] * r1[c] + wy[2] * r2[c] + wy[3] * r3[c]);
        }
    }
}

void gaussian_blur_3x3_045(std::vector<float>& img, int H, int W) {
    // Exact OpenCV getGaussianKernel(3, 0.45) with BORDER_REFLECT_101
    const double g0 = std::exp(-0.5 / (0.45 * 0.45));
    const double s = 1.0 + 2.0 * g0;
    const float k0 = static_cast<float>(g0 / s);
    const float k1 = static_cast<float>(1.0 / s);
    auto r101 = [](int i, int n) {
        if (n <= 1) return 0;
        if (i < 0) return -i;
        if (i >= n) return 2 * n - 2 - i;
        return i;
    };
    std::vector<float> tmp(static_cast<size_t>(H) * W);
    for (int r = 0; r < H; ++r) {
        const float* sr = img.data() + static_cast<size_t>(r) * W;
        float* dr = tmp.data() + static_cast<size_t>(r) * W;
        for (int c = 0; c < W; ++c) {
            dr[c] = k0 * sr[r101(c - 1, W)] + k1 * sr[c] + k0 * sr[r101(c + 1, W)];
        }
    }
    for (int r = 0; r < H; ++r) {
        const float* r0 = tmp.data() + static_cast<size_t>(r101(r - 1, H)) * W;
        const float* r1 = tmp.data() + static_cast<size_t>(r) * W;
        const float* r2 = tmp.data() + static_cast<size_t>(r101(r + 1, H)) * W;
        float* dr = img.data() + static_cast<size_t>(r) * W;
        for (int c = 0; c < W; ++c) {
            dr[c] = k0 * r0[c] + k1 * r1[c] + k0 * r2[c];
        }
    }
}

struct Pt2 { double x, y; };
inline double cross2(const Pt2& o, const Pt2& a, const Pt2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

// Exact match to morph_contour_sizing.py::_mask_to_contour_dict (36-angle convex hull Feret + 1/sf)
MorphResult mask_to_morph_result(
    const std::vector<uint8_t>& mask, int H, int W,
    int ox, int oy, int full_h, int full_w, double pitch,
    double sf, double sub_ox, double sub_oy, bool include_bbox
) {
    MorphResult out;
    int area_cnt = 0;
    int bx0 = W, bx1 = -1, by0 = H, by1 = -1;
    double sum_x = 0.0, sum_y = 0.0;
    for (int r = 0; r < H; ++r) {
        const uint8_t* row = mask.data() + static_cast<size_t>(r) * W;
        for (int c = 0; c < W; ++c) {
            if (row[c]) {
                ++area_cnt;
                sum_x += c;
                sum_y += r;
                if (c < bx0) bx0 = c;
                if (c > bx1) bx1 = c;
                if (r < by0) by0 = r;
                if (r > by1) by1 = r;
            }
        }
    }
    if (area_cnt < 1) return out;
    ++bx1;
    ++by1;

    const double lx0 = ox + sub_ox + bx0 / sf;
    const double ly0 = oy + sub_oy + by0 / sf;
    const double lx1 = ox + sub_ox + bx1 / sf;
    const double ly1 = oy + sub_oy + by1 / sf;
    if (lx0 < 0.0 || ly0 < 0.0 || lx1 > full_w || ly1 > full_h) return out;

    const double area_px = static_cast<double>(area_cnt) / (sf * sf);
    const double eq_px = 2.0 * std::sqrt(area_px / kPi);

    // Collect boundary foreground pixel centers inside tight bbox for exact convex hull
    const int bh = by1 - by0;
    const int bw = bx1 - bx0;
    std::vector<Pt2> pts;
    pts.reserve(static_cast<size_t>(bh + bw) * 4);
    for (int c = 0; c < bw; ++c) {
        for (int r = 0; r < bh; ++r) {
            if (!mask[static_cast<size_t>(by0 + r) * W + (bx0 + c)]) continue;
            // Only boundary pixels can lie on convex hull
            const bool interior = (r > 0 && r + 1 < bh && c > 0 && c + 1 < bw &&
                mask[static_cast<size_t>(by0 + r - 1) * W + (bx0 + c)] &&
                mask[static_cast<size_t>(by0 + r + 1) * W + (bx0 + c)] &&
                mask[static_cast<size_t>(by0 + r) * W + (bx0 + c - 1)] &&
                mask[static_cast<size_t>(by0 + r) * W + (bx0 + c + 1)]);
            if (!interior) {
                pts.push_back({static_cast<double>(c) / sf, static_cast<double>(r) / sf});
            }
        }
    }

    double f_long = eq_px, f_short = eq_px;
    if (pts.size() >= 2) {
        std::vector<Pt2> lower, upper;
        lower.reserve(pts.size());
        upper.reserve(pts.size());
        for (const auto& p : pts) {
            while (lower.size() >= 2 && cross2(lower[lower.size() - 2], lower.back(), p) <= 0.0) lower.pop_back();
            lower.push_back(p);
        }
        for (auto it = pts.rbegin(); it != pts.rend(); ++it) {
            while (upper.size() >= 2 && cross2(upper[upper.size() - 2], upper.back(), *it) <= 0.0) upper.pop_back();
            upper.push_back(*it);
        }
        std::vector<Pt2> hull;
        hull.reserve(lower.size() + upper.size());
        for (size_t i = 0; i + 1 < lower.size(); ++i) hull.push_back(lower[i]);
        for (size_t i = 0; i + 1 < upper.size(); ++i) hull.push_back(upper[i]);
        if (hull.size() >= 2) {
            double max_sp = 0.0;
            double min_sp = std::numeric_limits<double>::infinity();
            for (int a = 0; a < 36; ++a) {
                const double ang = static_cast<double>(a) * kPi / 36.0;
                const double ca = std::cos(ang), sa = std::sin(ang);
                double pmin = std::numeric_limits<double>::infinity();
                double pmax = -std::numeric_limits<double>::infinity();
                for (const auto& hp : hull) {
                    const double pr = hp.x * ca + hp.y * sa;
                    if (pr < pmin) pmin = pr;
                    if (pr > pmax) pmax = pr;
                }
                const double sp = (pmax - pmin) + 1.0 / sf;
                if (sp > max_sp) max_sp = sp;
                if (sp < min_sp) min_sp = sp;
            }
            f_long = max_sp;
            f_short = std::max(1.0 / sf, min_sp);
        }
    }

    out.valid = true;
    out.scale_factor = sf;
    out.centroid_x_px = ox + sub_ox + (sum_x / area_cnt) / sf + 0.5;
    out.centroid_row_px_from_top = oy + sub_oy + (sum_y / area_cnt) / sf + 0.5;
    out.apparent_area_px = area_px;
    out.apparent_area_um2 = area_px * pitch * pitch;
    out.apparent_equivalent_diameter_um = eq_px * pitch;
    out.longest_diameter_um = f_long * pitch;
    out.shortest_diameter_um = f_short * pitch;
    if (include_bbox) {
        out.contour_left_px = static_cast<int>(std::floor(lx0));
        out.contour_top_px = static_cast<int>(std::floor(ly0));
        out.contour_right_px = static_cast<int>(std::ceil(lx1));
        out.contour_bottom_px = static_cast<int>(std::ceil(ly1));
        out.mask_h = bh;
        out.mask_w = bw;
        out.mask.resize(static_cast<size_t>(bh) * bw);
        for (int r = 0; r < bh; ++r) {
            std::memcpy(
                out.mask.data() + static_cast<size_t>(r) * bw,
                mask.data() + static_cast<size_t>(by0 + r) * W + bx0,
                static_cast<size_t>(bw)
            );
        }
    }
    return out;
}

}  // namespace

MorphResult segment_particle_complex_morph_cpp(
    const float* re_crop,
    const float* im_crop,
    const float* attn_crop,
    int crop_h, int crop_w,
    int crop_x0, int crop_y0,
    int full_h, int full_w,
    double x_full, double y_full,
    double pred_d_px,
    double pitch,
    const double* coplanar_xy, int n_coplanar, int cop_stride,
    bool include_bbox,
    bool focus_accepted,
    double review_trigger_um,
    bool enable_ws_guard,
    double valley_ratio
) {
    MorphResult empty_res;
    const int cx_full = static_cast<int>(std::nearbyint(x_full));
    const int cy_full = static_cast<int>(std::nearbyint(y_full));
    const double dp = std::max(3.5, pred_d_px);
    const int rad = std::max(24, std::min(192, static_cast<int>(std::ceil(std::max(2.0 * dp + 8.0, 1.5 * dp + 14.0)))));

    // Exact global bounds matching `_crop_with_bounds(full, cx_full, cy_full, rad)`
    const int ox = std::max(0, cx_full - rad);
    const int oy = std::max(0, cy_full - rad);
    const int right = std::min(full_w, cx_full + rad);
    const int bot = std::min(full_h, cy_full + rad);
    const int pw = right - ox;
    const int ph = bot - oy;
    const int pcx = cx_full - ox;
    const int pcy = cy_full - oy;
    if (std::min(ph, pw) < 7 || pcx < 0 || pcx >= pw || pcy < 0 || pcy >= ph) return empty_res;

    // Extract [oy-crop_y0 : bot-crop_y0, ox-crop_x0 : right-crop_x0]
    const int ly0 = oy - crop_y0;
    const int lx0 = ox - crop_x0;
    if (ly0 < 0 || lx0 < 0 || ly0 + ph > crop_h || lx0 + pw > crop_w) {
        empty_res.needs_python_fallback = true;
        return empty_res;
    }

    const size_t sz = static_cast<size_t>(ph) * pw;
    std::vector<float> re_p(sz), im_p(sz), int_p(sz), att_p(sz);
    for (int r = 0; r < ph; ++r) {
        const size_t s_off = static_cast<size_t>(ly0 + r) * crop_w + lx0;
        const size_t d_off = static_cast<size_t>(r) * pw;
        for (int c = 0; c < pw; ++c) {
            const float rv = re_crop[s_off + c];
            const float iv = im_crop[s_off + c];
            re_p[d_off + c] = rv;
            im_p[d_off + c] = iv;
            int_p[d_off + c] = rv * rv + iv * iv;
            att_p[d_off + c] = attn_crop[s_off + c];
        }
    }

    const double r_exc = std::max(6.0, std::min(std::min(ph, pw) * 0.32, 0.95 * dp));
    const double r_exc2 = r_exc * r_exc;
    std::vector<uint8_t> exc_mask(sz, 0);
    for (int r = 0; r < ph; ++r) {
        const double dy = static_cast<double>(r - pcy);
        for (int c = 0; c < pw; ++c) {
            const double dx = static_cast<double>(c - pcx);
            if (dx * dx + dy * dy <= r_exc2) exc_mask[static_cast<size_t>(r) * pw + c] = 1;
        }
    }

    std::vector<float> bg_re, bg_int;
    fit_2d_bg_plane(re_p.data(), exc_mask.data(), ph, pw, bg_re);
    fit_2d_bg_plane(int_p.data(), exc_mask.data(), ph, pw, bg_int);

    std::vector<float> abs_raw(sz), i_flat(sz);
    for (size_t i = 0; i < sz; ++i) {
        const float re_drop = clamp_f((bg_re[i] - re_p[i]) / std::max(bg_re[i], 0.25f), -0.5f, 1.5f);
        abs_raw[i] = std::max(re_drop, 0.0f) / (1.0f + 1.8f * std::fabs(im_p[i]));
        i_flat[i] = clamp_f(int_p[i] / std::max(bg_int[i], 0.20f), 0.0f, 2.5f);
    }

    const double sigma = clamp_d(dp * 0.032, 0.35, 0.95);
    std::vector<float> abs_sm(sz);
    gaussian_filter_reflect_f32_pub(abs_raw.data(), abs_sm.data(), ph, pw, sigma);

    auto [sx, sy] = snap_dark_seed(abs_sm.data(), att_p.data(), ph, pw, pcx, pcy, dp);
    float core_peak = -1e9f;
    for (int r = std::max(0, sy - 1); r < std::min(ph, sy + 2); ++r) {
        for (int c = std::max(0, sx - 1); c < std::min(pw, sx + 2); ++c) {
            const float v = abs_sm[static_cast<size_t>(r) * pw + c];
            if (v > core_peak) core_peak = v;
        }
    }
    if (core_peak < 0.055f) return empty_res;

    const double d_max_px = clamp_d(dp >= 25.0 ? (2.45 * dp + 3.5) : std::max(2.1 * dp + 3.0, 14.0), 14.0, 240.0);
    const double area_max = kPi * (0.5 * d_max_px) * (0.5 * d_max_px);

    std::vector<uint8_t> best_mask, cand_mask;
    int best_area = 0;
    const double dcs[5] = {0.0, 0.08, 0.16, 0.24, 0.32};
    for (double dc : dcs) {
        const float af = static_cast<float>(std::min(0.74, 0.34 + dc * 0.95));
        int cand_area = 0;
        if (!hysteresis_component(abs_sm.data(), ph, pw, sx, sy, af * core_peak, cand_mask, cand_area)) continue;
        if (!touches_border(cand_mask, ph, pw) && static_cast<double>(cand_area) <= area_max) {
            best_mask.swap(cand_mask);
            best_area = cand_area;
            break;
        }
        if (best_area == 0 || cand_area < best_area) {
            best_mask.swap(cand_mask);
            best_area = cand_area;
        }
    }
    if (best_area == 0) return empty_res;

    // Dark-neck breaker
    if (touches_border(best_mask, ph, pw) || static_cast<double>(best_area) > area_max) {
        int hi_area = 0;
        if (hysteresis_component(abs_sm.data(), ph, pw, sx, sy, 0.52f * core_peak, cand_mask, hi_area) &&
            hi_area < best_area) {
            best_mask.swap(cand_mask);
            best_area = hi_area;
        }
        if (touches_border(best_mask, ph, pw) || static_cast<double>(best_area) > area_max) {
            std::vector<uint8_t> eroded;
            binary_erode_3x3(best_mask, eroded, ph, pw);
            if (eroded[static_cast<size_t>(sy) * pw + sx]) {
                // 8-connected component of eroded containing (sx, sy)
                std::vector<uint8_t> core_e(sz, 0);
                std::vector<int> q;
                const int sidx = sy * pw + sx;
                core_e[sidx] = 1;
                q.push_back(sidx);
                for (size_t head = 0; head < q.size(); ++head) {
                    const int cur = q[head];
                    const int r = cur / pw, c = cur - r * pw;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int nr = r + dr;
                        if (nr < 0 || nr >= ph) continue;
                        for (int dc = -1; dc <= 1; ++dc) {
                            const int nc = c + dc;
                            if (nc < 0 || nc >= pw) continue;
                            const int nidx = nr * pw + nc;
                            if (eroded[nidx] && !core_e[nidx]) {
                                core_e[nidx] = 1;
                                q.push_back(nidx);
                            }
                        }
                    }
                }
                std::vector<uint8_t> regrown;
                binary_dilate_3x3(core_e, regrown, ph, pw, 1);
                for (size_t i = 0; i < sz; ++i) regrown[i] &= best_mask[i];
                binary_fill_holes_8to4(regrown, ph, pw);
                int r_area = 0;
                for (uint8_t v : regrown) r_area += v ? 1 : 0;
                if (r_area >= 2 && r_area < best_area) {
                    best_mask.swap(regrown);
                    best_area = r_area;
                }
            }
        }
    }

    if (touches_border(best_mask, ph, pw) && static_cast<double>(best_area) > 1.15 * area_max) return empty_res;
    if (static_cast<double>(best_area) > 1.35 * area_max) return empty_res;

    // Coplanar watershed trigger check with ALGO-007 D1-D4 4-layer guard in C++17/OpenMP.
    // Only genuine touching-particle splits passing all 4 gates delegate to Python cv2.watershed.
    int ws_blocked_d1 = 0;
    int ws_blocked_d3 = 0;
    int ws_blocked_d4 = 0;
    if (n_coplanar > 0 && coplanar_xy != nullptr && (cop_stride == 2 || cop_stride == 3)) {
        std::vector<uint8_t> mask_near;
        if (enable_ws_guard) {
            binary_dilate_cross(best_mask, mask_near, ph, pw, 3);
        }
        for (int j = 0; j < n_coplanar; ++j) {
            const double nx = coplanar_xy[static_cast<size_t>(cop_stride) * j];
            const double ny = coplanar_xy[static_cast<size_t>(cop_stride) * j + 1];
            const double ndp_in = (cop_stride >= 3)
                ? coplanar_xy[static_cast<size_t>(cop_stride) * j + 2]
                : std::min(dp * 0.5, 16.0);
            const int lx = static_cast<int>(std::nearbyint(nx)) - ox;
            const int ly = static_cast<int>(std::nearbyint(ny)) - oy;
            if (lx < 0 || lx >= pw || ly < 0 || ly >= ph) continue;
            const double dist_orig = std::hypot(static_cast<double>(lx - sx), static_cast<double>(ly - sy));
            if (dist_orig < 4.0) continue;

            if (enable_ws_guard) {
                // Gate D1: True adhesion pre-gate (neighbor origin in best_mask + 3 px cross dilation)
                if (!mask_near[static_cast<size_t>(ly) * pw + lx]) {
                    ++ws_blocked_d1;
                    continue;
                }
                // Gate D2: Strictly bounded snap radius
                const double ndp_eff = std::max(ndp_in, 4.0);
                const double r_snap_n = std::min({0.35 * dist_orig, 0.45 * ndp_eff, 12.0});
                auto [nsx, nsy] = snap_dark_seed(abs_sm.data(), nullptr, ph, pw, lx, ly, ndp_eff, r_snap_n);
                if (!best_mask[static_cast<size_t>(nsy) * pw + nsx]) continue;
                const double dist_snapped_self = std::hypot(static_cast<double>(nsx - sx), static_cast<double>(nsy - sy));
                const double dist_snapped_orig = std::hypot(static_cast<double>(nsx - lx), static_cast<double>(nsy - ly));
                // Gate D3: Perpendicular-bisector non-intrusion guard
                if (dist_snapped_self < std::max(4.0, 0.55 * dist_orig) || dist_snapped_self <= dist_snapped_orig) {
                    ++ws_blocked_d3;
                    continue;
                }
                // Gate D4: Interior valley / saddle existence guard
                if (!has_interior_valley_cpp(abs_sm.data(), ph, pw, sx, sy, nsx, nsy, dist_snapped_self, valley_ratio)) {
                    ++ws_blocked_d4;
                    continue;
                }
                // Passed all 4 gates -> delegate to Python cv2.watershed (Python will record stats)
                MorphResult fb;
                fb.needs_python_fallback = true;
                return fb;
            } else {
                auto [nsx, nsy] = snap_dark_seed(abs_sm.data(), nullptr, ph, pw, lx, ly, dp * 0.8, -1.0);
                if (best_mask[static_cast<size_t>(nsy) * pw + nsx] &&
                    std::hypot(static_cast<double>(nsx - sx), static_cast<double>(nsy - sy)) >= 4.0) {
                    MorphResult fb;
                    fb.needs_python_fallback = true;
                    return fb;
                }
            }
        }
    }
    empty_res.ws_blocked_d1 = ws_blocked_d1;
    empty_res.ws_blocked_d3 = ws_blocked_d3;
    empty_res.ws_blocked_d4 = ws_blocked_d4;

    auto finalize = [&](MorphResult mr, const std::vector<uint8_t>& m1x) -> MorphResult {
        if (!mr.valid) return empty_res;
        if (!check_boundary_step_cpp(i_flat, m1x, ph, pw, focus_accepted)) return empty_res;
        if (mr.apparent_equivalent_diameter_um >= review_trigger_um) {
            // Delegate rare >= 100 um large particles to Python to construct exact LP-SRV review_body
            MorphResult fb;
            fb.needs_python_fallback = true;
            return fb;
        }
        mr.ws_blocked_d1 = ws_blocked_d1;
        mr.ws_blocked_d3 = ws_blocked_d3;
        mr.ws_blocked_d4 = ws_blocked_d4;
        return mr;
    };

    // Tiny-particle 4x Fourier sub-pixel FWHM
    const double eq_1x = 2.0 * std::sqrt(static_cast<double>(best_area) / kPi);
    if (eq_1x < 6.0 || dp < 5.5) {
        ContourResult cr = fourier_4x_subpixel_metrics_pub(
            i_flat.data(), ph, pw, sx, sy, ox, oy, full_h, full_w, pitch, include_bbox, 0.54
        );
        if (cr.valid) {
            MorphResult mr;
            mr.valid = true;
            mr.scale_factor = 4.0;
            mr.centroid_x_px = cr.centroid_x_px;
            mr.centroid_row_px_from_top = cr.centroid_row_px_from_top;
            mr.apparent_area_px = cr.apparent_area_px;
            mr.apparent_area_um2 = cr.apparent_area_um2;
            mr.apparent_equivalent_diameter_um = cr.apparent_equivalent_diameter_um;
            mr.longest_diameter_um = cr.longest_diameter_um;
            mr.shortest_diameter_um = cr.shortest_diameter_um;
            mr.contour_left_px = cr.contour_left_px;
            mr.contour_top_px = cr.contour_top_px;
            mr.contour_right_px = cr.contour_right_px;
            mr.contour_bottom_px = cr.contour_bottom_px;
            mr.mask_h = cr.mask_h;
            mr.mask_w = cr.mask_w;
            mr.mask = std::move(cr.mask);
            return finalize(std::move(mr), best_mask);
        }
    }

    // 2x bicubic sub-pixel FWHM contour
    int by0 = ph, by1 = -1, bx0 = pw, bx1 = -1;
    for (int r = 0; r < ph; ++r) {
        for (int c = 0; c < pw; ++c) {
            if (best_mask[static_cast<size_t>(r) * pw + c]) {
                if (r < by0) by0 = r;
                if (r > by1) by1 = r;
                if (c < bx0) bx0 = c;
                if (c > bx1) bx1 = c;
            }
        }
    }
    by0 = std::max(0, by0 - 4);
    by1 = std::min(ph, by1 + 5);
    bx0 = std::max(0, bx0 - 4);
    bx1 = std::min(pw, bx1 + 5);
    const int sh = by1 - by0;
    const int sw = bx1 - bx0;
    const size_t ssz = static_cast<size_t>(sh) * sw;

    std::vector<float> sub_abs(ssz);
    std::vector<uint8_t> sub_m(ssz);
    std::vector<float> core_vals;
    core_vals.reserve(best_area);
    for (int r = 0; r < sh; ++r) {
        for (int c = 0; c < sw; ++c) {
            const size_t gi = static_cast<size_t>(by0 + r) * pw + (bx0 + c);
            const size_t li = static_cast<size_t>(r) * sw + c;
            sub_abs[li] = abs_raw[gi];
            sub_m[li] = best_mask[gi];
            if (sub_m[li]) core_vals.push_back(abs_raw[gi]);
        }
    }
    if (core_vals.size() < 4) {
        return finalize(mask_to_morph_result(best_mask, ph, pw, ox, oy, full_h, full_w, pitch, 1.0, 0.0, 0.0, include_bbox), best_mask);
    }
    const double peak_d = percentile_vec(core_vals, 90.0);
    if (peak_d < 0.05) {
        return finalize(mask_to_morph_result(best_mask, ph, pw, ox, oy, full_h, full_w, pitch, 1.0, 0.0, 0.0, include_bbox), best_mask);
    }

    std::vector<uint8_t> support;
    binary_dilate_cross(sub_m, support, sh, sw, 2);

    std::vector<float> abs_2x;
    resize_2x_bicubic_cv(sub_abs.data(), sh, sw, abs_2x);
    const int h2 = sh * 2, w2 = sw * 2;
    gaussian_blur_3x3_045(abs_2x, h2, w2);

    const float thr_2x = static_cast<float>((0.50 + 0.03 * clamp_d((10.0 - eq_1x) / 4.0, 0.0, 1.0)) * peak_d);
    const size_t sz2 = static_cast<size_t>(h2) * w2;
    std::vector<uint8_t> fg_2x(sz2, 0);
    for (int r = 0; r < h2; ++r) {
        const int sr = r >> 1;
        for (int c = 0; c < w2; ++c) {
            const size_t i2 = static_cast<size_t>(r) * w2 + c;
            if (support[static_cast<size_t>(sr) * sw + (c >> 1)] && abs_2x[i2] >= thr_2x) {
                fg_2x[i2] = 1;
            }
        }
    }

    // 8-connected components on fg_2x
    std::vector<int> lbl(sz2, 0);
    int cur_lbl = 0;
    std::vector<int> q;
    q.reserve(256);
    for (int r = 0; r < h2; ++r) {
        for (int c = 0; c < w2; ++c) {
            const int idx0 = r * w2 + c;
            if (!fg_2x[idx0] || lbl[idx0] != 0) continue;
            ++cur_lbl;
            lbl[idx0] = cur_lbl;
            q.clear();
            q.push_back(idx0);
            for (size_t head = 0; head < q.size(); ++head) {
                const int cur = q[head];
                const int cr = cur / w2, cc = cur - cr * w2;
                for (int dr = -1; dr <= 1; ++dr) {
                    const int nr = cr + dr;
                    if (nr < 0 || nr >= h2) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        const int nc = cc + dc;
                        if (nc < 0 || nc >= w2) continue;
                        const int ni = nr * w2 + nc;
                        if (fg_2x[ni] && lbl[ni] == 0) {
                            lbl[ni] = cur_lbl;
                            q.push_back(ni);
                        }
                    }
                }
            }
        }
    }

    const int s2x = clamp_i((sx - bx0) * 2, 0, w2 - 1);
    const int s2y = clamp_i((sy - by0) * 2, 0, h2 - 1);
    int keep_id = lbl[static_cast<size_t>(s2y) * w2 + s2x];
    if (keep_id == 0) {
        std::vector<int> counts(cur_lbl + 1, 0);
        int best_c = 0;
        for (int r = 0; r < h2; ++r) {
            for (int c = 0; c < w2; ++c) {
                if (sub_m[static_cast<size_t>(r >> 1) * sw + (c >> 1)]) {
                    const int id = lbl[static_cast<size_t>(r) * w2 + c];
                    if (id > 0) {
                        ++counts[id];
                        if (counts[id] > best_c) {
                            best_c = counts[id];
                            keep_id = id;
                        }
                    }
                }
            }
        }
        if (keep_id == 0) {
            return finalize(mask_to_morph_result(best_mask, ph, pw, ox, oy, full_h, full_w, pitch, 1.0, 0.0, 0.0, include_bbox), best_mask);
        }
    }

    std::vector<uint8_t> mask_2x(sz2, 0);
    for (size_t i = 0; i < sz2; ++i) {
        if (lbl[i] == keep_id) mask_2x[i] = 1;
    }
    binary_fill_holes_8to4(mask_2x, h2, w2);
    int area2x = 0;
    for (uint8_t v : mask_2x) area2x += v ? 1 : 0;
    if (area2x < 8) {
        return finalize(mask_to_morph_result(best_mask, ph, pw, ox, oy, full_h, full_w, pitch, 1.0, 0.0, 0.0, include_bbox), best_mask);
    }
    if (static_cast<double>(area2x) / 4.0 > 1.35 * area_max) return empty_res;

    // 2x -> 1x INTER_AREA equivalent (integer average of 2x2 block > 0 -> sum >= 2 for uint8 0/1? Note cv2.resize uint8 INTER_AREA rounds: (sum + 2) / 4 > 0 iff sum >= 2!)
    std::vector<uint8_t> m1x_ref(sz, 0);
    bool any_m1x = false;
    for (int r = 0; r < sh; ++r) {
        for (int c = 0; c < sw; ++c) {
            const int sum4 =
                mask_2x[static_cast<size_t>(2 * r) * w2 + 2 * c] +
                mask_2x[static_cast<size_t>(2 * r) * w2 + 2 * c + 1] +
                mask_2x[static_cast<size_t>(2 * r + 1) * w2 + 2 * c] +
                mask_2x[static_cast<size_t>(2 * r + 1) * w2 + 2 * c + 1];
            if (sum4 >= 2) {
                m1x_ref[static_cast<size_t>(by0 + r) * pw + (bx0 + c)] = 1;
                any_m1x = true;
            }
        }
    }
    if (!any_m1x) m1x_ref = best_mask;

    MorphResult mr = mask_to_morph_result(
        mask_2x, h2, w2, ox, oy, full_h, full_w, pitch, 2.0, static_cast<double>(bx0), static_cast<double>(by0), include_bbox
    );
    return finalize(std::move(mr), m1x_ref);
}

}  // namespace holo
