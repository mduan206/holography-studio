#include "contour_core.hpp"
#include "fft2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace holo {

namespace {

constexpr double kAdaptiveScalesPx[14] = {
    2.5, 3.5, 5.5, 8.0, 12.0, 18.0, 26.0, 37.0, 52.0, 68.0, 90.0, 120.0, 160.0, 210.0
};

inline int reflect_index(int i, int n) {
    if (n <= 1) return 0;
    const int p = 2 * n;
    int m = i % p;
    if (m < 0) m += p;
    return (m < n) ? m : (p - 1 - m);
}

struct ThreadScratch {
    std::vector<float> tmp;
    std::vector<double> acc_row;
    std::vector<double> kernel;
    std::vector<int> ridx;
    std::vector<int> cidx;
    std::vector<float> data;
    std::vector<float> smooth;
    std::vector<float> ext_vals;
    std::vector<float> core_vals;
    std::vector<uint8_t> comp;
    std::vector<uint8_t> exterior;
    std::vector<uint8_t> filled;
    std::vector<int> stack;
    std::vector<float> pbuf;
};

inline ThreadScratch& get_scratch() {
    thread_local ThreadScratch s;
    return s;
}

// Exact match to scipy.ndimage.gaussian_filter(data_f32, sigma, mode='reflect', truncate=4.0)
// Vectorized contiguous FMA loops with identical k=0..klen-1 double accumulation order.
void gaussian_filter_reflect_f32(const float* src, float* dst, int H, int W, double sigma) {
    const int radius = static_cast<int>(4.0 * sigma + 0.5);
    const size_t sz = static_cast<size_t>(H) * W;
    if (radius <= 0) {
        std::copy(src, src + sz, dst);
        return;
    }
    ThreadScratch& sc = get_scratch();
    const int klen = 2 * radius + 1;
    sc.kernel.resize(klen);
    const double inv_2sig2 = 0.5 / (sigma * sigma);
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-static_cast<double>(i * i) * inv_2sig2);
        sc.kernel[i + radius] = v;
        sum += v;
    }
    const double inv_sum = 1.0 / sum;
    for (double& v : sc.kernel) v *= inv_sum;

    sc.tmp.resize(sz);
    sc.acc_row.resize(W);

    // Axis 0 (vertical): contiguous row-wise AVX2 accumulation
    sc.ridx.resize(H + 2 * radius);
    for (int r = -radius; r < H + radius; ++r) {
        sc.ridx[r + radius] = reflect_index(r, H);
    }
    double* acc = sc.acc_row.data();
    const double* kern = sc.kernel.data();
    const int* ridx = sc.ridx.data();
    for (int r = 0; r < H; ++r) {
        const double w0 = kern[0];
        const float* srow0 = src + static_cast<size_t>(ridx[r]) * W;
        for (int c = 0; c < W; ++c) acc[c] = w0 * static_cast<double>(srow0[c]);
        for (int k = 1; k < klen; ++k) {
            const double wk = kern[k];
            const float* srow = src + static_cast<size_t>(ridx[r + k]) * W;
            for (int c = 0; c < W; ++c) {
                acc[c] += wk * static_cast<double>(srow[c]);
            }
        }
        float* drow = sc.tmp.data() + static_cast<size_t>(r) * W;
        for (int c = 0; c < W; ++c) drow[c] = static_cast<float>(acc[c]);
    }

    // Axis 1 (horizontal): split border & interior to eliminate index lookup in interior
    sc.cidx.resize(W + 2 * radius);
    for (int c = -radius; c < W + radius; ++c) {
        sc.cidx[c + radius] = reflect_index(c, W);
    }
    const int* cidx = sc.cidx.data();
    const int left_end = std::min(W, radius);
    const int right_start = std::max(left_end, W - radius);

    for (int r = 0; r < H; ++r) {
        const float* row_in = sc.tmp.data() + static_cast<size_t>(r) * W;
        float* row_out = dst + static_cast<size_t>(r) * W;
        for (int c = 0; c < left_end; ++c) {
            double a = 0.0;
            for (int k = 0; k < klen; ++k) a += kern[k] * static_cast<double>(row_in[cidx[c + k]]);
            row_out[c] = static_cast<float>(a);
        }
        for (int c = left_end; c < right_start; ++c) {
            const float* base = row_in + (c - radius);
            double a = 0.0;
            for (int k = 0; k < klen; ++k) a += kern[k] * static_cast<double>(base[k]);
            row_out[c] = static_cast<float>(a);
        }
        for (int c = right_start; c < W; ++c) {
            double a = 0.0;
            for (int k = 0; k < klen; ++k) a += kern[k] * static_cast<double>(row_in[cidx[c + k]]);
            row_out[c] = static_cast<float>(a);
        }
    }
}

double median_f32(std::vector<float>& buf) {
    const size_t n = buf.size();
    if (n == 0) return 0.0;
    const size_t mid = n / 2;
    std::nth_element(buf.begin(), buf.begin() + mid, buf.end());
    if (n & 1U) {
        return static_cast<double>(buf[mid]);
    }
    const float hi = buf[mid];
    const float lo = *std::max_element(buf.begin(), buf.begin() + mid);
    return 0.5 * (static_cast<double>(lo) + static_cast<double>(hi));
}

double percentile_f32(std::vector<float>& buf, double q) {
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

// Fill holes in an interior binary component (already verified not to touch border).
// Exact equivalent of scipy.ndimage.binary_fill_holes (4-connected background flood from border).
void fill_holes_4conn(const std::vector<uint8_t>& comp, std::vector<uint8_t>& filled, int H, int W) {
    ThreadScratch& sc = get_scratch();
    const size_t sz = static_cast<size_t>(H) * W;
    sc.exterior.assign(sz, 0);
    sc.stack.clear();
    sc.stack.reserve(static_cast<size_t>(H + W) * 4);
    uint8_t* exterior = sc.exterior.data();
    auto& stack = sc.stack;

    auto push_if_bg = [&](int r, int c) {
        const int idx = r * W + c;
        if (!comp[idx] && !exterior[idx]) {
            exterior[idx] = 1;
            stack.push_back(idx);
        }
    };

    for (int c = 0; c < W; ++c) {
        push_if_bg(0, c);
        push_if_bg(H - 1, c);
    }
    for (int r = 1; r < H - 1; ++r) {
        push_if_bg(r, 0);
        push_if_bg(r, W - 1);
    }

    while (!stack.empty()) {
        const int idx = stack.back();
        stack.pop_back();
        const int r = idx / W;
        const int c = idx % W;
        if (r > 0) push_if_bg(r - 1, c);
        if (r + 1 < H) push_if_bg(r + 1, c);
        if (c > 0) push_if_bg(r, c - 1);
        if (c + 1 < W) push_if_bg(r, c + 1);
    }

    filled.resize(sz);
    for (size_t i = 0; i < sz; ++i) {
        filled[i] = exterior[i] ? 0 : 1;
    }
}

struct Pt2 {
    double x;
    double y;
    bool operator<(const Pt2& o) const {
        return (x < o.x) || (x == o.x && y < o.y);
    }
    bool operator==(const Pt2& o) const {
        return x == o.x && y == o.y;
    }
};

inline double cross2(const Pt2& o, const Pt2& a, const Pt2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

std::pair<double, double> feret_diameters_px_cpp(const uint8_t* mask, int H, int W) {
    // Only need corner points of foreground pixels (grid size (H+1) x (W+1)).
    const int gH = H + 1;
    const int gW = W + 1;
    std::vector<uint8_t> corner_flag(static_cast<size_t>(gH) * gW, 0);
    bool any = false;
    for (int r = 0; r < H; ++r) {
        const uint8_t* row = mask + static_cast<size_t>(r) * W;
        for (int c = 0; c < W; ++c) {
            if (row[c]) {
                any = true;
                corner_flag[r * gW + c] = 1;
                corner_flag[r * gW + (c + 1)] = 1;
                corner_flag[(r + 1) * gW + c] = 1;
                corner_flag[(r + 1) * gW + (c + 1)] = 1;
            }
        }
    }
    if (!any) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        return {qnan, qnan};
    }

    // Collect unique points in sorted (x, y) order
    std::vector<Pt2> points;
    points.reserve(static_cast<size_t>(H + W) * 4);
    for (int c = 0; c < gW; ++c) {
        for (int r = 0; r < gH; ++r) {
            if (corner_flag[r * gW + c]) {
                points.push_back({static_cast<double>(c), static_cast<double>(r)});
            }
        }
    }
    if (points.size() <= 1) return {0.0, 0.0};

    std::vector<Pt2> lower;
    lower.reserve(points.size());
    for (const auto& p : points) {
        while (lower.size() >= 2 && cross2(lower[lower.size() - 2], lower.back(), p) <= 0.0) {
            lower.pop_back();
        }
        lower.push_back(p);
    }
    std::vector<Pt2> upper;
    upper.reserve(points.size());
    for (auto it = points.rbegin(); it != points.rend(); ++it) {
        const auto& p = *it;
        while (upper.size() >= 2 && cross2(upper[upper.size() - 2], upper.back(), p) <= 0.0) {
            upper.pop_back();
        }
        upper.push_back(p);
    }

    std::vector<Pt2> hull;
    hull.reserve(lower.size() + upper.size());
    for (size_t i = 0; i + 1 < lower.size(); ++i) hull.push_back(lower[i]);
    for (size_t i = 0; i + 1 < upper.size(); ++i) hull.push_back(upper[i]);
    const size_t nh = hull.size();
    if (nh < 2) return {0.0, 0.0};

    double max_d2 = 0.0;
    for (size_t i = 0; i < nh; ++i) {
        for (size_t j = i + 1; j < nh; ++j) {
            const double dx = hull[i].x - hull[j].x;
            const double dy = hull[i].y - hull[j].y;
            const double d2 = dx * dx + dy * dy;
            if (d2 > max_d2) max_d2 = d2;
        }
    }
    const double maximum = std::sqrt(max_d2);

    double minimum = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < nh; ++i) {
        const size_t nxt = (i + 1) % nh;
        const double ex = hull[nxt].x - hull[i].x;
        const double ey = hull[nxt].y - hull[i].y;
        const double len = std::hypot(ex, ey);
        if (len <= 0.0) continue;
        const double nx = -ey / len;
        const double ny = ex / len;
        double pmin = std::numeric_limits<double>::infinity();
        double pmax = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < nh; ++j) {
            const double proj = hull[j].x * nx + hull[j].y * ny;
            if (proj < pmin) pmin = proj;
            if (proj > pmax) pmax = proj;
        }
        const double span = pmax - pmin;
        if (span < minimum) minimum = span;
    }
    return {maximum, minimum};
}

double score_seeded_body_cpp(const float* plane, int H, int W, const SeededBody& body, double plane_bg) {
    int area = 0;
    for (uint8_t v : body.mask) area += v ? 1 : 0;
    const double eq_d = 2.0 * std::sqrt(static_cast<double>(area) / kPi);
    const int outer_r = std::max(2, static_cast<int>(std::nearbyint(0.30 * eq_d)));

    const int rx0 = std::max(0, body.x0 - outer_r);
    const int ry0 = std::max(0, body.y0 - outer_r);
    const int rx1 = std::min(W, body.x1 + outer_r);
    const int ry1 = std::min(H, body.y1 + outer_r);
    const int rh = ry1 - ry0;
    const int rw = rx1 - rx0;
    const size_t rsz = static_cast<size_t>(rh) * rw;

    std::vector<uint8_t> m_loc(rsz, 0);
    const int off_y = body.y0 - ry0;
    const int off_x = body.x0 - rx0;
    for (int r = 0; r < body.mask_h; ++r) {
        for (int c = 0; c < body.mask_w; ++c) {
            if (body.mask[r * body.mask_w + c]) {
                m_loc[(r + off_y) * rw + (c + off_x)] = 1;
            }
        }
    }

    // Exact OpenCV MORPH_ELLIPSE half-widths for outer_r
    std::vector<int> ell_dx(2 * outer_r + 1);
    for (int dy = -outer_r; dy <= outer_r; ++dy) {
        const double ratio = static_cast<double>(dy) / static_cast<double>(outer_r);
        ell_dx[dy + outer_r] = static_cast<int>(std::nearbyint(outer_r * std::sqrt(std::max(0.0, 1.0 - ratio * ratio))));
    }

    std::vector<uint8_t> dil_out(rsz, 0);
    // Dilate m_loc with ellipse kernel using row spans
    for (int r = 0; r < body.mask_h; ++r) {
        const int mr = r + off_y;
        const uint8_t* mrow = body.mask.data() + static_cast<size_t>(r) * body.mask_w;
        int c = 0;
        while (c < body.mask_w) {
            if (!mrow[c]) {
                ++c;
                continue;
            }
            const int c_start = c + off_x;
            while (c < body.mask_w && mrow[c]) ++c;
            const int c_end = (c - 1) + off_x;
            for (int dy = -outer_r; dy <= outer_r; ++dy) {
                const int nr = mr + dy;
                if (nr < 0 || nr >= rh) continue;
                const int dx = ell_dx[dy + outer_r];
                const int cl = std::max(0, c_start - dx);
                const int cr = std::min(rw - 1, c_end + dx);
                uint8_t* drow = dil_out.data() + static_cast<size_t>(nr) * rw;
                for (int cc = cl; cc <= cr; ++cc) drow[cc] = 1;
            }
        }
    }

    std::vector<float> ring_out_vals;
    ring_out_vals.reserve(rsz);
    double mask_sum = 0.0;
    int mask_cnt = 0;
    double rim_out_sum = 0.0;
    int rim_out_cnt = 0;
    double rim_in_sum = 0.0;
    int rim_in_cnt = 0;

    for (int r = 0; r < rh; ++r) {
        const float* prow = plane + static_cast<size_t>(ry0 + r) * W + rx0;
        for (int c = 0; c < rw; ++c) {
            const int idx = r * rw + c;
            const uint8_t m = m_loc[idx];
            if (m) {
                const double pv = static_cast<double>(prow[c]);
                mask_sum += pv;
                ++mask_cnt;
                // 3x3 ellipse (4-neighbor cross) erosion: border is treated as 1 in OpenCV erode
                const bool eroded =
                    ((r == 0) || m_loc[(r - 1) * rw + c]) &&
                    ((r + 1 == rh) || m_loc[(r + 1) * rw + c]) &&
                    ((c == 0) || m_loc[r * rw + (c - 1)]) &&
                    ((c + 1 == rw) || m_loc[r * rw + (c + 1)]);
                if (!eroded) {
                    rim_in_sum += pv;
                    ++rim_in_cnt;
                }
            } else {
                if (dil_out[idx]) {
                    ring_out_vals.push_back(prow[c]);
                }
                const bool dil3 =
                    ((r > 0) && m_loc[(r - 1) * rw + c]) ||
                    ((r + 1 < rh) && m_loc[(r + 1) * rw + c]) ||
                    ((c > 0) && m_loc[r * rw + (c - 1)]) ||
                    ((c + 1 < rw) && m_loc[r * rw + (c + 1)]);
                if (dil3) {
                    rim_out_sum += static_cast<double>(prow[c]);
                    ++rim_out_cnt;
                }
            }
        }
    }

    const double denom = std::max(plane_bg, 1e-6);
    const double bg_val = ring_out_vals.empty() ? denom : median_f32(ring_out_vals);
    const double mask_mean = (mask_cnt > 0) ? (mask_sum / mask_cnt) : 0.0;
    const double rim_in_mean = (rim_in_cnt > 0) ? (rim_in_sum / rim_in_cnt) : mask_mean;
    const double core_contrast = std::max(0.0, (bg_val - mask_mean) / denom);
    const double edge_step = (rim_out_cnt > 0)
        ? std::max(0.0, (rim_out_sum / rim_out_cnt - rim_in_mean) / denom)
        : 0.0;
    return core_contrast * (0.5 + edge_step);
}

ContourResult fourier_4x_subpixel_metrics_cpp(
    const float* plane, int H, int W,
    int cx, int cy,
    int offset_x, int offset_y,
    int full_h, int full_w,
    double pitch,
    bool include_bbox,
    double thr_frac = 0.52
) {
    ContourResult res;
    const int mid = std::min({cx, cy, W - cx, H - cy});
    if (mid < 8) return res;
    const int half_loc = std::min(32, (mid / 2) * 2);
    if (half_loc < 8) return res;
    const int side_loc = 2 * half_loc;
    const int pad_n = 4 * side_loc;

    // Extract p_loc and compute mean (float32 matching numpy)
    double sum_p = 0.0;
    std::vector<float> p_loc(static_cast<size_t>(side_loc) * side_loc);
    for (int r = 0; r < side_loc; ++r) {
        const float* src = plane + static_cast<size_t>(cy - half_loc + r) * W + (cx - half_loc);
        for (int c = 0; c < side_loc; ++c) {
            const float v = src[c];
            p_loc[r * side_loc + c] = v;
            sum_p += static_cast<double>(v);
        }
    }
    const double p_mean = sum_p / static_cast<double>(p_loc.size());

    std::vector<c64> spec(static_cast<size_t>(side_loc) * side_loc);
    for (size_t i = 0; i < p_loc.size(); ++i) {
        spec[i] = c64(static_cast<double>(p_loc[i]) - p_mean, 0.0);
    }
    fft2d(spec, side_loc, side_loc, false);

    // fftshift(spec) -> place at [k0:k0+side_loc, k0:k0+side_loc] -> ifftshift -> ifft2
    // Combined index mapping:
    // shifted (sr, sc) gets spec[(sr + half_loc) % side_loc, (sc + half_loc) % side_loc]
    // then in fpad at (k0 + sr, k0 + sc)
    // then ifftshift maps (r, c) -> ((r + pad_n/2) % pad_n, (c + pad_n/2) % pad_n)
    const int k0 = (pad_n - side_loc) / 2;
    const int half_pad = pad_n / 2;
    std::vector<c64> fpad(static_cast<size_t>(pad_n) * pad_n, c64(0.0, 0.0));
    for (int sr = 0; sr < side_loc; ++sr) {
        const int orig_r = (sr + half_loc) % side_loc;
        const int dst_r = (k0 + sr + half_pad) % pad_n;
        for (int sc = 0; sc < side_loc; ++sc) {
            const int orig_c = (sc + half_loc) % side_loc;
            const int dst_c = (k0 + sc + half_pad) % pad_n;
            // Match complex64 cast in numpy
            const c64 v = spec[orig_r * side_loc + orig_c];
            fpad[dst_r * pad_n + dst_c] = c64(static_cast<float>(v.real()), static_cast<float>(v.imag()));
        }
    }
    fft2d(fpad, pad_n, pad_n, true);

    const int m0 = side_loc;
    const int roi_n = 2 * side_loc;
    const int roi_mid = side_loc;
    const int r_bg = std::min(36, std::max(16, static_cast<int>(std::nearbyint(0.65 * roi_mid))));
    const int r_bg2 = r_bg * r_bg;

    std::vector<float> roi(static_cast<size_t>(roi_n) * roi_n);
    std::vector<float> bg_vals;
    bg_vals.reserve(static_cast<size_t>(roi_n) * roi_n);

    float min_val = std::numeric_limits<float>::infinity();
    int sy = roi_mid;
    int sx = roi_mid;

    for (int r = 0; r < roi_n; ++r) {
        const int dy = r - roi_mid;
        const int dy2 = dy * dy;
        for (int c = 0; c < roi_n; ++c) {
            const float val = static_cast<float>(fpad[(m0 + r) * pad_n + (m0 + c)].real() * 16.0 + p_mean);
            roi[r * roi_n + c] = val;
            const int dx = c - roi_mid;
            const int r2 = dx * dx + dy2;
            if (r2 >= r_bg2) {
                bg_vals.push_back(val);
            }
            if (r2 <= 100 && val < min_val) {
                min_val = val;
                sy = r;
                sx = c;
            }
        }
    }

    const double bg = median_f32(bg_vals);
    std::vector<float> core_vals;
    core_vals.reserve(9);
    for (int r = std::max(0, sy - 1); r < std::min(roi_n, sy + 2); ++r) {
        for (int c = std::max(0, sx - 1); c < std::min(roi_n, sx + 2); ++c) {
            core_vals.push_back(roi[r * roi_n + c]);
        }
    }
    const double core = median_f32(core_vals);
    const double contrast = bg - core;
    if (contrast < 0.06 * std::max(std::fabs(bg), 1e-6)) return res;

    const double thr = bg - thr_frac * contrast;
    if (!(static_cast<double>(roi[sy * roi_n + sx]) <= thr)) return res;

    // 8-connected BFS from (sy, sx)
    const size_t rsz = static_cast<size_t>(roi_n) * roi_n;
    std::vector<uint8_t> comp(rsz, 0);
    std::vector<int> stack;
    stack.reserve(256);
    comp[sy * roi_n + sx] = 1;
    stack.push_back(sy * roi_n + sx);

    while (!stack.empty()) {
        const int idx = stack.back();
        stack.pop_back();
        const int r = idx / roi_n;
        const int c = idx % roi_n;
        if (r == 0 || r == roi_n - 1 || c == 0 || c == roi_n - 1) {
            return res;  // touches border -> invalid
        }
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                const int nr = r + dr;
                const int nc = c + dc;
                const int nidx = nr * roi_n + nc;
                if (!comp[nidx] && static_cast<double>(roi[nidx]) <= thr) {
                    comp[nidx] = 1;
                    stack.push_back(nidx);
                }
            }
        }
    }

    std::vector<uint8_t> mask_full;
    fill_holes_4conn(comp, mask_full, roi_n, roi_n);

    int bx0 = roi_n, bx1 = -1, by0 = roi_n, by1 = -1;
    int area_subpx = 0;
    double sum_r = 0.0, sum_c = 0.0;
    for (int r = 0; r < roi_n; ++r) {
        const uint8_t* mrow = mask_full.data() + static_cast<size_t>(r) * roi_n;
        for (int c = 0; c < roi_n; ++c) {
            if (mrow[c]) {
                ++area_subpx;
                sum_r += r;
                sum_c += c;
                if (c < bx0) bx0 = c;
                if (c > bx1) bx1 = c;
                if (r < by0) by0 = r;
                if (r > by1) by1 = r;
            }
        }
    }
    if (area_subpx < 4) return res;
    ++bx1;
    ++by1;

    const double area_px = static_cast<double>(area_subpx) / 16.0;
    const double eq_px = 2.0 * std::sqrt(area_px / kPi);
    const double span_px = static_cast<double>(std::max(bx1 - bx0, by1 - by0)) / 4.0;
    if (!(eq_px >= 1.2 && eq_px <= 5.5) || span_px > 12.0) return res;

    const double base_x = static_cast<double>(cx - half_loc) + static_cast<double>(m0) / 4.0 + static_cast<double>(offset_x);
    const double base_y = static_cast<double>(cy - half_loc) + static_cast<double>(m0) / 4.0 + static_cast<double>(offset_y);
    const double cent_x = base_x + (sum_c / static_cast<double>(area_subpx)) / 4.0 + 0.5;
    const double cent_y = base_y + (sum_r / static_cast<double>(area_subpx)) / 4.0 + 0.5;
    if (std::hypot(cent_x - (cx + offset_x + 0.5), cent_y - (cy + offset_y + 0.5)) > 2.5) return res;

    const double left_px = base_x + static_cast<double>(bx0) / 4.0;
    const double top_px = base_y + static_cast<double>(by0) / 4.0;
    const double right_px = base_x + static_cast<double>(bx1) / 4.0;
    const double bottom_px = base_y + static_cast<double>(by1) / 4.0;
    if (left_px < 0.0 || top_px < 0.0 || right_px > static_cast<double>(full_w) || bottom_px > static_cast<double>(full_h)) {
        return res;
    }

    const int sh = by1 - by0;
    const int sw = bx1 - bx0;
    std::vector<uint8_t> sub_mask(static_cast<size_t>(sh) * sw);
    for (int r = 0; r < sh; ++r) {
        const uint8_t* src = mask_full.data() + static_cast<size_t>(by0 + r) * roi_n + bx0;
        std::copy(src, src + sw, sub_mask.data() + static_cast<size_t>(r) * sw);
    }

    auto [long_sub, short_sub] = feret_diameters_px_cpp(sub_mask.data(), sh, sw);
    const double long_px = long_sub / 4.0;
    const double short_px = short_sub / 4.0;

    res.valid = true;
    res.is_subpixel = true;
    res.centroid_x_px = cent_x;
    res.centroid_row_px_from_top = cent_y;
    res.apparent_area_px = area_px;
    res.apparent_area_um2 = area_px * pitch * pitch;
    res.apparent_equivalent_diameter_um = eq_px * pitch;
    res.longest_diameter_um = long_px * pitch;
    res.shortest_diameter_um = short_px * pitch;
    if (include_bbox) {
        res.contour_left_px = static_cast<int>(std::floor(left_px));
        res.contour_top_px = static_cast<int>(std::floor(top_px));
        res.contour_right_px = static_cast<int>(std::ceil(right_px));
        res.contour_bottom_px = static_cast<int>(std::ceil(bottom_px));
        res.mask_h = sh;
        res.mask_w = sw;
        res.mask = std::move(sub_mask);
    }
    return res;
}

}  // namespace

SeededBody segment_seeded_body_cpp(
    const float* image, int H, int W,
    int cx, int cy, double diameter, int polarity,
    double contrast_scale
) {
    SeededBody out;
    const int extent = std::max(4, static_cast<int>(std::ceil(0.90 * diameter)));
    const int left = std::max(0, cx - extent);
    const int top = std::max(0, cy - extent);
    const int right = std::min(W, cx + extent + 1);
    const int bottom = std::min(H, cy + extent + 1);
    const int h = bottom - top;
    const int w = right - left;
    if (std::min(h, w) < 5) return out;

    const double ext_lo2 = (0.62 * diameter) * (0.62 * diameter);
    const double ext_hi2 = (0.86 * diameter) * (0.86 * diameter);
    const double core_r = std::max(1.0, 0.18 * diameter);
    const double core_hi2 = core_r * core_r;

    ThreadScratch& sc = get_scratch();
    const size_t sz = static_cast<size_t>(h) * w;
    sc.data.resize(sz);
    int ext_cnt = 0;
    for (int r = 0; r < h; ++r) {
        const float* src = image + static_cast<size_t>(top + r) * W + left;
        std::copy(src, src + w, sc.data.data() + static_cast<size_t>(r) * w);
        const double dy = static_cast<double>(top + r - cy);
        const double dy2 = dy * dy;
        for (int c = 0; c < w; ++c) {
            const double dx = static_cast<double>(left + c - cx);
            const double d2 = dx * dx + dy2;
            if (d2 >= ext_lo2 && d2 <= ext_hi2) ++ext_cnt;
        }
    }
    if (ext_cnt < 8) return out;

    sc.smooth.resize(sz);
    const double sigma = std::min(2.5, std::max(0.45, diameter * 0.045));
    gaussian_filter_reflect_f32(sc.data.data(), sc.smooth.data(), h, w, sigma);

    sc.ext_vals.clear();
    sc.ext_vals.reserve(ext_cnt);
    sc.core_vals.clear();
    sc.core_vals.reserve(64);
    for (int r = 0; r < h; ++r) {
        const double dy = static_cast<double>(top + r - cy);
        const double dy2 = dy * dy;
        const float* srow = sc.smooth.data() + static_cast<size_t>(r) * w;
        for (int c = 0; c < w; ++c) {
            const double dx = static_cast<double>(left + c - cx);
            const double d2 = dx * dx + dy2;
            if (d2 >= ext_lo2 && d2 <= ext_hi2) sc.ext_vals.push_back(srow[c]);
            if (d2 <= core_hi2) sc.core_vals.push_back(srow[c]);
        }
    }
    if (sc.core_vals.empty()) return out;

    const double background = median_f32(sc.ext_vals);
    const double core = median_f32(sc.core_vals);
    const double contrast = static_cast<double>(polarity) * (core - background);
    if (contrast < 0.045 * contrast_scale * std::max(std::fabs(background), 1e-6)) return out;

    const double thr = 0.45 * contrast;
    const int seed_r = cy - top;
    const int seed_c = cx - left;
    if (seed_r < 0 || seed_r >= h || seed_c < 0 || seed_c >= w) return out;

    const float* sm_ptr = sc.smooth.data();
    auto is_fg = [&](int idx) -> bool {
        return static_cast<double>(polarity) * (static_cast<double>(sm_ptr[idx]) - background) >= thr;
    };
    if (!is_fg(seed_r * w + seed_c)) return out;

    // 4-connected BFS starting ONLY at (seed_r, seed_c)
    sc.comp.assign(sz, 0);
    sc.stack.clear();
    sc.stack.reserve(256);
    sc.comp[seed_r * w + seed_c] = 1;
    sc.stack.push_back(seed_r * w + seed_c);

    while (!sc.stack.empty()) {
        const int idx = sc.stack.back();
        sc.stack.pop_back();
        const int r = idx / w;
        const int c = idx % w;
        if (r == 0 || r == h - 1 || c == 0 || c == w - 1) {
            return out;  // touches window edge
        }
        const int nbs[4] = {(r - 1) * w + c, (r + 1) * w + c, r * w + (c - 1), r * w + (c + 1)};
        for (int nidx : nbs) {
            if (!sc.comp[nidx] && is_fg(nidx)) {
                sc.comp[nidx] = 1;
                sc.stack.push_back(nidx);
            }
        }
    }

    fill_holes_4conn(sc.comp, sc.filled, h, w);
    const auto& filled = sc.filled;

    int x0 = w, x1 = -1, y0 = h, y1 = -1;
    int area = 0;
    double sum_x = 0.0, sum_y = 0.0;
    for (int r = 0; r < h; ++r) {
        const uint8_t* frow = filled.data() + static_cast<size_t>(r) * w;
        for (int c = 0; c < w; ++c) {
            if (frow[c]) {
                ++area;
                sum_x += c;
                sum_y += r;
                if (c < x0) x0 = c;
                if (c > x1) x1 = c;
                if (r < y0) y0 = r;
                if (r > y1) y1 = r;
            }
        }
    }
    if (area == 0) return out;
    ++x1;
    ++y1;

    const int bw = x1 - x0;
    const int bh = y1 - y0;
    const int span = std::max(bw, bh);
    if (span < std::max(2.0, 0.48 * diameter) ||
        span > 1.58 * diameter ||
        std::min(bw, bh) < 0.30 * span ||
        area < std::max(3.0, 0.48 * static_cast<double>(bw * bh))) {
        return out;
    }
    const double mean_x = sum_x / static_cast<double>(area);
    const double mean_y = sum_y / static_cast<double>(area);
    if (std::hypot(mean_x - static_cast<double>(seed_c), mean_y - static_cast<double>(seed_r)) > 0.28 * span) {
        return out;
    }

    out.valid = true;
    out.x0 = left + x0;
    out.y0 = top + y0;
    out.x1 = left + x1;
    out.y1 = top + y1;
    out.mask_h = bh;
    out.mask_w = bw;
    out.mask.resize(static_cast<size_t>(bh) * bw);
    for (int r = 0; r < bh; ++r) {
        const uint8_t* src = filled.data() + static_cast<size_t>(y0 + r) * w + x0;
        std::copy(src, src + bw, out.mask.data() + static_cast<size_t>(r) * bw);
    }
    return out;
}

ContourResult contour_metrics_cpp(
    const float* plane, int H, int W,
    int cx, int cy,
    int offset_x, int offset_y,
    int full_h, int full_w,
    double nominal, double pitch,
    bool adaptive, bool include_bbox
) {
    ContourResult res;
    const int mid = std::min({cx, cy, W - cx, H - cy});
    if (mid <= 2) return res;
    const double limit = static_cast<double>(mid - 2) / 0.9;

    SeededBody body;
    if (!adaptive) {
        body = segment_seeded_body_cpp(plane, H, W, cx, cy, std::min(nominal, limit), -1);
        if (!body.valid) return res;
    } else {
        std::vector<double> candidates;
        candidates.reserve(15);
        for (double s : kAdaptiveScalesPx) {
            if (s <= limit) candidates.push_back(s);
        }
        if (nominal <= limit) candidates.push_back(nominal);
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        ThreadScratch& sc = get_scratch();
        sc.pbuf.assign(plane, plane + static_cast<size_t>(H) * W);
        const double plane_bg = percentile_f32(sc.pbuf, 85.0);

        float core_min = std::numeric_limits<float>::infinity();
        for (int r = std::max(0, cy - 2); r < std::min(H, cy + 3); ++r) {
            for (int c = std::max(0, cx - 2); c < std::min(W, cx + 3); ++c) {
                const float v = plane[r * W + c];
                if (v < core_min) core_min = v;
            }
        }
        if (static_cast<double>(core_min) >= 0.96 * plane_bg) {
            std::vector<double> filtered;
            filtered.reserve(candidates.size());
            for (double s : candidates) {
                if (s <= 18.0) filtered.push_back(s);
            }
            candidates.swap(filtered);
        }

        double best_score = -1.0;
        for (double span : candidates) {
            SeededBody cand = segment_seeded_body_cpp(plane, H, W, cx, cy, span, -1);
            if (!cand.valid) continue;
            const double sc = score_seeded_body_cpp(plane, H, W, cand, plane_bg);
            if (!body.valid || sc > best_score + 1e-5) {
                body = std::move(cand);
                best_score = sc;
            }
        }
        if (!body.valid) {
            if ((plane_bg - static_cast<double>(core_min)) / std::max(std::fabs(plane_bg), 1e-6) >= 0.08) {
                return fourier_4x_subpixel_metrics_cpp(plane, H, W, cx, cy, offset_x, offset_y, full_h, full_w, pitch, include_bbox);
            }
            return res;
        }
        int area1x = 0;
        for (uint8_t v : body.mask) area1x += v ? 1 : 0;
        const double eq_px_1x = 2.0 * std::sqrt(static_cast<double>(area1x) / kPi);
        if (eq_px_1x < 5.2) {
            ContourResult sub_res = fourier_4x_subpixel_metrics_cpp(
                plane, H, W, cx, cy, offset_x, offset_y, full_h, full_w, pitch, include_bbox
            );
            if (sub_res.valid) return sub_res;
        }
    }

    if (body.x0 + offset_x < 0 || body.y0 + offset_y < 0 ||
        body.x1 + offset_x > full_w || body.y1 + offset_y > full_h) {
        return res;
    }

    int area = 0;
    double sum_r = 0.0, sum_c = 0.0;
    for (int r = 0; r < body.mask_h; ++r) {
        const uint8_t* mrow = body.mask.data() + static_cast<size_t>(r) * body.mask_w;
        for (int c = 0; c < body.mask_w; ++c) {
            if (mrow[c]) {
                ++area;
                sum_r += r;
                sum_c += c;
            }
        }
    }
    if (area == 0) return res;

    auto [long_px, short_px] = feret_diameters_px_cpp(body.mask.data(), body.mask_h, body.mask_w);

    res.valid = true;
    res.is_subpixel = false;
    res.centroid_x_px = (sum_c / static_cast<double>(area)) + static_cast<double>(body.x0 + offset_x) + 0.5;
    res.centroid_row_px_from_top = (sum_r / static_cast<double>(area)) + static_cast<double>(body.y0 + offset_y) + 0.5;
    res.apparent_area_px = static_cast<double>(area);
    res.apparent_area_um2 = static_cast<double>(area) * pitch * pitch;
    res.apparent_equivalent_diameter_um = 2.0 * std::sqrt(static_cast<double>(area) / kPi) * pitch;
    res.longest_diameter_um = long_px * pitch;
    res.shortest_diameter_um = short_px * pitch;
    if (include_bbox) {
        res.contour_left_px = body.x0 + offset_x;
        res.contour_top_px = body.y0 + offset_y;
        res.contour_right_px = body.x1 + offset_x;
        res.contour_bottom_px = body.y1 + offset_y;
        res.mask_h = body.mask_h;
        res.mask_w = body.mask_w;
        res.mask = std::move(body.mask);
    }
    return res;
}

bool needs_larger_crop_cpp(
    const float* plane, int side,
    bool has_res, double longest_diameter_um,
    double pitch
) {
    if (side >= 512) return false;
    if (has_res && (longest_diameter_um / pitch) > 0.38 * static_cast<double>(side)) {
        return true;
    }
    const int mid = side / 2;
    const size_t sz = static_cast<size_t>(side) * side;
    ThreadScratch& sc = get_scratch();
    sc.pbuf.assign(plane, plane + sz);
    const double p90 = percentile_f32(sc.pbuf, 90.0);

    sc.core_vals.clear();
    sc.core_vals.reserve(25);
    for (int r = std::max(0, mid - 2); r < std::min(side, mid + 3); ++r) {
        for (int c = std::max(0, mid - 2); c < std::min(side, mid + 3); ++c) {
            sc.core_vals.push_back(plane[r * side + c]);
        }
    }
    const double center_val = median_f32(sc.core_vals);
    if (center_val >= 0.82 * p90) return false;

    const int b = std::min(10, std::max(3, side / 12));
    int border_total = 0;
    int border_dark = 0;
    const double thr82 = 0.82 * p90;
    for (int r = 0; r < side; ++r) {
        const bool row_edge = (r < b || r >= side - b);
        const float* prow = plane + static_cast<size_t>(r) * side;
        for (int c = 0; c < side; ++c) {
            if (row_edge || c < b || c >= side - b) {
                ++border_total;
                if (static_cast<double>(prow[c]) < thr82) ++border_dark;
            }
        }
    }
    if (border_total > 0 && (static_cast<double>(border_dark) / static_cast<double>(border_total)) > 0.12) {
        return true;
    }
    if (!has_res) {
        const int r_mid = std::max(6, side / 5);
        std::vector<float> mbuf;
        mbuf.reserve(static_cast<size_t>(2 * r_mid + 1) * (2 * r_mid + 1));
        for (int r = std::max(0, mid - r_mid); r < std::min(side, mid + r_mid + 1); ++r) {
            for (int c = std::max(0, mid - r_mid); c < std::min(side, mid + r_mid + 1); ++c) {
                mbuf.push_back(plane[r * side + c]);
            }
        }
        return median_f32(mbuf) < 0.84 * p90;
    }
    return false;
}

std::vector<ContourResult> batch_contour_metrics_crops_cpp(
    const float* planes_nhw, int N, int side,
    const int* anchors_n2,
    const float* spans_n,
    int full_h, int full_w,
    double pitch,
    bool adaptive,
    bool include_bbox,
    bool check_promote
) {
    std::vector<ContourResult> results(N);
    const size_t plane_stride = static_cast<size_t>(side) * side;
    const int mid = side / 2;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < N; ++i) {
        const float* plane = planes_nhw + static_cast<size_t>(i) * plane_stride;
        const int ax = anchors_n2[2 * i];
        const int ay = anchors_n2[2 * i + 1];
        ContourResult r = contour_metrics_cpp(
            plane, side, side,
            mid, mid,
            ax - mid, ay - mid,
            full_h, full_w,
            static_cast<double>(spans_n[i]), pitch,
            adaptive, include_bbox
        );
        if (check_promote && adaptive) {
            r.needs_promote = needs_larger_crop_cpp(plane, side, r.valid, r.longest_diameter_um, pitch);
        }
        results[i] = std::move(r);
    }
    return results;
}

std::vector<ContourResult> batch_contour_metrics_frame_cpp(
    const float* full_plane_hw, int H, int W,
    const int* centers_n2,
    const float* spans_n,
    int N,
    double pitch,
    bool adaptive,
    bool include_bbox
) {
    std::vector<ContourResult> results(N);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < N; ++i) {
        const int cx = centers_n2[2 * i];
        const int cy = centers_n2[2 * i + 1];
        results[i] = contour_metrics_cpp(
            full_plane_hw, H, W,
            cx, cy,
            0, 0,
            H, W,
            static_cast<double>(spans_n[i]), pitch,
            adaptive, include_bbox
        );
    }
    return results;
}

void gaussian_filter_reflect_f32_pub(const float* src, float* dst, int H, int W, double sigma) {
    gaussian_filter_reflect_f32(src, dst, H, W, sigma);
}

ContourResult fourier_4x_subpixel_metrics_pub(
    const float* plane, int H, int W,
    int cx, int cy,
    int offset_x, int offset_y,
    int full_h, int full_w,
    double pitch,
    bool include_bbox,
    double thr_frac
) {
    return fourier_4x_subpixel_metrics_cpp(
        plane, H, W, cx, cy, offset_x, offset_y, full_h, full_w, pitch, include_bbox, thr_frac
    );
}

}  // namespace holo
