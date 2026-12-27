#pragma once

#include <cmath>
#include <complex>
#include <vector>

namespace holo {

using c64 = std::complex<double>;

inline constexpr double kPi = 3.14159265358979323846264338327950288;

inline bool is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

inline int next_power_of_two(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// In-place radix-2 Cooley-Tukey 1D FFT (inverse=false => exp(-i 2pi k n / N), inverse=true => /N * exp(+i...))
inline void fft1d_radix2(std::vector<c64>& a, bool inverse) {
    const int n = static_cast<int>(a.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * kPi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const c64 wlen(std::cos(ang), std::sin(ang));
        const int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            c64 w(1.0, 0.0);
            for (int j = 0; j < half; ++j) {
                const c64 u = a[i + j];
                const c64 v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) x *= inv_n;
    }
}

// Arbitrary-length 1D FFT via Bluestein's chirp-z algorithm (exact match to numpy.fft.fft / ifft)
inline void fft1d(std::vector<c64>& a, bool inverse) {
    const int n = static_cast<int>(a.size());
    if (n <= 1) return;
    if (is_power_of_two(n)) {
        fft1d_radix2(a, inverse);
        return;
    }
    const int m = next_power_of_two(2 * n - 1);
    const double sign = inverse ? 1.0 : -1.0;
    std::vector<c64> chirp(n);
    for (int k = 0; k < n; ++k) {
        const double angle = sign * kPi * static_cast<double>((static_cast<long long>(k) * k) % (2LL * n)) / static_cast<double>(n);
        chirp[k] = c64(std::cos(angle), std::sin(angle));
    }
    std::vector<c64> fa(m, c64(0.0, 0.0));
    std::vector<c64> fb(m, c64(0.0, 0.0));
    for (int k = 0; k < n; ++k) {
        fa[k] = a[k] * chirp[k];
    }
    fb[0] = std::conj(chirp[0]);
    for (int k = 1; k < n; ++k) {
        fb[k] = std::conj(chirp[k]);
        fb[m - k] = std::conj(chirp[k]);
    }
    fft1d_radix2(fa, false);
    fft1d_radix2(fb, false);
    for (int k = 0; k < m; ++k) fa[k] *= fb[k];
    fft1d_radix2(fa, true);

    const double scale = inverse ? (1.0 / static_cast<double>(n)) : 1.0;
    for (int k = 0; k < n; ++k) {
        a[k] = fa[k] * chirp[k] * scale;
    }
}

// 2D in-place complex FFT on row-major (H x W) buffer
inline void fft2d(std::vector<c64>& data, int H, int W, bool inverse) {
    std::vector<c64> buf_row(W);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) buf_row[c] = data[r * W + c];
        fft1d(buf_row, inverse);
        for (int c = 0; c < W; ++c) data[r * W + c] = buf_row[c];
    }
    std::vector<c64> buf_col(H);
    for (int c = 0; c < W; ++c) {
        for (int r = 0; r < H; ++r) buf_col[r] = data[r * W + c];
        fft1d(buf_col, inverse);
        for (int r = 0; r < H; ++r) data[r * W + c] = buf_col[r];
    }
}

}  // namespace holo
