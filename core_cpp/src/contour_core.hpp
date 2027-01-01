#pragma once

#include <cstdint>
#include <vector>

namespace holo {

struct SeededBody {
    bool valid = false;
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;
    int mask_h = 0;
    int mask_w = 0;
    std::vector<uint8_t> mask;  // row-major mask_h * mask_w, values 0 or 1
};

struct ContourResult {
    bool valid = false;
    bool is_subpixel = false;
    double centroid_x_px = 0.0;
    double centroid_row_px_from_top = 0.0;
    double apparent_area_px = 0.0;
    double apparent_area_um2 = 0.0;
    double apparent_equivalent_diameter_um = 0.0;
    double longest_diameter_um = 0.0;
    double shortest_diameter_um = 0.0;
    // Only populated when include_bbox == true
    int contour_left_px = 0;
    int contour_top_px = 0;
    int contour_right_px = 0;
    int contour_bottom_px = 0;
    int mask_h = 0;
    int mask_w = 0;
    std::vector<uint8_t> mask;  // tight binary mask (for exact cv2 perimeter/circularity)
    // Optional promotion flag when check_promote == true
    bool needs_promote = false;
};

SeededBody segment_seeded_body_cpp(
    const float* image, int H, int W,
    int cx, int cy, double diameter, int polarity,
    double contrast_scale = 1.0
);

ContourResult contour_metrics_cpp(
    const float* plane, int H, int W,
    int cx, int cy,
    int offset_x, int offset_y,
    int full_h, int full_w,
    double nominal, double pitch,
    bool adaptive, bool include_bbox
);

bool needs_larger_crop_cpp(
    const float* plane, int side,
    bool has_res, double longest_diameter_um,
    double pitch
);

std::vector<ContourResult> batch_contour_metrics_crops_cpp(
    const float* planes_nhw, int N, int side,
    const int* anchors_n2,
    const float* spans_n,
    int full_h, int full_w,
    double pitch,
    bool adaptive,
    bool include_bbox,
    bool check_promote
);

std::vector<ContourResult> batch_contour_metrics_frame_cpp(
    const float* full_plane_hw, int H, int W,
    const int* centers_n2,
    const float* spans_n,
    int N,
    double pitch,
    bool adaptive,
    bool include_bbox
);

struct MorphResult {
    bool valid = false;
    bool needs_python_fallback = false;
    double scale_factor = 1.0;
    double centroid_x_px = 0.0;
    double centroid_row_px_from_top = 0.0;
    double apparent_area_px = 0.0;
    double apparent_area_um2 = 0.0;
    double apparent_equivalent_diameter_um = 0.0;
    double longest_diameter_um = 0.0;
    double shortest_diameter_um = 0.0;
    int contour_left_px = 0;
    int contour_top_px = 0;
    int contour_right_px = 0;
    int contour_bottom_px = 0;
    int mask_h = 0;
    int mask_w = 0;
    std::vector<uint8_t> mask;  // tight binary mask (at scale_factor resolution) for cv2 circularity
    int ws_blocked_d1 = 0;
    int ws_blocked_d3 = 0;
    int ws_blocked_d4 = 0;
};

// Shared low-level helpers exposed for morph_core.cpp
void gaussian_filter_reflect_f32_pub(const float* src, float* dst, int H, int W, double sigma);
ContourResult fourier_4x_subpixel_metrics_pub(
    const float* plane, int H, int W,
    int cx, int cy,
    int offset_x, int offset_y,
    int full_h, int full_w,
    double pitch,
    bool include_bbox,
    double thr_frac
);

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
    bool enable_ws_guard = true,
    double valley_ratio = 0.88
);

}  // namespace holo
