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

}  // namespace holo
