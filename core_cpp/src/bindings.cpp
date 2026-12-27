#include "contour_core.hpp"

#include <cstring>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace {

py::object result_to_py(const holo::ContourResult& r, bool include_bbox) {
    if (!r.valid) return py::none();
    py::dict d;
    d["centroid_x_px"] = r.centroid_x_px;
    d["centroid_row_px_from_top"] = r.centroid_row_px_from_top;
    d["apparent_area_px"] = r.apparent_area_px;
    d["apparent_area_um2"] = r.apparent_area_um2;
    d["apparent_equivalent_diameter_um"] = r.apparent_equivalent_diameter_um;
    d["longest_diameter_um"] = r.longest_diameter_um;
    d["shortest_diameter_um"] = r.shortest_diameter_um;
    if (include_bbox) {
        d["contour_left_px"] = r.contour_left_px;
        d["contour_top_px"] = r.contour_top_px;
        d["contour_right_px"] = r.contour_right_px;
        d["contour_bottom_px"] = r.contour_bottom_px;
        d["_is_subpixel"] = r.is_subpixel;
        py::array_t<uint8_t> mask_arr({r.mask_h, r.mask_w});
        if (!r.mask.empty()) {
            std::memcpy(mask_arr.mutable_data(), r.mask.data(), r.mask.size());
        }
        d["_mask"] = std::move(mask_arr);
    }
    return d;
}

py::object py_segment_seeded_body(
    py::array_t<float, py::array::c_style | py::array::forcecast> image,
    int cx, int cy, double diameter, int polarity, double contrast_scale
) {
    if (image.ndim() != 2) throw std::runtime_error("image must be 2D float32");
    const int H = static_cast<int>(image.shape(0));
    const int W = static_cast<int>(image.shape(1));
    const float* ptr = image.data();
    holo::SeededBody body;
    {
        py::gil_scoped_release release;
        body = holo::segment_seeded_body_cpp(ptr, H, W, cx, cy, diameter, polarity, contrast_scale);
    }
    if (!body.valid) return py::none();
    py::array_t<bool> mask_arr({body.mask_h, body.mask_w});
    bool* dst = mask_arr.mutable_data();
    for (size_t i = 0; i < body.mask.size(); ++i) dst[i] = (body.mask[i] != 0);
    return py::make_tuple(py::make_tuple(body.x0, body.y0, body.x1, body.y1), mask_arr);
}

py::object py_contour_metrics_single(
    py::array_t<float, py::array::c_style | py::array::forcecast> plane,
    int cx, int cy,
    int offset_x, int offset_y,
    int full_h, int full_w,
    double nominal, double pitch,
    bool adaptive, bool include_bbox
) {
    if (plane.ndim() != 2) throw std::runtime_error("plane must be 2D float32");
    const int H = static_cast<int>(plane.shape(0));
    const int W = static_cast<int>(plane.shape(1));
    const float* ptr = plane.data();
    holo::ContourResult r;
    {
        py::gil_scoped_release release;
        r = holo::contour_metrics_cpp(ptr, H, W, cx, cy, offset_x, offset_y, full_h, full_w, nominal, pitch, adaptive, include_bbox);
    }
    return result_to_py(r, include_bbox);
}

py::tuple py_batch_contour_metrics_crops(
    py::array_t<float, py::array::c_style | py::array::forcecast> planes_nhw,
    py::array_t<int, py::array::c_style | py::array::forcecast> anchors_n2,
    py::array_t<float, py::array::c_style | py::array::forcecast> spans_n,
    int full_h, int full_w,
    double pitch,
    bool adaptive,
    bool include_bbox,
    bool check_promote
) {
    if (planes_nhw.ndim() != 3 || planes_nhw.shape(1) != planes_nhw.shape(2)) {
        throw std::runtime_error("planes_nhw must be (N, side, side) float32");
    }
    const int N = static_cast<int>(planes_nhw.shape(0));
    const int side = static_cast<int>(planes_nhw.shape(1));
    if (anchors_n2.ndim() != 2 || anchors_n2.shape(0) != N || anchors_n2.shape(1) != 2) {
        throw std::runtime_error("anchors_n2 must be (N, 2) int32");
    }
    if (spans_n.ndim() != 1 || spans_n.shape(0) != N) {
        throw std::runtime_error("spans_n must be (N,) float32");
    }

    const float* p_ptr = planes_nhw.data();
    const int* a_ptr = anchors_n2.data();
    const float* s_ptr = spans_n.data();

    std::vector<holo::ContourResult> out;
    {
        py::gil_scoped_release release;
        out = holo::batch_contour_metrics_crops_cpp(
            p_ptr, N, side, a_ptr, s_ptr, full_h, full_w, pitch, adaptive, include_bbox, check_promote
        );
    }

    py::list py_res(N);
    py::list promote_idx;
    for (int i = 0; i < N; ++i) {
        py_res[i] = result_to_py(out[i], include_bbox);
        if (out[i].needs_promote) promote_idx.append(i);
    }
    return py::make_tuple(py_res, promote_idx);
}

py::list py_batch_contour_metrics_frame(
    py::array_t<float, py::array::c_style | py::array::forcecast> full_plane_hw,
    py::array_t<int, py::array::c_style | py::array::forcecast> centers_n2,
    py::array_t<float, py::array::c_style | py::array::forcecast> spans_n,
    double pitch,
    bool adaptive,
    bool include_bbox
) {
    if (full_plane_hw.ndim() != 2) throw std::runtime_error("full_plane_hw must be 2D float32");
    const int H = static_cast<int>(full_plane_hw.shape(0));
    const int W = static_cast<int>(full_plane_hw.shape(1));
    const int N = static_cast<int>(centers_n2.shape(0));
    if (centers_n2.ndim() != 2 || centers_n2.shape(1) != 2) {
        throw std::runtime_error("centers_n2 must be (N, 2) int32");
    }
    if (spans_n.ndim() != 1 || spans_n.shape(0) != N) {
        throw std::runtime_error("spans_n must be (N,) float32");
    }

    const float* p_ptr = full_plane_hw.data();
    const int* c_ptr = centers_n2.data();
    const float* s_ptr = spans_n.data();

    std::vector<holo::ContourResult> out;
    {
        py::gil_scoped_release release;
        out = holo::batch_contour_metrics_frame_cpp(p_ptr, H, W, c_ptr, s_ptr, N, pitch, adaptive, include_bbox);
    }

    py::list py_res(N);
    for (int i = 0; i < N; ++i) {
        py_res[i] = result_to_py(out[i], include_bbox);
    }
    return py_res;
}

py::list py_batch_contour_metrics_varpatches(
    py::list items,
    int full_h, int full_w,
    double pitch,
    bool adaptive,
    bool include_bbox
) {
    // items: list of (patch_f32_2d, cx, cy, offset_x, offset_y, nominal)
    const int N = static_cast<int>(items.size());
    struct PatchTask {
        py::array_t<float, py::array::c_style | py::array::forcecast> arr;
        const float* ptr;
        int h, w, cx, cy, ox, oy;
        double nominal;
    };
    std::vector<PatchTask> tasks;
    tasks.reserve(N);
    for (int i = 0; i < N; ++i) {
        py::tuple t = items[i].cast<py::tuple>();
        PatchTask pt;
        pt.arr = t[0].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        if (pt.arr.ndim() != 2) throw std::runtime_error("patch must be 2D float32");
        pt.ptr = pt.arr.data();
        pt.h = static_cast<int>(pt.arr.shape(0));
        pt.w = static_cast<int>(pt.arr.shape(1));
        pt.cx = t[1].cast<int>();
        pt.cy = t[2].cast<int>();
        pt.ox = t[3].cast<int>();
        pt.oy = t[4].cast<int>();
        pt.nominal = t[5].cast<double>();
        tasks.push_back(std::move(pt));
    }

    std::vector<holo::ContourResult> out(N);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < N; ++i) {
            const auto& tk = tasks[i];
            out[i] = holo::contour_metrics_cpp(
                tk.ptr, tk.h, tk.w,
                tk.cx, tk.cy,
                tk.ox, tk.oy,
                full_h, full_w,
                tk.nominal, pitch,
                adaptive, include_bbox
            );
        }
    }

    py::list py_res(N);
    for (int i = 0; i < N; ++i) {
        py_res[i] = result_to_py(out[i], include_bbox);
    }
    return py_res;
}

int get_omp_max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

}  // namespace

PYBIND11_MODULE(_holoresnet_core, m) {
    m.doc() = "HoloResNet Studio C++17 + OpenMP accelerated holographic particle sizing core";
    m.def("segment_seeded_body", &py_segment_seeded_body,
          py::arg("image"), py::arg("cx"), py::arg("cy"), py::arg("diameter"),
          py::arg("polarity") = -1, py::arg("contrast_scale") = 1.0);
    m.def("contour_metrics_single", &py_contour_metrics_single,
          py::arg("plane"), py::arg("cx"), py::arg("cy"),
          py::arg("offset_x"), py::arg("offset_y"),
          py::arg("full_h"), py::arg("full_w"),
          py::arg("nominal"), py::arg("pitch"),
          py::arg("adaptive") = true, py::arg("include_bbox") = false);
    m.def("batch_contour_metrics_crops", &py_batch_contour_metrics_crops,
          py::arg("planes_nhw"), py::arg("anchors_n2"), py::arg("spans_n"),
          py::arg("full_h"), py::arg("full_w"), py::arg("pitch"),
          py::arg("adaptive") = true, py::arg("include_bbox") = false,
          py::arg("check_promote") = true);
    m.def("batch_contour_metrics_frame", &py_batch_contour_metrics_frame,
          py::arg("full_plane_hw"), py::arg("centers_n2"), py::arg("spans_n"),
          py::arg("pitch"), py::arg("adaptive") = true, py::arg("include_bbox") = false);
    m.def("batch_contour_metrics_varpatches", &py_batch_contour_metrics_varpatches,
          py::arg("items"), py::arg("full_h"), py::arg("full_w"),
          py::arg("pitch"), py::arg("adaptive") = true, py::arg("include_bbox") = false);
    m.def("get_omp_max_threads", &get_omp_max_threads);
}
