# Phase 0 (`SW-00`) 逐函数 cProfile + CUDA Event 性能剖析与基准冻结报告

> **采集时间**：2026-12-25 22:18  
> **硬件与环境**：RTX 5090 D v2 (`24,455 MiB`, `sm_120`), Python `3.12.14`, PyTorch `2.11.0+cu128`, cuDNN `91900`, CuPy `14.2.0`（只读调用 `E:\processing program\venv\Scripts\python.exe`）  
> **冻结权重**：`v4_dual_pga_step400_ema.pt`（SHA-256 `a883e2b33990b45970e9f886f696486e93e91ac69c750ceeac53198c5f1f52e8`，校验通过）  
> **原始数据**：[profiling_baseline.json](file:///E:/processing%20program/holoresnet_studio/benchmarks/sw00_baseline/profiling_baseline.json)

---

## 1. 总体实测基线（真实 9 参考帧 PGA 路径）

| 测试套件 | 样本与分辨率 | 模式 / 焦点 | 总耗时 | 均帧耗时 | 稳态 `coarse_ms` | 粒子数 / 定径数 | 峰值 VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| **Suite 1** | `1104-5-MgCF4` (`1735–1746`, 12 帧, `1280×1024`) | `v4_dual_pga` (9 refs) / **`learned`** | **205.63 s** | **17.14 s/帧** | ~`905 ms`（首帧冷启 `12.6 s`） | `4,104` / `1,436` | `8,184 MB` |
| **Suite 2** | `1104-5-MgCF4` (`1735–1746`, 12 帧, `1280×1024`) | `v4_dual_pga` (9 refs) / **`particles`** | **104.11 s** | **8.68 s/帧** | ~`949 ms`（热态） | `4,160` / `756` | `8,186 MB` |
| **Suite 3** | `Full200 v6` 四倍率 (`CF2/CF3/CF4/M8X`, 9 refs) | `v4_dual_pga` Gate 2 稳态 (`allow_tf32=False`) | — | **`702–807 ms`** | `CF2 807 / CF3 802 / CF4 702 / M8X 706 ms` | `350` 候选/组 | `7,338–8,460 MB` |

> **关键发现**：
> 1. 所有 12 帧实测与 4 组 Gate 2 均 100% 触发完整 **`v4_pga_protected_pod4_learnable_gate`**（9 参考帧）；峰值显存 `<= 8.46 GB`，远低于 16 GB WDDM 安全红线。
> 2. 之前 Gate 3 记录的 `coarse_ms ~ 390 ms` 为**无参考单帧回退**；启用完整 9 参考帧 PGA 后，稳态 GPU 推理耗时实际为 **`702 ms`（`1024×1024`）** / **`802–950 ms`（`1280×1024`）**。

---

## 2. 逐阶段精准拆解与真正热点排行

### 2.1 Suite 1：`mgcf4_12f_learned`（`205.63 s` = `17.14 s/帧`）

| 阶段 / 函数 | 调用次数 (12 帧) | 总耗时 (ms) | 占比 | 单次均值 (ms) | 核心诊断 |
|---|---:|---:|---:|---:|---|
| **`stage.measure_contours`** | **24** (2×/帧) | **172,687** | **84.0%** | 7,195.3 | **头号核弹瓶颈**：`learned` 模式对同一 `coarse` 深度跑了两轮全量轮廓定径 |
| ├─ `sub.contour_metrics` | **22,845** | **162,127** | **78.8%** | 7.10 | 每帧调用 ~1,904 次（~5.4 次/粒子） |
| │  ├─ `sub.segment_seeded_body` | **293,149** | **115,106** | **56.0%** | 0.39 | 单线程 CPU `scipy.ndimage.gaussian_filter` (`42.4 s`) + `binary_fill_holes` (`31.5 s`) + `np.median`/`percentile` (`31.5 s`) |
| │  └─ `sub.fourier_4x_subpixel` | **17,213** | **23,701** | **11.5%** | 1.38 | 单线程 CPU `numpy.fft` (`34,426` 次小块 2D FFT) |
| **`stage.v4_dual_pga_predict`** | 12 | 21,463 | 10.4% | 1,788.6 | 含首帧冷启 `12.6 s`；热态稳态仅 ~`905 ms/帧` |
| `stage.export_all_focus` | 12 | 5,349 | 2.6% | 445.7 | `learned` 未传复用 `reconstructor`，内部新建重算 |
| `io.pil_image_save` | 60 | 2,845 | 1.4% | 47.4 | 同步主线程 PNG 编码（每帧写 5 张图） |
| `stage.fixed_substrate` | 1 | 1,562 | 0.8% | 1,561.6 | 批次一次性首帧基底搜索 |
| `io.read_gray` | **132** | 1,039 | 0.5% | 7.9 | 无帧缓存，同一 12 张图被重复读盘 11 遍 |
| `stage.tracked_substrate_mask` | 12 | 507 | 0.2% | 42.3 | 轻微 |
| **被证实的伪瓶颈** (`merge_particles` / `draw_boxes` / `csv` / `json`) | — | **< 370** | **< 0.2%** | < 15 | **Phase 1 严禁浪费精力先重写这些模块** |

### 2.2 Suite 2：`mgcf4_12f_particles`（`104.11 s` = `8.68 s/帧`）

| 阶段 / 函数 | 调用次数 (12 帧) | 总耗时 (ms) | 占比 | 单次均值 (ms) | 核心诊断 |
|---|---:|---:|---:|---:|---|
| **`stage.search_point_focus`** | **12** | **49,618** | **47.7%** | 4,134.9 | **物理聚焦头号瓶颈** |
| ├─ `sub.focus_scorer_score` | **21,168** | **42,062** | **40.4%** | 1.99 | **`34.51 s` 纯 Python/NumPy self time** + `14,346` 次同步 CuPy `.get()` D2H 拷贝 (`5.41 s`) |
| └─ `sub.propagate_layers_device` | **24,958** | **5,197** | **5.0%** | 0.21 | 每帧 2,080 次逐层单发 FFT 传播，缺乏批量合并 |
| **`stage.measure_at_focus`** | **12** | **35,925** | **34.5%** | 2,993.7 | 同源瓶颈：内部调 `contour_metrics` (`6,500` 次 = `30.83 s`, 含 `segment_seeded_body` `20.58 s` + `fourier_4x` `6.39 s`) |
| **`stage.v4_dual_pga_predict`** | 12 | 10,209 | 9.8% | **850.8** | 全热态稳态表现 |
| `io.pil_image_save` | 60 | 2,818 | 2.7% | 47.0 | 异步线程池可完全隐藏 |
| `stage.export_all_focus` | 12 | 2,604 | 2.5% | 217.0 | 复用了 `physical_reconstructor`，比 `learned` 快 2× |

### 2.3 Suite 3：`Gate 2 Full200 v6` 稳态 GPU CUDA Event 细项（ms）

| 倍率（分辨率） | `predict` 总计 | `v4_pga_net_forward` | `v4_arm_features` (×2) | `estimate_bg_B1` | `spatial_v4_gpu` | `decode_v3` | `build_phys_4ch` | 峰值 VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CF2` (`1024×1280`, 80层) | **807.5** | **571.6** (70.8%) | 53.8 | 74.8 | 18.5 | 4.2 | 0.5 | 8,182 MB |
| `CF3` (`1024×1280`, 80层) | **801.6** | **571.9** (71.3%) | 53.6 | 73.3 | 15.0 | 4.6 | 0.5 | 8,460 MB |
| `CF4` (`1024×1024`, 160层) | **702.0** | **457.2** (65.1%) | 93.1 | 62.0 | 28.5 | 6.7 | 0.6 | 7,338 MB |
| `M8X` (`1024×1024`, 160层) | **705.8** | **456.4** (64.7%) | 95.5 | 64.3 | 29.4 | 4.1 | 0.6 | 7,792 MB |

---

## 3. 冻结基准与自动化回归门禁

所有参考产物已写入 `frozen_reference/` 并通过 [sw00_verify_regression.py](file:///E:/processing%20program/holoresnet_studio/benchmarks/sw00_baseline/sw00_verify_regression.py) 自检（全部 **`0.000e+00`**）：
- [gate2_full200_reference.npz](file:///E:/processing%20program/holoresnet_studio/benchmarks/sw00_baseline/frozen_reference/gate2_full200_reference.npz) + [gate2_full200_reference.json](file:///E:/processing%20program/holoresnet_studio/benchmarks/sw00_baseline/frozen_reference/gate2_full200_reference.json)（4 倍率 `candidates` + `focus_attn_map`）
- [mgcf4_12f_learned_particles_ref.csv](file:///E:/processing%20program/holoresnet_studio/benchmarks/sw00_baseline/frozen_reference/mgcf4_12f_learned_particles_ref.csv)（`4,104` 行）
- [mgcf4_12f_particles_particles_ref.csv](file:///E:/processing%20program/holoresnet_studio/benchmarks/sw00_baseline/frozen_reference/mgcf4_12f_particles_particles_ref.csv)（`4,160` 行）

---

## 4. Phase 1（`SW-01`）数据驱动精确打击路线

按单位开发投入的提速 ROI 排序，Phase 1 只打真正的 Top-3 瓶颈：

1. **打击 #1（覆盖 `learned` 78.8% + `particles` 29.6%）：`core_cpp`（C++17 + OpenMP + `pybind11`）重写 `contour_metrics` / `segment_seeded_body` / `_fourier_4x_subpixel_metrics`**
   - 用手写可分离高斯核 + 快速连通域/填洞 + `std::nth_element` 替代 29 万次 `scipy.ndimage` & 60 万次 `np.median` Python 调度，OpenMP 按颗粒外层并行；小块 4× 亚像素零填充改用轻量 FFT / PocketFFT C++ 或 GPU 批处理。
   - **预期效果**：`measure_contours` `14.39 s/帧 → <= 0.40 s/帧`（**~35×**）；`measure_at_focus` `2.99 s/帧 → <= 0.35 s/帧`。
2. **打击 #2（覆盖 `particles` 47.7%）：GPU 批处理重写 `FocusScorer.score` + 消除 14,346 次 CuPy `.get()` 同步 D2H 拷贝**
   - 将粗扫与精扫的 ROI 评分全留在 GPU 显存内批量计算，仅把最终 `1D` 焦点曲线回传 CPU，并合并同深度多颗粒传播批。
   - **预期效果**：`search_point_focus` `4.13 s/帧 → <= 0.35 s/帧`（**~12×**）。
3. **打击 #3（低成本顺手收益）：帧级 LRU 读图缓存 + 复用传播器 + 后台线程异步 PNG 编码**
   - 消除每帧重复读 9 张参考帧的 `132` 次磁盘 I/O（`~84 ms → ~8 ms/帧`），隐藏 `235 ms/帧` PNG 写盘，复用复数频谱做 `ALL_FOCUS`。
4. **综合预期（Phase 1 完工，尚未动 Phase 4 TensorRT 前）**：
   - `learned` 稳态：**`17.14 s/帧 → ~1.4–1.8 s/帧`**（**~10× 提速**，达成 `< 2.0 s` 门禁！）
   - `particles` 稳态：**`8.68 s/帧 → ~1.4–1.7 s/帧`**（**~5.5× 提速**，达成 `< 2.0 s` 门禁！）
   - （Phase 4 若再把 `v4_pga_net_forward` 的 `456–572 ms` 用 TensorRT FP16/BF16 压到 `~120–180 ms`，整帧可进一步冲进 **`< 0.6–0.8 s/帧`**！）
