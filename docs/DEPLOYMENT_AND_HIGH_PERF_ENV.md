# HoloResNet Studio 部署指南与高性能开发环境清单

> 适用对象：实验室测试人员、科研使用者、C++/CUDA/全栈开发组员  
> 当前基线版本：**HoloResNet Studio v1.5.0**（内置 `TRAIN-010 Plan B` 3 变体 + `Ortho-DualPGA` + `Clean-LogPOD4` + `v5 Phys`、`ALGO-003 LP-SRV v2`、`ALGO-004 v2` 融合 CUDA 精对焦、`ALGO-005 S3 v2` 32 线程 C++17/OpenMP 形态学定径、批量自动化燃烧片段套件及显存自适应调度）

---

## 一、快速部署指南（面向测试与科研使用）

### 1.1 最低与推荐硬件配置（内置全自动显存分档）

| 项目 | 最低可用（笔记本 / 中小显存卡） | 推荐配置（50–300 帧高频批处理） |
|---|---|---|
| **GPU** | NVIDIA RTX 2060 / 3060 / 4060 (`>= 8 GB` VRAM；自动切换省显存档与 OOM 降批保护) | NVIDIA RTX 3090 / 4090 / 5090 (`24 GB+` VRAM) |
| **CPU** | 8 核 16 线程（支持 AVX2） | 16 核 32 线程（OpenMP 定径线性扩展） |
| **内存** | 32 GB RAM | 64 GB RAM |
| **磁盘** | 20 GB 可用空间（SSD） | NVMe SSD（存放实验全息图与 Parquet/ALL_FOCUS 结果） |
| **系统** | Windows 10/11 64-bit（或 Ubuntu 22.04+ Linux 仅 Web 模式） | Windows 11 64-bit + NVIDIA 驱动 `>= 560`（RTX 50 系需 `>= 572`） |

> **自动显存自适应（`core_cpp/gpu_vram_profile.py`）**：
> - `>= 20 GiB`（RTX 3090/4090/5090 等）：全幅强度传播 `batch=24`、复场精聚焦 `batch=8`、PyTorch 缓存水线 `12 GiB`（满血吞吐）；
> - `14–19 GiB`（RTX 4080/5080/4070 Ti Super 等）：`batch=16 / 6`，水线 `40%` 总显存；
> - `10–13 GiB`（RTX 3060 12G / 4070 12G 等）：`batch=12 / 4`，水线 `25%` 总显存；
> - `<= 9 GiB`（RTX 4060 / 3060 Ti / 2080 8G 等）：`batch=6 / 2`，每次网络前向后立即释放 PyTorch 缓存供 CuPy 使用，并内置 CuPy/PyTorch OOM 自动半批重试；
> - `SM >= 8.0`（RTX 30/40/50）自动使用 `bfloat16`，`SM 7.x`（RTX 20 / T4 / V100）自动降级 `float16`。
> - **关键规则**：单张 GPU 同时只允许跑 **一个重推理/训练进程**。后端已内置 `SingleGPUJobManager` 串行队列自动保护。

---

### 1.2 三步标准部署（Windows 推荐流程）

#### 前置软件（仅需安装一次）
1. **Git >= 2.36**（本仓库采用 GitHub SHA-256 对象格式，旧版 Git < 2.29 不兼容；含 Git Bash / Windows 凭证管理器）
2. **Python 3.12（64-bit）**（勾选 `Add python.exe to PATH`）
3. **Visual Studio 2022 Build Tools**（仅需勾选工作负载：**“使用 C++ 的桌面开发”**，用于编译 `core_cpp` C++17/OpenMP 扩展，约 `3.5–4.5 GB`）
4. **CMake >= 3.20**（勾选添加到系统 PATH）
5. **Node.js 20/22 LTS**（用于构建 React 前端；如仅使用预编译 `dist/` 可省略）
6. *(仅桌面端 `.exe` 打包需要)* **Rust / Cargo**（`winget install Rustlang.Rustup`）+ Windows 自带 WebView2 Runtime

#### 一键部署脚本
```powershell
# 1. 拉取仓库（自包含 runtime_bundle 核心代码、3 套权重与标定模板，共 ~22 MB）
git clone https://github.com/mduan206/holography-studio.git holoresnet_studio
cd holoresnet_studio

# 2. 按本机显卡架构选择 CUDA Profile 一键初始化：
#    - RTX 5090 / 5080 (Blackwell, sm_120): -CudaProfile cu128
#    - RTX 3090 / 4090 / 4080 (Ampere/Ada): -CudaProfile cu124
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1 -CudaProfile cu128

# 如需同时编译原生 Windows 桌面客户端 holoresnet-studio.exe，追加 -BuildDesktop：
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1 -CudaProfile cu128 -BuildDesktop
```

#### 三种启动模式
```powershell
# 模式 A：原生 Tauri 桌面端（双击 desktop\src-tauri\target\release\holoresnet-studio.exe 亦可）
# 启动时自动拉起本地 FastAPI 8765 后端，关闭窗口时自动回收后台进程
powershell -ExecutionPolicy Bypass -File .\launch_studio.ps1

# 模式 B：本地浏览器模式（访问 http://127.0.0.1:8765）
powershell -ExecutionPolicy Bypass -File .\launch_studio.ps1 -WebOnly

# 模式 C：实验室局域网共享模式（一台 GPU 服务器部署，全组员浏览器访问 http://<服务器IP>:8765）
powershell -ExecutionPolicy Bypass -File .\launch_studio.ps1 -WebOnly -Lan -Port 8765
```

---

### 1.3 环境变量与跨机器路径配置

软件默认优先使用仓库内置的 `runtime_bundle/`，组员机器**无需复制旧版 `E:\processing program\depth reconstruction` 目录**。可通过环境变量自定义数据盘路径：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `HOLORESNET_LAB_DATA_ROOT` | `E:\Lab_data`（不存在则退回仓库根目录） | 点击「选择被测目标」文件浏览器默认打开目录 |
| `HOLORESNET_PROC_DATA_ROOT` | `E:\Proc_data`（不存在则退回 `studio_data/`） | 点击「保存结果/导出图件」默认保存目录 |
| `HOLORESNET_STUDIO_DATA_DIR` | `<repo>\studio_data` | DuckDB 元数据库 (`studio.duckdb`) 与任务输出目录 (`runs/`) |
| `HOLORESNET_CALIBRATION_ROOT` | `E:\Proc_data\标定结果文件夹`（自动回退内置 `runtime_bundle/calibrations`） | `lens_calibration.json` 扫描目录 |
| `HOLORESNET_DEPTH_RECON_ROOT` | `<repo>\runtime_bundle\depth_reconstruction` | 高级覆盖：指向外部 `depth reconstruction` 开发目录 |
| `HOLORESNET_ZSLICE_CACHE` | `8` | GPU 复数频谱 LRU 缓存帧数（每帧 1280×1024 约占 45 MB 显存；8–12 GB 显卡可调为 `4`） |
| `HOLORESNET_GPU_VRAM_GIB` | *(自动检测)* | 可选覆盖显存档位（如填 `8` / `12` / `16` / `24`，用于模拟或强制切换省显存批大小） |
| `HOLORESNET_STUDIO_PORT` | `8765` | 后端监听端口 |

---

### 1.4 部署完成后的自检命令

```powershell
$Py = ".\.venv\Scripts\python.exe"

# 1. 验证 GPU、PyTorch 与 CuPy
& $Py -c "import torch, cupy; print('PyTorch:', torch.__version__, torch.cuda.get_device_name(0)); print('CuPy:', cupy.__version__)"

# 2. 验证 C++17 + OpenMP 原生核与 0.00e+00 数值一致性（纯 CPU，耗时 < 2s）
& $Py .\core_cpp\tests\test_contour_parity.py

# 3. 验证融合 CUDA FastFocusScorer 核一致性（需 GPU 空闲）
& $Py .\core_cpp\tests\test_gpu_focus_parity.py

# 4. 验证后端防标定失配守护单元测试（纯 CPU，耗时 ~2s）
& $Py -m pytest .\backend\tests\test_calibration_mismatch_guard.py -v
```

---

## 二、如果要按照「高性能编写」的要求，还需要什么开发环境？

目前 HoloResNet Studio 已完成 **Phase 1–3.5** 的工程加速（将单帧端到端耗时从原型 `17.14 s/帧` 压至 `1.85 s/帧`，总提速 `8–9×`），但距离“工业级极致高性能（目标 `coarse_ms: 390–750 ms → <= 120–250 ms`、全流程 `< 0.6 s/帧`、`ALGO-004/005` C++/CUDA 化、跨机独立安装包）”仍存在下一阶段（Phase 4）的原生开发缺口。

以下按 **4 个性能工程层级** 明确列出**已有环境** vs **继续做高性能开发还需要补充安装的开发环境**：

### 2.1 分层开发环境对照表

| 层级 | 优化目标与适用场景 | 当前已具备 | 若按高性能要求开发，**还需要补充的开发环境** | 预计磁盘占用 |
|---|---|---|---|---|
| **L1：Python 科学运行时** | 调度编排、DuckDB/Parquet、PyTorch/CuPy GPU 推理 | Python `3.12.14`、`torch 2.11+cu128`、`cupy 14.2`、`duckdb 2.0`、`pyarrow 27` | 生产隔离已完备；建议补 `line_profiler` / `py-spy` / `scalene` 用于 Python 侧微秒级热点定位 | `< 100 MB` |
| **L2：C++17 / OpenMP / SIMD 原生内核** | 轮廓定径、连通域、`ALGO-005` 亚像素 FWHM 与分水岭 C++ 化、多核并行图像处理 | **VS 2022 Build Tools (MSVC 19.44)**、**CMake 4.5**、**Ninja**、`pybind11 3.1` (`/O2 /arch:AVX2 /openmp`) | 1. **OpenCV C++ 开发包**（`vcpkg install opencv4:x64-windows`）与 **Eigen3 / pocketfft / FFTW3**（用于把 `ALGO-005` 的 `cv2.watershed` / `GaussianBlur` / `2×` 插值与 `ALGO-003` 的形态学统计全部下沉到无 GIL C++17）<br>2. **LLVM / Clang-cl + OpenMP 5.x**（可选：MSVC 默认停留在 OpenMP 2.0 规范，Clang/Intel oneAPI 支持更强 SIMD 自动向量化与 `#pragma omp simd`）<br>3. **Windows Performance Analyzer (WPA) / Intel VTune / Tracy Profiler**（定位线程负载均衡、L1/L2 Cache Miss 与内存带宽瓶颈） | `~2.5 GB` |
| **L3：独立 CUDA C++ & TensorRT FP16/INT8 极限加速** *(Phase 4 核心缺口)* | 1. 将 `v4 Dual-PGA` / `v5` 神经网络导出 **TensorRT FP16**（`coarse_ms: 700ms → <= 150–250 ms`）<br>2. 编写融合 `.cu` CUDA 核（把 `FP-Poly` + `Tenengrad` + `bg_phys_4ch_s2` + `ALGO-004 ToG/GoG/Dubois` 全部零拷贝融合进单次 cuFFT 流水线）<br>3. 消除 Python-GPU 调度与 D2H 同步开销 | 仅有 `nvidia-*` pip runtime wheel 与 CuPy NVRTC JIT（**本机当前无 `nvcc` 完整 SDK，无 TensorRT，无 Nsight 剖析工具**） | 1. **NVIDIA CUDA Toolkit 12.8+**（含 `nvcc` 编译器、cuFFT/cuBLAS/Thrust/CUB C++ 头文件，支持 `sm_86 / sm_89 / sm_120` PTX 多卡前向兼容）<br>2. **NVIDIA TensorRT 10.x SDK** + Python 包 `onnx`, `onnxsim`, `onnxruntime-gpu`, `tensorrt`（目标机首次启动本地编译 `.engine` 缓存，保留 PyTorch 自动回退）<br>3. **NVIDIA Nsight Systems (`nsys`) + Nsight Compute (`ncu`)**（GPU Kernel 占用率、Warp Stall、显存合并访存与 CUDA Stream 并发流水线剖析的**唯一黄金标准工具**）<br>4. *(可选，若做纯 C++ 脱离 Python 服务)* **LibTorch C++ (CUDA 12.8)** 或 **Triton Inference Server** | `~6–8 GB` |
| **L4：前端 60FPS 渲染与跨机安装包分发** | WebGL2 零拷贝渲染、Three.js 万级颗粒 Instancing、一键 Windows `.msi/.exe` 安装包 | **Node.js 26 LTS**、**Rust/Cargo 1.101**、Tauri v2 (`holoresnet-studio.exe`) | 1. **NSIS / WiX Toolset v3+**（运行 `cargo tauri build` 生成带桌面快捷方式与卸载程序的实验室标准安装包）<br>2. **Chrome DevTools Performance / Spector.js**（剖析 WebGL2 Shader 与 Three.js Draw Call）<br>3. *(可选)* **Playwright / Vitest**（前端自动化回归测试与截图比对） | `~0.5 GB` |

### 2.2 高性能编码强制工程规范（组员开发必须遵守）

1. **先剖析、后优化（Profile-Driven）**：任何优化提交前必须提供 `cProfile` / `nsys` / CUDA Event 计时对比（参考 `benchmarks/sw00_baseline/`），禁止凭感觉重写 `< 1%` 耗时的伪瓶颈。
2. **零误差或有界误差门禁（Parity Gate）**：
   - CPU 算法移植到 C++/OpenMP：必须满足 `max_abs_diff <= 1e-4`（优先逐位一致 `0.000e+00`），关闭 `allow_tf32=False` 验证参考对齐。
   - GPU 推理切到 TensorRT FP16：必须在 `Full200 v6 (TEST402 / LOWDN48)` 上验证 `cov6_350` 退化 `<= 0.15 pp` 且保留 PyTorch 回退路径。
3. **跨显卡 PTX 兼容性**：严禁将 CUDA 编译架构写死为仅 `sm_120`（RTX 5090）；CMake 须配置 `CMAKE_CUDA_ARCHITECTURES "86;89;120-virtual"` 以覆盖实验室 RTX 3090 / 4090 / 5090；TensorRT `.engine` 文件绝不可跨卡分发，必须在目标机首次运行本地构建并缓存到 `studio_data/trt_cache/`。
4. **Windows 内存与线程安全**：
   - 严禁在 Windows 上对 `1024×1280` 图像开多 `ProcessPoolExecutor`（会触发虚拟内存 OOM 与显存上下文重复初始化）；必须用 **单进程 GPU 流水线 + C++ OpenMP 线程池共享内存**。
   - 严禁在热循环内逐颗粒调用 `.cpu()` / `.get()` 同步 D2H 拷贝；必须先在 GPU 端批处理聚合后一次性批量回传。
   - 所有可训练/推理网络严禁引入 `BatchNorm`（`batch=1` 会漂移）。
