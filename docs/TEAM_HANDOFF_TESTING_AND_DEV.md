# HoloResNet Studio 组员测试与开发交接文档

> **文档版本**：v1.1（2026-12-27）  
> **维护轨道**：Track C（科学软件工程与 C++/CUDA 加速），同步接入 Track A 最新已验收算法进展  
> **适用对象**：接手本软件测试、性能优化、新算法接入与前端/桌面端迭代的实验室组员

---

## 1. 系统整体架构与目录职责

```text
holoresnet_studio/
├── runtime_bundle/                 # [自包含只读推理包 ~20.5 MB] 组员 clone 即跑
│   ├── depth_reconstruction/       # 冻结核心推理源码 + ALGO-003/004/005 + 3 套权重 (SHA-256)
│   │   ├── holoresnet_b5_weights/  # v4_dual_pga_step400_ema.pt / v4_raw_only / b5_step600
│   │   ├── complex_physical_focus.py   # ALGO-004: 无截断全幅复数波前级联精对焦 (A3c)
│   │   ├── morph_contour_sizing.py     # ALGO-005: 全形态亚像素 FWHM 分割定径 (S3 v2)
│   │   ├── large_particle_soot_review.py # ALGO-003: 大颗粒防烟炱物理复查器 (LP-SRV v2)
│   │   ├── pod_attention_worker.py     # 主批处理调度核
│   │   └── holography_core/            # 角谱传播、基底追踪与轮廓基础库
│   ├── combustion foc/hybrid_ablation/ # v4/v3 网络定义与 B1/B4/B5 背景降解方法
│   └── calibrations/               # 内置 CF2 / CF3 / CF4 镜头标定 JSON 模板
├── core_cpp/                       # [Phase 1 高性能计算核心]
│   ├── src/{contour_core.hpp,contour_core.cpp,fft2d.hpp,bindings.cpp} # C++17 + OpenMP + AVX2
│   ├── gpu_focus_scorer.py         # CuPy 融合 CUDA 核 (FastFocusScorer / 批量角谱传播 / ALL_FOCUS)
│   ├── accelerated_pipeline.py     # 零侵入内存热补丁 + FULLFRAME_SIZING_CTX + LRU 读图缓存
│   ├── build_core.ps1              # 一键 MSVC + CMake + Ninja 编译脚本
│   └── tests/                      # 单元数值一致性门禁 (test_contour_parity / test_gpu_focus_parity)
├── backend/                        # [Phase 2 FastAPI + DuckDB/Parquet 后端]
│   ├── config.py                   # 环境变量与自包含路径解析
│   ├── schemas.py                  # Pydantic v2 全接口契约（含 ALGO-003/004/005 与 K=600 参数）
│   ├── inference_engine.py         # WarmModelRegistry 热模型池 + 只读诊断 hook + 断点续传
│   ├── zslice_service.py           # GPU 复数谱 LRU 缓存（<10 ms 实时 z 切片 & 聚焦曲线 & ROI 复算）
│   ├── tracking.py                 # 匈牙利 3D 时序轨迹匹配、速度与粒径演变动力学
│   ├── storage.py                  # DuckDB 事务库 + Parquet 列式导出 + 人工复核/删除状态管理
│   ├── job_manager.py              # 单卡串行队列（排队/暂停/取消/续传/标定前置校验/WS 遥测）
│   ├── app.py                      # REST + WebSocket 路由、文件浏览器对话框、SPA 静态托管
│   └── tests/                      # 后端全栈与回归测试套件
├── frontend/                       # [Phase 3 React 19 + TS + WebGL2 + Three.js + ECharts]
│   └── src/components/
│       ├── TopBar.tsx              # 顶部状态栏（GPU/显存/模型热缓存/一键释放显存）
│       ├── JobSidebar.tsx          # MATLAB 浅色蓝白任务配置（E:\Lab_data 选择器 + 算法开关 + 队列）
│       ├── WebGL2HologramViewer.tsx# Panel 1 & 2: 60FPS WebGL2 2D 查看器、z 滑块、诊断热图、手动框选复算
│       ├── FocusCurvePanel.tsx     # Panel 4: 单粒子聚焦曲线、LP-SRV 诊断卡、加密复查/删除/确认
│       ├── ParticleCloud3D.tsx     # Panel 3: Three.js 等比例球体、3D 物理标尺、筛选条、轨迹测速
│       └── AnalyticsPanel.tsx      # Panel 5: 多批次 N-PDF/V-PDF/CDF 对比与 300DPI PNG/SVG/CSV 导出
├── desktop/src-tauri/              # [Tauri v2 原生 Windows 客户端] 自动拉起并回收 8765 后端
├── benchmarks/                     # SW-00 剖析脚本、SW-01 加速对比与回归校验脚本
├── docs/                           # 本文档与部署/高性能开发环境文档
├── setup_env.ps1                   # 一键部署脚本
├── launch_studio.ps1               # 一键启动（桌面端 / Web / 局域网）
└── requirements.txt                # Python 依赖清单
```

---

## 2. 已融合算法能力与参数使用指南

| 功能开关（前端任务栏） | 对应 API 字段 | 默认值 | 原理与推荐场景 |
|---|---|---|---|
| **推理模型管道** | `pipeline` | `holoresnet_v4_dual_pga` | 默认用 `v4 Dual-PGA (step400 EMA)`（9 参考帧动态门控）；单帧孤立图选 `v4_raw_only`；论文历史对照选 `b5` |
| **聚焦模式** | `physical_focus.mode` | `learned` | `learned`：网络直出三维深度（最快，约 `1.85 s/帧`）；`particles`：启动物理精对焦（最高轴向与定径精度） |
| **最高保真全幅角谱定径** | `high_fidelity_sizing` | `true` | `learned` 模式下使用与 `ALL_FOCUS` 同源的 `2×` 补零全幅角谱批量传播（`0.10 mm` 分桶 + `±3 px` 暗核对中），彻底修复 `z > 55 mm` 深景深黄框失效；仅做 SW-00 历史基线回归时需关闭 |
| **复数波前级联精对焦 (`ALGO-004 A3c`)** | `complex_physical_focus` | `true` | `particles` 模式生效；全幅洁净复数波前 `ToG/GoG → Dubois-Tenengrad` 级联精焦（默认覆盖 `0–100 mm`），中位轴向误差 `0.117 mm`、P90 误差降 `7.3×` |
| **全形态亚像素 FWHM 分割 (`ALGO-005 S3 v2`)** | `morph_contour_sizing` | `true` | 随 `ALGO-004` 生效；去除圆球偏置，支持球体/团聚体/弯曲液丝，有效定径率 `83.4% → 95.7%` 并向 `LP-SRV v2` 零盲区直出大颗粒掩膜 |
| **大颗粒防烟炱物理复查 (`LP-SRV v2`)** | `large_particle_soot_review` | `true` | `ALGO-003`；仅复查 `D >= 100 μm` 大候选，结合不透明度/外暗比/尺度膨胀比/轴向 Tenengrad 峰清除浓烟炱假大颗粒，2D 画面可用洋红虚线查看被剔除目标 |
| **密集场解锁 `K=600`** | `max_particles_per_frame=600` + `b5_score_threshold=0.20` | `false` (`K=350`) | 实拍高浓度燃烧帧（如 CF4 羽流）默认 `K=350` 会触顶截断；勾选后放开至 `600` 候选池并按置信度门限（推荐 `0.20`）筛选 |

---

## 3. 组员测试验收 Checklist（QA 清单）

请在 GPU 空闲时，按以下 4 组用例逐项测试并记录结果：

### 3.1 单元测试与数值回归门禁（每次改代码必跑）
- [ ] **C++17/OpenMP 定径一致性**：`python core_cpp/tests/test_contour_parity.py` → 面积/等效径/Feret/圆形度 `max_abs_diff = 0.00e+00`，质心 `<= 1e-12`。
- [ ] **CUDA 聚焦核一致性**：`python core_cpp/tests/test_gpu_focus_parity.py` → `max_abs_diff <= 1e-7`。
- [ ] **光学组-标定文件防失配守护**：`pytest backend/tests/test_calibration_mismatch_guard.py -v` → PASS（失配返回 HTTP `400`）。
- [ ] **旧基线端到端回归（12 帧 `MgCF4`，需有测试数据）**：`pytest backend/tests/test_phase2_backend.py -v -s` → `learned` (`4,104` 粒 / `1,436` 定径) 与 `particles` (`4,160` 粒 / `756` 定径) 均 `0.000e+00` PASS；热 `z` 切片均值 `< 80 ms`；断点续传 `2/6 → 6/6` PASS。
- [ ] **`LP-SRV v2` 端到端烟炱测试（需 `Mg_CF3_30` 数据）**：`pytest backend/tests/test_algo003_lpsrv_e2e.py -v -s` → `D50` 无漂移，`SMD` 显著下降且 7 列诊断字段齐全。

### 3.2 新增算法特性专项测试（重点测 v1.1 改动）
- [ ] **`ALGO-004 + ALGO-005` 联测**：选 `particles` 模式 + 勾选 `ALGO-004 A3c` & `ALGO-005 S3 v2`，跑 3–12 帧实测火焰数据：
  - 核查 `run_manifest.json` 中 `local_focus.method == "complex_cascade_tog_dubois"`、`diameter_method == "complex_morph_s3v2_on_clean_complex_plane"`、`z_extent_mm == 100.0`。
  - 核查弯曲液丝/团聚体与深景深（`60–95 mm`）颗粒的绿框定径率明显高于旧模式，且无内存/显存泄漏。
- [ ] **密集场 `K=600` 解锁测试**：在颗粒极密的燃烧帧上分别以「默认 `K=350`」与「勾选密集场解锁 `K=600 (Conf >= 0.20)`」各跑一次，确认单帧检出数可突破 `350` 上限。
- [ ] **高保真定径 vs 历史基线切换**：在深景深帧上对比开启/关闭 `high_fidelity_sizing`，确认黄框（`measurement_valid=False`）大幅减少。

### 3.3 五大前端面板与桌面端交互测试
- [ ] **桌面端冷启动与回收**：关闭全部后台后双击 `holoresnet-studio.exe`，确认无需命令行即可连上 `127.0.0.1:8765`；关闭窗口后任务管理器中无残留 `python.exe` 占用 `8765` 端口。
- [ ] **目标选择与保存**：点击「被测目标」下拉菜单 → 在系统文件浏览器选择文件夹/多选帧，确认自动识别 `CF2/CF3/CF4` 并同步切换镜头标定；点击任务保存与图表保存，确认支持自由选目录导出 `CSV / Parquet / 300DPI PNG / SVG`。
- [ ] **Panel 1 & 2 (2D WebGL2 + 诊断叠层)**：拖动 `z` 滑块流畅无卡顿（延迟 `< 80 ms`）；切换 `alpha_pod / alpha_static / focus_attn` 叠层与洋红虚线「烟炱剔除」叠层；调整「置信度 ≥」滑块联动过滤粒子框与列表。
- [ ] **Panel 4 (单粒子聚焦曲线 + 人工复核 + 框选复算)**：连续点击 5 个不同粒子确认聚焦曲线正常刷新无空白；测试「存疑·0.05 mm 加密复查」、「删除·误识别（同步从 2D/3D/统计/导出消失）」、「2D 画布手动框选 ROI 复算入库」。
- [ ] **Panel 3 (3D 颗粒云与轨迹追踪)**：验证等比例球体、X/Y/Z 物理标尺刻度、空间/粒径/置信度范围滑块；点击「计算 3D 时序轨迹」验证 `track_id` 轨迹连线、速度 (`mm/s`)、`ΔD` 及动力学曲线导出。
- [ ] **Panel 5 (多批次统计对比)**：勾选 2 个以上任务进入统计页，切换 `N-PDF / V-PDF / CDF` 并导出 300 DPI PNG 与汇总 CSV。

---

## 4. 下一步开发任务 Backlog（供组员认领）

### P0：接入正在训练的新一代 **`HoloResNet v5` (`TRAIN-007`)**（预计很快冻结）
当前 Track A 正在训练 `HoloResNet v5`（可平移 5 cm 带 + 逐 slab `fp32` 复数角谱 + 4ch 复数脊度干 + 正交条形卷积 + 原生 `B4_LogBand + PGA`）。待 Track A 验收冻结 `v5_phys_step400_ema.pt` 后，按以下 **5 步标准化接入**：
1. 将冻结权重拷贝至 `runtime_bundle/depth_reconstruction/holoresnet_b5_weights/`，并在 `hybrid_release.py` 的 `ASSETS` 登记 SHA-256。
2. 将 `multimag_v5_phys/{v5_features.py,v5_model.py}` 拷贝至 `runtime_bundle/combustion foc/hybrid_ablation/multimag_v5_phys/`，在 `holoresnet_b5.py` 添加 `HoloResNetV5PhysDetector`。
3. 在 `backend/config.py` 的 `SUPPORTED_PIPELINES` 中追加 `"holoresnet_v5_phys"`。
4. 在 `backend/inference_engine.py` 的 `WarmModelRegistry` 注册 `WarmV5PhysDetector`（保留 `phys_rel_static` / `phys_rel_pod` 前向 hook 以自动复用 Panel 2 诊断热图）。
5. 在 `frontend/src/components/JobSidebar.tsx` 的 `PIPELINE_LABELS` 添加显示名，并可选增加「5 cm 偏离焦工作带 `[z_min, z_max]`」参数控件。

### P1：将 `ALGO-004` & `ALGO-005` 热点下沉至 C++17 / 融合 CUDA（Phase 4A）
- **现状**：目前 `ALGO-004 + ALGO-005` 走 PyTorch + OpenCV/SciPy Python 路径（单帧约 `4–6 s`，已快于旧 `A1` 但仍慢于 `core_cpp` 的 `1.9 s`）。
- **优化方向**：
  1. 在 `core_cpp/gpu_focus_scorer.py` 或独立 `.cu` 中，把 `complex_physical_focus.py::_score_both_complex` 的 `ToG/GoG` 排序与 `Dubois-Tenengrad` 写为批量 CUDA 核，消除每层逐颗粒 Python for-loop（预计 `ALGO-004` 耗时压降 `5×–8×`）。
  2. 将 `morph_contour_sizing.py` 的 2D 背景平面最小二乘拟合、滞后连通域与 `2×` 亚像素 FWHM 移植入 `core_cpp/src/morph_core.cpp`（32 线程 OpenMP 并行），保留 `max_abs_diff <= 1e-4` 回归门禁。

### P2：ONNX / TensorRT FP16 推理加速（Phase 4B）
- 目标：把 `v4_dual_pga` / `v5` 的 `coarse_ms` 从 `~400–750 ms` 压至 `<= 150–250 ms`。
- 关键实现：在目标机首次启动时由 ONNX 构建本机专属 `.engine` 存入 `studio_data/trt_cache/<gpu_arch>_<sha256>.engine`，若无 TensorRT 或验证偏差 `> 0.15 pp` 自动回退 PyTorch。

### P3：产品化与体验完善（Phase 4C）
- [ ] **Phase B 门控 FISTA `RESCUE` 救援分支**：仅对 `S3 v2` 失败（`r_s3 is None`）或极端低实心度（`solidity < 0.65`）的烟雾牵连颗粒启用弱 TV 门控 FISTA 复核（零伤正常颗粒）。
- [ ] **人工删除撤销（Undo）与复核标注导出**：在 2D 列表新增「显示已删除粒子 / 一键恢复」开关，支持将人工修正结果导出为微调标注 JSON 反馈给 Track A。
- [ ] **Windows NSIS 安装包**：基于 `desktop/src-tauri` 配置 `cargo tauri build` 生成一键安装器（内含 Python 嵌入式运行环境选项或安装向导）。

---

## 5. 关键踩坑记录（开发必读，避免重复踩雷）

1. **Windows PowerShell 5.1 语法**：不要在脚本中使用 bash 的 `&&` / `||`，改用 `;` 并检查 `$LASTEXITCODE`；执行 npm 时用 `npm.cmd` 避免 ExecutionPolicy 拦截。
2. **禁止污染冻结基线**：任何实验/修改都在 `holoresnet_studio` 分支内进行；严禁修改原工作站的 `E:\processing program\depth reconstruction\`、训练脚本或论文仓库。
3. **UI 风格一致性**：前端采用浅色 MATLAB 蓝白 Ribbon/Toolstrip 风格（`frontend/src/index.css` 中 `ml-*` 样式体系），新增控件请复用 `.ml-btn` / `.ml-input` / `.ml-select` / `.ml-check` / `.ml-tag`，避免混入暗黑主题或圆角卡片破坏整体工业感。
4. **React 闭包与 ECharts 生命周期**：
   - WebSocket 回调中访问当前选中的 `jobId` 必须走 `useRef`（避免闭包过期）；
   - ECharts 容器若在 `loading` 状态被卸载重建，渲染前必须检查 `chartInst.getDom() !== el` 并 `dispose()` 重建，否则图表永久空白。
5. **DuckDB 2.0 事务锁**：单连接写入前务必用 `.fetchall()` 消费完前序查询游标，避免触发 `ResourceInUseException`；跑测试时务必先设置 `HOLORESNET_STUDIO_DATA_DIR` 指向临时目录，防止锁死用户正式库 `studio_data/studio.duckdb`。
6. **大颗粒复查与标定护栏**：
   - `LP-SRV v2` 必须按物理粒径 `D >= 100 μm` 触发，严禁改成固定像素阈值（会误伤高倍率中小颗粒）；
   - 切换光学组（`CF2/CF3/CF4`）时必须同步重置 `lens_calibration`，防止跨组标定传入后端触发 `ValueError`。

---

## 6. 多人 Git 协作规范

- **`main` 分支**：保持随时可构建、可运行状态（提交前须通过 `core_cpp` 单元测试、`pytest` 守护测试、`npm run build`）。
- **功能开发分支命名**：`feat/<模块>-<简称>`（如 `feat/cuda-algo004-scorer`、`feat/v5-detector`）、`fix/<问题描述>`、`perf/<优化项>`。
- **严禁提交大文件**：`.gitignore` 已屏蔽 `.venv/`、`studio_data/`、`node_modules/`、`target/`、`*.pyd`、`*.duckdb`、`*.parquet`、实验原图（`*.bmp/*.tiff`）。除 `runtime_bundle/depth_reconstruction/holoresnet_b5_weights/` 内经批准的轻量冻结权重（`< 15 MB/个`）外，不要把原始全息图像或临时运行产物提交进仓库。
