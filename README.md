# HoloResNet Studio

高性能数字全息颗粒三维定位、复数波前精聚焦、全形态定径与可解释诊断科研软件平台（**C++17 / OpenMP / CUDA + FastAPI / DuckDB / Parquet + React / TypeScript / WebGL2 / Three.js / ECharts + Tauri v2**）。

> `runtime_bundle/` 包含六个当前推理管道及 `CF2 / CF3 / CF4` 标定。默认模型为 PlanB-Selective，另有 PlanB-Nested、PlanB-SelfSup、Clean-LogPOD4、Ortho-Dual-PGA 和 v5 Phys。旧模型名称仍支持提交兼容。软件审查结果、修复边界、回归命令和恢复方法见 [SW-QA-001 交接](docs/SW-QA-001_REPAIR_HANDOFF.md)。

---

## 历史 v1.2 算法进展（Track A → Track C）

| 模块代号 | 核心算法能力 | 已验证收益 | 软件内入口 |
|---|---|---|---|
| **`HoloResNet v5`** *(v1.2 默认)* | `MultiMagPhysV5Net (step100 EMA)` + `B4_LogBand` + **可平移 5 cm 加密带 / 双带拼接** + 复数脊度干 & 正交条形卷积 | `VAL408 = 84.173`, 5 cm 带 `CF4=86.73% / M8X=74.40%` 且轴向中位误差腰斩 (`0.23–0.28 mm`)；实拍 `Case_1 [50,100]+A3c+S3v2` 有效定径率 **`96.3%`** | 模型管道默认项 + 左侧「v5 深度工作带」选择器 |
| **`v4 Dual-PGA`** | `v4_dual_pga (step400 EMA) + decode_v3`（冻结基线） | `TEST402 mean4 = 82.81%`, `LOWDN48 = 53.13%`, 全 7 组 `slot_gain > 0` | 模型管道可选切换 |
| **`ALGO-003`** | 大颗粒防烟炱物理复查器 **`LP-SRV v2`**（`>= 100 μm`） | `Mg_CF3_30` `SMD 164.5 → 100.2 μm`, `TEST402 TPR=97.2%`, `MgCF4 0/24` 误拒 | 左侧开关 + 2D 洋红虚线叠层 + Panel 4 诊断卡 |
| **`ALGO-004`** | 无截断全幅复数波前级联精对焦 **`A3c`**（`ToG/GoG → Dubois-Tenengrad`, `0–100 mm`） | 对比旧物理扫焦 `med \|ez\|` 降 **`3.4×`** (`0.400 → 0.117 mm`), `P90` 降 **`7.3×`** (`5.669 → 0.780 mm`) | `particles` 模式默认开启 |
| **`ALGO-005`** | 全形态亚像素复场 FWHM 分割定径 **`S3 v2`** | 有效定径率 **`83.4% → 95.7%`**, `Feret` 误差降 `2.1×`, 扭曲液丝 `<=20%` 达标率 `13.8% → 60.3%` | 随 `ALGO-004` 默认开启 |
| **高保真定径** | `learned` 模式 `2×` 补零全幅角谱定径 + `±3 px` 暗核微对中 | 消除大景深（`z > 55 mm`）`128×128` 裁片截断黄框失效（有效率 `65.5% → 89.0%`） | 默认开启（可关闭对齐历史基线） |
| **密集场解锁** | Phase A/B 置信度门限 **`K = 600`** 解锁（`b5_score_threshold`） | 突破实拍密集燃烧帧 `K=350` 截断上限，`LOWDN48 K600` 召回 `+8.7 pp` | 左侧「密集场解锁 K=600」开关 |
| **3D 追踪与复核** | Three.js 等比例球体 + 物理标尺 + 匈牙利 3D 轨迹测速 + 人工加密复查 / 删除 / 框选复算 | 实时计算 `track_id`、`v(x,y,z)`、`ΔD / dD/dt` 及单粒 `0.05 mm` 复检 | 3D 视窗 & 2D 聚焦诊断面板 |

> `HoloResNet v5`（`TRAIN-007`）已完成验证并正式内置为 v1.2 默认模型，全面兼容 `ALGO-003/004/005`、可解释诊断热图与 3D 轨迹追踪。

---

## 文档导航

- **部署指南与高性能开发环境清单**：[docs/DEPLOYMENT_AND_HIGH_PERF_ENV.md](docs/DEPLOYMENT_AND_HIGH_PERF_ENV.md)
- **组员测试与二次开发交接文档**：[docs/TEAM_HANDOFF_TESTING_AND_DEV.md](docs/TEAM_HANDOFF_TESTING_AND_DEV.md)

---

## 快速启动（Windows）

```powershell
# 1. 首次部署：一键安装 Python 环境、编译 C++17/OpenMP 核、构建前端（RTX 3090/4090 请改用 -CudaProfile cu124）
powershell -ExecutionPolicy Bypass -File ".\setup_env.ps1" -CudaProfile cu128

# 2. 启动桌面端（若已加 -BuildDesktop 编译 .exe）或本地 Web 模式
powershell -ExecutionPolicy Bypass -File ".\launch_studio.ps1"

# 3. 局域网共享模式（同网段组员直接通过浏览器访问 http://<本机IP>:8765）
powershell -ExecutionPolicy Bypass -File ".\launch_studio.ps1" -WebOnly -Lan -Port 8765
```
