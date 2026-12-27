# HoloResNet Studio (v1.1)

高性能数字全息颗粒三维定位、复数波前精聚焦、全形态定径与可解释诊断科研软件平台（**C++17 / OpenMP / CUDA + FastAPI / DuckDB / Parquet + React / TypeScript / WebGL2 / Three.js / ECharts + Tauri v2**）。

> **自包含仓库**：`runtime_bundle/` 已打包最小必需推理核心、`v4 Dual-PGA / v4 Raw-Only / B5` 三套冻结权重（带 SHA-256 强校验，约 `20.5 MB`）及 `CF2 / CF3 / CF4` 标准镜头标定文件，组员 `git clone` 后按部署文档即可独立运行。

---

## 本版融入的最新算法进展（Track A → Track C）

| 模块代号 | 核心算法能力 | 已验证收益 | 软件内入口 |
|---|---|---|---|
| **定型主干** | `HoloResNet v4 Dual-PGA (step400 EMA) + decode_v3` | `TEST402 mean4 = 82.81%`, `LOWDN48 = 53.13%`, 全 7 组 `slot_gain > 0` | 推理模型管道默认项 |
| **`ALGO-003`** | 大颗粒防烟炱物理复查器 **`LP-SRV v2`**（`>= 100 μm`） | `Mg_CF3_30` `SMD 164.5 → 100.2 μm`, `TEST402 TPR=97.2%`, `MgCF4 0/24` 误拒 | 左侧开关 + 2D 洋红虚线叠层 + Panel 4 诊断卡 |
| **`ALGO-004`** | 无截断全幅复数波前级联精对焦 **`A3c`**（`ToG/GoG → Dubois-Tenengrad`, `0–100 mm`） | 对比旧物理扫焦 `med \|ez\|` 降 **`3.4×`** (`0.400 → 0.117 mm`), `P90` 降 **`7.3×`** (`5.669 → 0.780 mm`) | `particles` 模式默认开启 |
| **`ALGO-005`** | 全形态亚像素复场 FWHM 分割定径 **`S3 v2`** | 有效定径率 **`83.4% → 95.7%`**, `Feret` 误差降 `2.1×`, 扭曲液丝 `<=20%` 达标率 `13.8% → 60.3%` | 随 `ALGO-004` 默认开启 |
| **高保真定径** | `learned` 模式 `2×` 补零全幅角谱定径 + `±3 px` 暗核微对中 | 消除大景深（`z > 55 mm`）`128×128` 裁片截断黄框失效（有效率 `65.5% → 89.0%`） | 默认开启（可关闭对齐历史基线） |
| **密集场解锁** | Phase A/B 置信度门限 **`K = 600`** 解锁（`b5_score_threshold`） | 突破实拍密集燃烧帧 `K=350` 截断上限，`LOWDN48 K600` 召回 `+8.7 pp` | 左侧「密集场解锁 K=600」开关 |
| **3D 追踪与复核** | Three.js 等比例球体 + 物理标尺 + 匈牙利 3D 轨迹测速 + 人工加密复查 / 删除 / 框选复算 | 实时计算 `track_id`、`v(x,y,z)`、`ΔD / dD/dt` 及单粒 `0.05 mm` 复检 | 3D 视窗 & 2D 聚焦诊断面板 |

> 注：新一代 **`HoloResNet v5`（`TRAIN-007`）** 目前正在训练验证中，代码与配置已为其预留 `holoresnet_v5_phys` 接入插槽，详见交接文档。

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
