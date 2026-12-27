# HoloResNet Studio · UI 重设计与打包长程交接文档

## 1. Mission, Scope & Track Boundaries
- **目标**：将 HoloResNet Studio（全息颗粒聚焦与可解释诊断科研工作台）从深色暗黑主题重设计为**仿 MATLAB R2025b 浅色工程蓝桌面风格**（直角/微圆角、1px 细分割线、深海蓝顶栏、Ribbon 工具条、白底论文级 ECharts），替换应用图标为 **Option B（工程蓝渐变底 + 3 层角谱切片 + 双锥激光聚焦 + 532 nm 焦核）**，并完成前端构建与 Tauri v2 独立发布版 `.exe` 打包。
- **边界（严禁触碰）**：
  - `E:\processing program\depth reconstruction\`（只读禁触）
  - `E:\processing program\holoresnet_studio\backend\` 推理核心（只读禁触）
  - 所有冻结数据集与模型权重（只读禁触）
- **当前状态**：已完成 UI 重设计、图标全套封装、前端构建、`1520×940` 真实渲染验收，以及 Tauri v2 独立发布版 `holoresnet-studio.exe` 重打包与二进制内嵌校验。

## 2. Locked Environment, Conventions & Hard Constraints
- **OS / Shell**：Windows 11，Windows PowerShell 5.1（不支持 `&&` / `||`，需用 `;` 与 `$LASTEXITCODE`）。
- **工具链绝对路径**（注意默认受限终端 PATH 可能不含以下目录，执行构建时需显式加入 `$env:Path`）：
  - Node.js / npm：`C:\Program Files\nodejs\node.exe`、`C:\Program Files\nodejs\npm.cmd`
  - Rust / Cargo：`C:\Users\admin\.cargo\bin\cargo.exe`（`cargo 1.101.0` / `rustc 1.101.0`；未安装 `cargo-tauri` 子命令，直接用 `cargo build`）
  - Python（含 Pillow 13.0.0 / NumPy 2.5.4 / Matplotlib 3.11.2）：系统 `python`；后端运行环境：`E:\processing program\holoresnet_studio\.venv\Scripts\python.exe`
  - Edge（用于无头截图验收）：`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`
- **视觉硬约束（用户已确认）**：
  - 尽量贴近用户提供的 MATLAB R2025b 浅色桌面风格，**少用圆角底框**（`0–2px` 直角边框 + `1px` 细线）。
  - 核心色板直接采样自 MATLAB R2025b：`--ml-navy: #014073`、`--ml-navy-focus: #083d71`、`--ml-tab-context: #1171be`、`--ml-toolstrip: #f5f5f5`、`--ml-header: #e6e6e6`、`--ml-figure: #f0f0f0`、`--ml-blue: #0072bd`。
  - 图标采用 **Option B**（工程蓝渐变底 + 3 层等轴测切片 + 聚焦光锥 + 532 nm 焦核）。

## 3. Chronological Technical Evolution & Negative Results
1. **提案阶段**：生成 3 套浅色工程蓝 UI 方向概念图与 3 套 App Icon 候选图（方案 A/B/C），并对比 Windows 11 浅色任务栏 64px / 32px 辨识度。
   - **Negative Result 1**：`generate_image`（`gemini-nano-banana-3`）在生成 Option B 时两次返回 HTTP 503 容量不可用；改用 Python 2× 超采样程序化渲染脚本（`render_icon_b_final.py`）实现零失真矢量级 PNG/ICO，且针对 16–48px 小尺寸专门加粗线条。
2. **用户选型**：用户上传 MATLAB R2025b 实机截图，要求尽量模仿 MATLAB 风格、减少圆角底框，并选定 Option B 图标。
3. **前端落地与实机渲染修微**：
   - 完成 `index.css`、`index.html`、`App.tsx` 与 6 个核心组件全面 MATLAB 化改造。
   - 首次 `1520×940` 无头 Edge 实机渲染发现 3 处排版瑕疵：`FocusCurvePanel` ECharts 绿标 `z=22.40` 与图例重叠、底部 `轴向深度 Z` 换行且输入框 `w-16` 截断 `22.4`、顶栏 330px 品牌区副标题截断。均已修复并二次截图确认零瑕疵。
4. **Tauri 打包关键负例修复**：
   - **Negative Result 2**：首次仅执行 `cargo build --release` 虽成功生成 `8,719,360` 字节 `.exe`，但 `tauri-build` 输出 `cargo:rustc-cfg=dev`，导致 `.exe` 未内嵌 `frontend/dist`（运行时会尝试连接 `127.0.0.1:5173`）。
   - **解决**：使用 `cargo build --release --features tauri/custom-protocol` 重新编译，成功内嵌全部 `frontend/dist` 静态资源与新 `icon.ico`。

## 4. Authoritative Results Ledger
- **前端构建验证**（`tsc && vite build`，2026-12-25）：
  - 退出码 `0`，耗时 `3.26s`，转换 `2144 modules`。
  - 产物：`dist/index.html`（`0.53 kB`）、`dist/assets/index-C-54B15K.css`（`27.30 kB`）、`dist/assets/index-dhTqsXYk.js`（`1,851.98 kB`）、`dist/app-icon.png`（`8,132 B`）、`dist/favicon.png`（`51,637 B`）。
- **桌面端 Tauri v2 构建与内嵌校验**（`cargo build --release --features tauri/custom-protocol`，2026-12-26）：
  - 退出码 `0`，耗时 `16.27s`。
  - 产物：`E:\processing program\holoresnet_studio\desktop\src-tauri\target\release\holoresnet-studio.exe`，大小 `9,273,344 B`（`8.84 MB`）。
  - 二进制检索确认：`has_app_icon=True`、`has_favicon=True`、`has_css_C54=True`、`has_js_dhTqs=True`；PE 提取图标确认显示 Option B（`32×32`）。
- **图标尺寸校验**（`desktop/src-tauri/icons/`）：
  - `icon.png`：`1024×1024 RGBA`（`282,005 B`）
  - `128x128.png`：`128×128 RGBA`（`20,266 B`）
  - `32x32.png`：`32×32 RGBA`（`2,708 B`）
  - `icon.ico`：内嵌 7 层 `[(16,16), (24,24), (32,32), (48,48), (64,64), (128,128), (256,256)] RGBA`（`92,700 B`）

## 5. Canonical Asset & Path Registry
- **主项目根目录**：`E:\processing program\holoresnet_studio\`
- **启动脚本**：`E:\processing program\holoresnet_studio\launch_studio.ps1`
- **已打包桌面端可执行文件**：`E:\processing program\holoresnet_studio\desktop\src-tauri\target\release\holoresnet-studio.exe`
- **桌面端图标目录**：`E:\processing program\holoresnet_studio\desktop\src-tauri\icons\`
- **Tauri 配置与入口**：
  - `E:\processing program\holoresnet_studio\desktop\src-tauri\tauri.conf.json`
  - `E:\processing program\holoresnet_studio\desktop\src-tauri\Cargo.toml`
  - `E:\processing program\holoresnet_studio\desktop\src-tauri\src\main.rs`
- **前端源码与产物**：
  - `E:\processing program\holoresnet_studio\frontend\index.html`
  - `E:\processing program\holoresnet_studio\frontend\src\index.css`
  - `E:\processing program\holoresnet_studio\frontend\src\App.tsx`
  - `E:\processing program\holoresnet_studio\frontend\src\components\{TopBar.tsx,JobSidebar.tsx,WebGL2HologramViewer.tsx,FocusCurvePanel.tsx,ParticleCloud3D.tsx,AnalyticsPanel.tsx}`
  - `E:\processing program\holoresnet_studio\frontend\public\{app-icon.png,favicon.png}`
  - `E:\processing program\holoresnet_studio\frontend\dist\`
- **备份与生成脚本（会话 scratch 目录）**：
  - 深色原版前端备份：`C:\Users\admin\.gemini\antigravity\brain\97b797ab-2d80-485d-b884-88025999aee4\scratch\backup_frontend_dark_v1\`
  - 旧深色图标备份：`C:\Users\admin\.gemini\antigravity\brain\97b797ab-2d80-485d-b884-88025999aee4\scratch\backup_icons_dark_v1\`
  - Option B 图标渲染脚本：`C:\Users\admin\.gemini\antigravity\brain\97b797ab-2d80-485d-b884-88025999aee4\scratch\render_icon_b_final.py`
  - `1520×940` 真实 UI 验收截图：`C:\Users\admin\.gemini\antigravity\brain\97b797ab-2d80-485d-b884-88025999aee4\verify_ui_matlab_1520x940.png`

## 6. Resolved Bugs & Non-Obvious Pitfalls
1. **Tauri v2 必须带 `--features tauri/custom-protocol`**：`desktop/src-tauri/Cargo.toml` 未默认声明 `custom-protocol` 特性；直接 `cargo build --release` 会触发 `cfg(dev)` 导致 `.exe` 访问 `devUrl (127.0.0.1:5173)` 而非内嵌的 `frontend/dist`。务必加 `--features tauri/custom-protocol` 编译。
2. **变更 `frontend/dist` 或 `icons/` 后强制重嵌**：必要时先执行 `cargo clean --release -p holoresnet-studio`（仅清理主 crate，不重编译依赖），再执行 `cargo build --release --features tauri/custom-protocol`。
3. **ECharts 紧凑高度防重叠**：`FocusCurvePanel` 中 `grid.top` 需保持 `>= 42`，图例 `left: 'center'`，`markLine.label.position` 设为 `'insideEndTop'`，避免峰值标注与图例或右轴名称碰撞。
4. **Windows 无头验证端口**：`frontend/src/api/client.ts` 在 `window.location.port === '5173'` 时走相对路径 `/api`，其余端口默认请求 `http://127.0.0.1:8765`（桌面端 `tauri://` / `tauri.localhost` 同样直连 `http://127.0.0.1:8765`）。

## 7. Open Decisions & Split-Ready Work Packages
- **WP-01（可选·桌面端联调微调）**
  - **Inputs**：用户实际运行 `launch_studio.ps1` 加载真实 MgCF4 12 帧后在 `3D 颗粒云视窗`、`多批次统计出图` 与 `诊断热图叠层` 中的视觉反馈。
  - **Goal**：按实机体验微调任何细节（如 3D 点大小默认值、工具条折叠断点、`Cargo.toml` 固化 `default = ["custom-protocol"]` 等）。
  - **Acceptance Gate**：`npm run build` 零报错 + `cargo build --release --features tauri/custom-protocol` 零报错 + `.exe` 二进制含最新 CSS/JS 哈希。
- **WP-02（可选·NSIS 安装包生成）**
  - **Inputs**：若未来需要分发安装包（而非绿色单文件 `holoresnet-studio.exe`），可安装 `cargo-tauri` 或 `@tauri-apps/cli` 后运行 `tauri build` 生成 NSIS `.exe` 安装器。

## 8. Quick-Start Verification Commands
```powershell
# 1. 启动 Tauri 桌面客户端（推荐，自动拉起本地 FastAPI 后端）
powershell -ExecutionPolicy Bypass -File "E:\processing program\holoresnet_studio\launch_studio.ps1"

# 2. 仅启动 Web 服务（本机/局域网浏览器访问）
powershell -ExecutionPolicy Bypass -File "E:\processing program\holoresnet_studio\launch_studio.ps1" -WebOnly -Lan -Port 8765

# 3. 修改前端后完整重打包（前端 + Tauri 独立发布版 .exe）
$env:Path = "$env:USERPROFILE\.cargo\bin;C:\Program Files\nodejs;" + $env:Path
Set-Location "E:\processing program\holoresnet_studio\frontend"
npm run build
Set-Location "E:\processing program\holoresnet_studio\desktop\src-tauri"
cargo clean --release -p holoresnet-studio
cargo build --release --features tauri/custom-protocol
```

## 9. Compaction & Revision Log
- **2026-12-26 00:11 (+08:00)**：响应全局 `[long-horizon-handoff trigger]` 首次创建本交接文档，记录完整 MATLAB R2025b UI 改造、Option B 图标封装、`tsc && vite build` 及 `tauri/custom-protocol` 独立发布版 `.exe` 打包与校验结果。
