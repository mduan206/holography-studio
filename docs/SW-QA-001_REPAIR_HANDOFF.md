# SW-QA-001 · Studio 审查修复交接

日期：2026-12-31（北京时间）

## 基线与恢复

- GitHub 的 origin/main 已推送并核对到 45b6703c476a88758ad7bc2e0accd9f6652ddc685ae16ea9bdd96532daa2337e。该提交的源码树包含修复前本机的全部 20 个改动。
- 本机备份引用 backup/sw-qa-001-before-repair 指向 33196f9159acb88cc734ab6f56ad7dd8ecb9331cc5a188487a852cd321c504c2，树内容与远端基线一致。修复在本地 fix/sw-qa-001 分支维护。
- 默认模型为 PlanB-Selective。当前六个管道包括三个 Plan B 变体、Clean-LogPOD4、Ortho-Dual-PGA 和 v5 Phys。历史模型名仍可用于兼容提交。当前权重门禁由 backend/tests/test_train010_planb_integration.py 管理。
- 如需独立打开基线，运行 git worktree add --detach <新目录> 45b6703。已合入修复的分支可用 git revert <修复提交> 生成反向提交。修复采用兼容现有 DuckDB 的读取与写入方式。安全回退代码时仍应保留测试或生产数据库副本，并重新构建前端及桌面，避免启动器与后端版本不一致。
- 工作站归档位于 E:/processing program/codexing file/holoresnet_studio_audit_20261230/。过程目录的 backups/ 保存原始工作树补丁、未修复的 frontend/dist、桌面 exe 和两份基线记录。过程日志及测试库由本次审查目录管理。

## 诊断与修复

| 编号 | 原问题 | 改动 |
| --- | --- | --- |
| Q01、Q03、Q09 | 异参任务复用、校验失败仍有任务入队、错误模型导致 500 | 对有序输入、标定、参数及实际模型权重计算指纹。只复用经帧数、颗粒数、Parquet 和存储档核对的任务。全套校验通过后在同一事务登记套件和新子任务，提交成功后才发布队列。去重模型别名并拒绝重复片段 ID。 |
| Q02、Q05、Q14 | 压缩旧断点后丢掉前三帧 1,029 粒，人工复核及导出汇总可被旧 CSV 覆盖 | 每帧将元数据与粒子原子登记，有有效数据库断点时直接续接。取消的任务保留逐帧 CSV；旧压缩断点可用 DuckDB 校对恢复。完成前核对帧清单和粒子计数，并由同一粒子快照生成 CSV、Parquet 与 JSON。人工修订和撤销历史随数据库保留。 |
| Q04、Q08、Q10 | 已删粒子保留在轨迹中，抽样改变时标，异常粒径被当作有效定径 | 修改测量、删除、恢复或追加后使旧轨迹失效。保存前检查计算期间粒子是否变化。同一目录、同一前缀且严格递增的原始帧号参与速度、时间和粒径变化率计算。其余输入沿用导入帧间隔。精修参数检查有限值和物理范围。 |
| Q06、Q13 | 批量压缩后热图标志错误，JPEG 转换失败仍删源 PNG | 单任务与套件共用压缩及帧标志更新。写 JPEG 报失败时保留 PNG。已压缩为 compact 的帧保留实际档位信息。 |
| Q07、Q19、Q20 | 自定义端口连错后端、--data-dir 未生效、重连误报离线 | 网站默认使用同源地址。CLI 在加载应用前写入数据目录，桌面向前端传入本次端口。过期 WebSocket 回调无法覆盖当前连接状态。 |
| Q11、Q17 | 模型初始化异常使队列停摆，桌面只检测端口占用并强制回收后台 | 模型加载失败记为任务失败，队列继续。桌面检查后端健康与服务标识；普通退出先通知自建后台，超时才强制回收。复用已运行服务时不接管其进程生命周期。 |
| Q12 | 同一原始 DN 在未标记的 16-bit 序列中随帧峰值跳变 | 有效位深或满量程仍优先读取 TIFF 元数据；未标记的 I;16 使用固定 65535 满量程。右对齐低位深的采集应保留有效位深元数据。 |
| Q15、Q21、Q22 | 迟到请求覆盖当前图表，300 DPI PNG 无密度信息，任务卡菜单鼠标无法点选 | 统计与点云只采纳最新请求并显示错误。PNG 写入 300 DPI pHYs 信息。任务导出菜单在卡片流中展开，所有选项可滚动到达。 |
| Q16 · 部分处理 | HTTP 和 WebSocket 原先允许任意跨源访问 | 默认收敛到同源、桌面和本机开发地址；受信跨源通过 HOLORESNET_STUDIO_CORS_ORIGINS 配置。LAN 用户级身份认证、目录授权与 HTTPS 尚需单独交付。 |
| Q18 | 旧发布版门禁读取了当前模型 | SW-00 历史逐点比较保留，当前发布版明确跳过该历史门禁。烟炱测试改为当前 Ortho-Dual-PGA 使用同一输入及权重的配对检查；训练与权重选择均未改动。 |

已在旧版本中**完成并丢失粒子**的任务不会通过本次代码升级找回历史测量。原始帧仍可读时需要以新任务重算，再人工核对已丢失的编辑记录。当前可续传任务的使用原则是保持同一批源帧、标定和模型。

## 复验

在独立的 HOLORESNET_STUDIO_DATA_DIR 中运行以下门禁。单卡上重 GPU 门禁串行执行。

~~~powershell
& .\.venv\Scripts\python.exe -m pytest -v -s backend/tests/test_qa001_recovery.py backend/tests/test_batch_suite_and_consistency.py backend/tests/test_highbit_tiff_scaling.py backend/tests/test_calibration_mismatch_guard.py backend/tests/test_phase2_backend.py backend/tests/test_algo003_lpsrv_e2e.py
& .\.venv\Scripts\python.exe core_cpp/tests/test_contour_parity.py
& .\.venv\Scripts\python.exe core_cpp/tests/test_gpu_focus_parity.py
Push-Location frontend
npm.cmd run build
Pop-Location
cargo build --release --offline --manifest-path desktop/src-tauri/Cargo.toml
~~~

后端回归为 11 项通过、1 项历史用例跳过。真实 MgCF4 测试在取消并移除断点逐帧 CSV 后，通过数据库补足所有帧，并保留粒子的人工修订与撤销。真实套件实跑 4 子任务、30 帧，精确复用 4 个相同任务，压缩后帧标志联动通过。当前模型的烟炱配对试验中 D50 为 35.86／35.13 μm，D32 为 139.83／55.84 μm，开启复查时标记 11 粒。原始逐项结果见过程目录 logs/repair_regression_verified.log。

后续复查补齐了两个边界。Web 重连表单默认填入当前页面地址，避免在自定义端口上误选 8765。续传对每个帧断点只检查一次，旧版逐帧 CSV 只在数据库断点不可用时导入。C++ 暗核掩膜逐像素相同，CUDA 最大绝对差不超过 4.863e−08。

## 18 帧评测集全量执行补充

- Studio 历史列表按页取回，套件监控跟踪全部任务，38 段均可进入六模型对比。批量入队时聚合前端刷新请求。
- CLI 的 `--expected-data-dir` 校验实际服务及数据库路径。`--expected-segments 38 --expected-frames 684` 在提交前阻挡不完整的扫描结果。等待模式只有全部子任务完成且总帧数吻合才返回成功，汇总 CSV 采用原子替换。
- 已实测桌面端 8877 与 Web 8878 的自定义端口。关闭隔离桌面实例后，日志记录 Uvicorn 正常停服并释放端口。全量任务的隔离预检和最终产物核对脚本见工作站归档。

## 正式套件验收

北京时间 2026-12-31 06:46:59，套件 suite_20261231_044138_66539a 通过主库数据验收。

- 数据来自 E:\Lab_data\测试集_18帧。13 个工况拆成 38 段，原始 684 帧在 6 个模型下共执行 228 项、4,104 帧。全部完成，0 失败、0 丢帧。
- 采用 balanced 存储、by_model 调度和 learned 聚焦。逐任务核对有序源帧、DuckDB 帧清单、CSV 与 Parquet 粒子数、JPEG 和诊断产物。另行复扫原目录，确认 684 个唯一源文件在每个模型下均按原顺序落盘一次，38 段的光学组均一致。
- 通过 Studio 接口回读全部 228 项的 2D 图、3D 点云和诊断热图。六模型均通过 Z 切片回读，38 段均能生成六模型对比统计。主库历史可读取 254 项，包含原有 26 项和本批 228 项。
- 228 项结果目录合计 4,838,009,768 字节（4.51 GiB）。验收时整个主数据目录为 9,403,904,470 字节（8.76 GiB），其中 DuckDB 为 311,963,648 字节。
- 主数据目录 E:\processing program\holoresnet_studio\studio_data。汇总 CSV 已发布至 E:\Proc_data\testset18_all6models_summary.csv，包含 228 条记录。SHA-256 为 659040898e93b581dfe2485d6648bbeeb6f76929caa903b7b10e1841f5111646。
- 正式运行与逐帧数据验收用时约 125.4 分钟。逐项及 Studio 回读证据见工作站归档的 testset18_production_verified.json、testset18_studio_readability.json。

| 模型 | 子任务 | 帧数 | 检出颗粒 | 有效定径颗粒 | 结果目录 |
| --- | ---: | ---: | ---: | ---: | ---: |
| planb_selective_sup | 38 | 684 | 205,659 | 157,321 | 0.81 GiB |
| planb_nested_sup | 38 | 684 | 205,777 | 157,430 | 0.80 GiB |
| planb_nested_selfsup | 38 | 684 | 206,371 | 157,450 | 0.80 GiB |
| clean_pod4 | 38 | 684 | 206,950 | 157,556 | 0.56 GiB |
| ortho_dual_pga | 38 | 684 | 210,819 | 164,502 | 0.81 GiB |
| holoresnet_v5_phys | 38 | 684 | 226,248 | 178,652 | 0.71 GiB |
