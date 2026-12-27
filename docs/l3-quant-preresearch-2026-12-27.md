# QNN / 量化预研记录（2026-12-27）

> 对应 `docs/l3-gate2-ep-followup.md` 方向 R1（QNN / Hexagon HTP）。目标：在不动真机的前提下，
> 先把「QNN 包体/许可/依赖」「QDQ 量化后精度是否够用」「设备侧 bench 工具是否就绪」三件事查清。
> 结论：**QNN HTP 8-bit（a8w8）直接淘汰；16-bit 激活（a16w8）精度仍非无损（低光捏合全丢、
> 遮挡段丢跟踪并出现误捏合），只能作为「需 QAT/混合精度 + 阈值重标定」的高成本候选；
> 设备侧工具已就绪，等手机连上后先测速度再决定是否值得投入。**

## 1. QNN 运行时与包体（已核实）

- Maven 上 `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.22.0`（6.80 MB AAR）**只含
  `libonnxruntime.so`（18.1 MB）+ `libonnxruntime4j_jni.so` + headers，不含 Qualcomm QNN 库**；
  1.23.2（7.38 MB）/ 1.29.0（9.42 MB）同样不含。其 POM 依赖 `com.qualcomm.qti:qnn-runtime:2.33.0`。
- `com.qualcomm.qti:qnn-runtime:2.33.0`（42.4 MB AAR）才带 QNN 运行时库；**许可为
  Qualcomm AI Hub Model License（非 MIT）**。全量 `jni/arm64-v8a/` 有 15 个库（含 Gpu/Dsp/各代 Skel），
  只能按目标 SoC 裁剪。CV10 手机（骁龙 8 Gen 2 / SM8550）对应 **HTP v73**，在线构图（普通 QDQ ONNX）
  至少需要这 5 个：

| 库 | raw | gzip -9 |
|---|---:|---:|
| `libQnnHtp.so` | 2.12 MB | 0.79 MB |
| `libQnnSystem.so` | 1.75 MB | 0.67 MB |
| `libQnnHtpV73Stub.so` | 0.47 MB | 0.16 MB |
| `libQnnHtpV73Skel.so` | 8.77 MB | 2.87 MB |
| `libQnnHtpPrepare.so` | **51.78 MB** | **21.51 MB** |
| **合计** | **64.89 MB** | **26.00 MB** |

- `libQnnHtpPrepare.so` 只在**在线构图**（首次加载 QDQ ONNX 由设备现场 prepare HTP 图）时需要；
  离线预编译 context binary（EPContext）可去掉它（剩 13.2 MB raw / 4.5 MB gz），但需要 x86 Linux/Windows
  主机 + QAIRT SDK（本机 macOS 只能开 VM），且每个 SoC/架构一份 context 文件、要落盘/首次加载；
  在线路径首次 session 初始化可能要数秒~数十秒，需要持久化 context cache（`ep.context_enable`）。
- 包体账：两个模型 FP32 → QDQ a16w8 后 raw 11.27→3.54 MB、gzip 10.46→2.94 MB（**省 ~7.5 MB**）；
  QNN 在线库 gzip +26.0 MB → **净增 ~18.5 MB APK（72.5→~91 MB）**，安装体积 raw +~57 MB
  （APK 内 `.so` 需 `useLegacyPackaging=true` 解压，QNN 才能 dlopen；还要
  `<uses-native-library android:name="libcdsprpc.so"/>` 声明）。**APK 瘦身的收益基本被 QNN 抵掉。**

## 2. 量化方案与精度评估（主机 ORT CPU 模拟 QDQ）

### 2.1 数据与拆分

- 数据：12 段 L3 套件每段前 24 个亮帧（左/右目都取 = 576 张），走生产同款 `median3 + CLAHE(3.0, 8x8)`
  前端（`imgops`）→ DetNet 输入（`prepare_detector_input`，Python 复刻与 C++ 逐位一致 max diff=0）。
  KeyNet 输入用 `mercury-bench` 的轴对齐 ROI 近似（**非生产 stereographic crop**，见 §5 局限）。
- 拆分：**标定 = l3_01..l3_08，测试/回归 = l3_09..l3_12**（clip 级隔离，避免相邻帧泄漏）。
- 量化：ONNX Runtime 1.23.2 `quantization`，QDQ 格式；QNN 官方配置
  `get_qnn_qdq_config(activation=QUInt8/QUInt16, weight=QUInt8, per_channel=True)`；
  另做了一组通用 QDQ（权重 QInt8、MinMax/Percentile）做对照。
- **关键坑：KeyNet 的 `lastKeypoints` 输入也会被量化。** 若用全 0 标定，其 scale 退化成 1.0
  （QUInt8 下 [-1,1] 只剩 0/1 两档，直接把 x<0.5 全部压成 0），跟踪模式瞬间失效：
  `l3_01` 手势 raw None 122/191、捏合 0 次。改成喂范围 [-1,1] 的均匀随机坐标后恢复正常
  （`lastKeypoints` scale ≈ 2/255 或 1/32767）。该项在设备上同样适用，不是模拟误差。

### 2.2 测试集逐输出误差（l3_09..l3_12，串行对比 FP32）

DetNet（FP32 命中 171/192 ≥0.7；cx/cy/size 为归一化输出单位，1 单位 ≈ 320 全幅像素）：

| 配置 | 命中≥0.7 | 平均 max_conf | Δcx mean / p95 / max | Δsize mean / max |
|---|---:|---:|---|---|
| QUInt8 act + QInt8 w（MinMax） | 139/192 | 0.793 | 0.107 / 0.338 / 0.480 | 0.065 / 0.148 |
| QUInt8 + QInt8 w（Percentile 99.9） | 170/192 | 0.890 | 0.038 / 0.141 / — | 0.019 / — |
| **QUInt16 act + QInt8 w** | 170/192 | 0.899 | 0.020 / 0.080 / 0.171 | 0.009 / 0.082 |
| **QNN a8w8（QUInt8 激活 + QUInt8 权重）** | **99/192** | 0.636 | 0.096 / 0.275 / 0.475 | 0.086 / 0.240 |
| **QNN a16w8（QUInt16 激活 + QUInt8 权重）** | 170/192 | 0.899 | 0.019 / 0.080 / 0.172 | 0.009 / 0.082 |

KeyNet（测试集 563 张 crop 中 clip 09..12 部分；`lastKeypoints` 随机 [-1,1] + useLast=1；
centroid 为 heatmap_xy softmax 质心误差，单位 22×22 网格像素）：

| 配置 | xy meanabs / maxabs | centroid 误差 mean / p95 / max | depth meanabs | extras meanabs | curls meanabs |
|---|---|---|---|---|---|
| 全 0 标定 lastKeypoints（错误做法） | — | — | — | — | 回放直接坏掉 |
| **QNN a8w8** | 0.0025 / 0.583 | 0.0068 / 0.019 / 0.065 px | 0.0149 | 0.0754 | 0.0850 |
| **QNN a16w8** | 0.0015 / 0.231 | 0.0043 / 0.012 / 0.044 px | 0.0107 | 0.0489 | 0.0603 |
| 通用 u16（QInt8 权重） | 0.0015 / — | 0.0043 / 0.012 / 0.044 px | 0.0107 | 0.0489 | 0.0603 |

单看逐输出误差似乎 a16w8 很小，但下游是 26-DoF 运动学拟合 + 3D 比例阈值：
**手掌长度系统偏差约 1–4%，gap 约 2–5%**，而 Gate 1 阈值（3D 比例 0.565、2D 0.465、手势 45°）本身余量很小。

### 2.3 生产路径 12 段 L3 回放（`tools/mercury-replay`，生产 stereographic crop）

`tracked / presses-releases / pinch_frames / gesture_stable[None,...]`，标定仅用 clip 01–08：

| clip | FP32 基线 | QNN a16w8 | 通用 u16b（QInt8 w） | QNN a8w8 |
|---|---|---|---|---|
| 01 正面 35cm | 191 / 3-3 / 22 / [2,0,189] | 191 / 3-3 / 22 / [2,0,189] | 191 / 3-3 / 22 / 同左 | 130 / 2-2 / 14 |
| 02 正面 50cm | 179 / 3-3 / 19 | 189 / 3-3 / 16 | 179 / 3-3 / 15 | 185 / 3-3 / 17 |
| 03 低光 | 192 / **3-3** / 26 | 192 / **0-0** / **0** | 192 / **0-0** / 0 | 124 / 3-3 / 26 |
| 04 逆光 | 191 / 3-3 / 22 | 191 / 3-3 / 22 | 191 / 3-3 / 22 | **0 / 0-0 / 0** |
| 05 手背 35cm | 191 / 0-0 | 191 / 0-0 | 191 / 0-0 | 191 / 0-0 |
| 06 手背 50cm | 188 / 0-0 | 190 / 0-0 | 188 / 0-0 | 176 / 0-0 |
| 07 侧向左 | 189 / 0-0 | 189 / 0-0 | 189 / 0-0 | 179 / 0-0 |
| 08 侧向右 | 170 / 0-0 | 188 / 0-0 | 173 / 0-0 | **67 / 0-0** |
| 09 快速运动 | 160 / 0-0 / None 61 | 160 / 0-0 / None 6 | 160 / 0-0 / None 66 | 74 / 0-0 |
| 10 左手 | 191 / 2-2 / 19 | 191 / 2-2 / 19 | 191 / 2-2 / 19 | 125 / 2-2 / 18 |
| 11 部分遮挡 | 169 / 0-0 | **141 / 0-0** / None 28 | **142 / 2-2（误触）** | 92 / 0-0 |
| 12 双手 | 191 / 0-0 | 191 / 0-0 | 191 / 0-0 | 191 / 0-0 |

结论：

1. **a8w8 完全不可用**：DetNet 命中掉到 99/192，回放中出现整段 0 跟踪（l3_04）、严重掉跟踪（l3_08/09/10/11）。
2. **a16w8（含 QNN 官方配置与通用 QUInt16+QInt8 对照）也不是无损**：
   - `l3_03` 低光段 3 次捏合全部消失（pinch_frames 26→0）：最小 `gap/palm` 比值从 FP32 的
     0.481 抬到 0.553/0.559，紧贴生产阈值 0.565（2D 比例/伸展度门也随之失守）。
   - `l3_11` 部分遮挡段 tracked 169→141/142，且通用 u16 版出现 2 次**误捏合**（FP32 为 0）。
   - `l3_09` 快速运动手势 None 反而从 61 降到 6；`l3_02/08` tracked 变好（+10/+18）——
     量化扰动是"换了随机种子"，不是单调变差，**任何结论都必须整套 12 段回归 + 阈值重扫**。
3. 拆开单模型（QNN a16w8）看：
   - **只量化 DetNet**（KeyNet FP32）：复现 `l3_03` 捏合全丢、`l3_11` tracked 169→142；
   - **只量化 KeyNet**（DetNet FP32）：`l3_01` 捏合 0-0 且手势 None 125/191、`l3_11` 出现 3 次误捏合、
     `l3_08` 出现 1 次误捏合。**两个模型都碰阈值，不能只保一个。**
4. 量化扰动幅度（手掌长 -1%~-4%、gap -2%~-5%、curls meanabs 0.06）与 Gate 1 的阈值余量同量级；
   且 KeyNet 的 `depth/extras/curls` 直接进 26-DoF 拟合，误差会被放大到 3D 比值。

## 3. 设备侧 bench 工具（已完成，等真机）

`Monado_CV10/tools/mercury-bench` 已加 QNN 支持（主机构建验证通过，Android arm64 交叉编译通过）：

- `scripts/fetch_qnn_android.sh [ort_ver=1.22.0] [qnn_rt_ver=2.33.0] [abi=arm64-v8a] [htp_arch=73]`：
  下载 ORT QNN AAR + `qnn-runtime` AAR，抽 headers / `libonnxruntime.so` 与 HTP v73 5 个库到
  `third_party/onnxruntime-android-qnn/`（git-ignored）。
- `scripts/build_android.sh arm64-v8a "" qnn`：用 QNN 版 ORT 构建 `build-android-qnn/mercury_bench`
  （QNN AAR 的 `libonnxruntime.so` 无 NNAPI 符号，CMake 对 qnn 变体定义了 `MERBENCH_NO_NNAPI`）。
- `mercury_bench --ep qnn [--qnn-opt backend_path=... --qnn-opt htp_performance_mode=burst ...]
  [--no-cpu-fallback]`：provider options 透传，`--no-cpu-fallback` 设 `session.disable_cpu_ep_fallback=1`
  验证整图是否真的落在 HTP（若报不支持再放开看分区）。
- 真机运行时需把 `third_party/onnxruntime-android-qnn/qnn/arm64-v8a/*.so` 与 `libonnxruntime.so`
  放同一目录（`LD_LIBRARY_PATH=.` 或 `ADSP_LIBRARY_PATH=.`），并准备 `models_a16w8/`（两个 QDQ 文件按原名）。

**真机待测项（手机不在线，未做）**：① `--ep qnn --no-cpu-fallback` 是否能建 session（BN 各 2 个节点
是否导致 CPU 分区/回退）；② p50 延迟（含 `pre` 前端 1 ms 口径与纯 det+kpt）；③ 首次 session 初始化时间与
context cache 落盘后二次加载；④ 与 XNNPACK 7.8 ms 的对比；⑤ 设备上实际 L3 12 段回放（同一套 `--ep qnn` 模型）。

## 4. 判定与建议

- **QNN a8w8：排除**（精度不达标，无继续价值）。
- **QNN a16w8：暂列「条件候选」**，不直接进主线。前置条件：
  1. 真机速度若不能明显优于 XNNPACK 7.8 ms（≥2×，即 total ≤4 ms）则直接放弃（+18.5 MB APK /
     +57 MB 安装 / 非 MIT 许可的成本不值得换 1–2 ms）；
  2. 若速度值得，精度侧需走 **QAT 或在 CV10 数据上微调后再量化**（或对敏感层做混合精度），
     并重扫 12 段阈值余量（`l3_03` 低光捏合、`l3_11` 遮挡误触、`l3_01` 捏合/手势），
     用同一套 `mercury-replay` 回归表逐段对齐 FP32 基线；
  3. 打包需评估 `libQnnHtpPrepare.so`（21.5 MB gz）是否可用离线 context 去掉；如走离线，
     还需补 x86 Linux/Windows 的 QAIRT 构建流水线。
- 如果目标是「不改精度再省 1–2 ms」，**优先继续 R2（XNNPACK 图手术/混合线程/.ort 格式）**，不碰量化。
- 若 QNN 真机数据回来显示 ≥4× 收益，再评估是否值得为它做 QAT 立项；否则本轮量化预研到此收口。

## 5. 局限与产物

- 主机的 QDQ 推理是 ORT CPU 模拟（反量化后 FP32 计算），**测不出 HTP 真机延迟、也测不出
  QNN 自己的量化校准（QNN quantizer 的 SQNR 校准可能优于 ORT MinMax）**；模型结构上 QDQ 已
  被官方 QNN 配置生成（QUInt16 激活 + QUInt8 权重、逐通道），但实际 HTP 分区/回退只能上机验证。
- KeyNet 标定 crop 是轴对齐近似、非生产 stereographic；不过最终结论用的是生产路径回放
  （`mercury-replay`），标定近似只影响激活范围的一点点偏差。测试集 clip 09–12 与标定集 01–08 完全隔离。
- 复现脚本与说明在 `Monado_CV10/tools/mercury-bench/quant/`（`dump_enhanced.cpp`、`prep_data.py`、
  `quantize_qnn.py`、`evaluate.py`、`README.md`）；工作目录 `~/hvrg/mercury-probe/quant/`
  （`frames/` 增强帧、`data/` 张量、`models_qnn/`、`models_qdq/`、`replay_full/` 12 段回放 JSON/CSV）。
- QNN AAR / 运行时库在 `~/hvrg/mercury-probe/quant/qnn-aar/`；设备侧 AAR 已抽到
  `Monado_CV10/tools/mercury-bench/third_party/onnxruntime-android-qnn/`（未入库）。
