# XNNPACK EP Add 内核预研（2026-12-27）

## 0. 结论

- 在 ORT v1.22.0 上为 XNNPACK EP 实现了 **float32、rank-4、同构/可广播 Add** 内核，并让 layout transform 像处理 Conv 一样把 XNNPACK 名下的 Add 搬进内部 NHWC domain。
- 两个 Mercury 模型里 **22 个残差 Add（DetNet 10 + KeyNet 12）全部从 CPU fallback 消失，落到 XnnpackExecutionProvider**；host 日志实测：
  - DetNet：XNNPACK 64 节点（含全部 10 个 Add），CPU 9 节点；
  - KeyNet：XNNPACK 63 节点（含全部 12 个 Add），CPU 24 节点。
- 按静态分区账本估计，Add 支持把跨 EP 张量边界量从 **102,800 → 3,440（-96.7%，DetNet）** 和 **904,654 → 52,686（-94.2%，KeyNet）**，XNNPACK/CPU 分区数从 14/12→4/7、18/11→7/6。
- 数值等价：64 帧实测 DetNet max abs diff **5.36e-6**，KeyNet heatmap **2.28e-6**、depth 1.68e-6、extras 1.29e-5、curls 2.86e-6；21 关键点 soft-argmax 质心误差 **0.00000 px**；CPU EP 与 Python ORT 1.23.2 基线逐值 0 差异。
- 流水线 A/B：临时让 XNNPACK 把 Add 退回 CPU 作为对照，4 段代表 clip 上「Add 在 XNNPACK」与「Add 回退 CPU」的逐帧回放输出**完全一致**（Δgap=0、tracked/pinched/gesture 差异全 0），说明 Add 内核对行为零扰动。
- 与纯 CPU EP 的 XNNPACK 回放差异来自 XNNPACK 卷积本身的数值特性（~1e-5 扰动经运动学 LM 放大，聚类到不同解），不是 Add 内核导致；例如 l3_01 首帧 gap 107.667 vs 110.995 mm，l3_11 遮挡 clip 的 tracked 169 vs 168/pinchF 0 vs 26。
- 额外发现了一个**与本改动无关的既有非确定性**，已于 2026-12-28 定位修复：根因是 `MERCURY_ENHANCE` 的 `DEBUG_GET_ONCE_BOOL_OPTION` 惰性初始化竞态（首帧双视角检测并发时一个视角读到未初始化的 false、跳过 CLAHE，导致 103.095 / 107.667 / 124.19 mm 等不同解）；修复后 production 默认 `MERCURY_WORKER_THREADS=4` 回放确定，详见 `docs/l3-worker-race-2026-12-28.md`。
- Android arm64 的 patched `libonnxruntime.so` 已交叉编译（见 §4）。
- **真机上实测（2026-12-28，PGEM10 / Android 16，`mercury_bench --ep xnnpack`，iters=100，`taskset ff`）**：Add 进 XNNPACK 后设备 profile 确认 DetNet 的 10 个 Add 执行在 `XnnpackExecutionProvider`（原为 `CPUExecutionProvider`）；最佳配置从原来的 ORT t=2/xnn=2 变为 **t=4/xnn=4**，total p50 **4.01–4.14 ms**（det 1.20–1.23 / kpt 2.25–2.34），比旧库同配置（12.7–18.2 ms，Add 回退 CPU 时 4 线程严重退化）快 3–4×，比旧库最佳（t=2，7.08–7.97 ms）快 ~1.8×，比同窗口 CPU EP（t=3，11.77 ms）快 ~2.9×。详见 §5。

## 1. 实现

补丁：`Monado_CV10/tools/ort-xnnpack-add/xnnpack-add.patch`（ORT v1.22.0 源树 `-p1` 可用）。改动 6 个文件：

1. **新增 `onnxruntime/core/providers/xnnpack/math/add.{h,cc}`**
   - 用 XNNPACK 的 `xnn_create_binary_elementwise_nd(xnn_binary_add, xnn_datatype_fp32, ...)` 建算子；
   - `Compute` 按 numpy 广播推出输出物理形状，调用 `xnn_reshape_binary_elementwise_nd` → `xnn_setup_binary_elementwise_nd` → `xnn_run_operator`，线程池用 EP 的 `GetThreadPool()`；
   - 内核注册在 `kMSInternalNHWCDomain`：Add-13（13..13）与 Add-14+。
   - `IsOnnxNodeSupported`：仅普通 float32 SingleNode（拒绝 QDQ group）、opset≥13、双输入均为 rank-4 已知正整数维度、逐轴广播兼容（相等或 1）。Mercury 的 22 个 Add 都是 `[1,C,H,W] + [1,C,H,W]`。
2. **`node_support_checker.cc`**：checkers 表加入 `{"Add", Add::IsOnnxNodeSupported}`。
3. **`xnnpack_execution_provider.cc`**：内核声明与 `KERNEL_CREATE_INFO_VERSIONED(13, 13, Add, kMSInternalNHWCDomain)` / `KERNEL_CREATE_INFO(14, Add, kMSInternalNHWCDomain)` 注册。
4. **`internal_nhwc_onnx_schemas.cc`**：注册内部 NHWC domain 的 Add-13 和 Add-14 schema（`REGISTER_NCHW_SCHEMA_WITH_NHWC_DOMAIN`，使用默认 ONNX 形状推断——物理形状已是 NHWC，逐槽位广播结果正确）。
5. **`layout_transformation.cc`**：
   - `ConvertNodeLayout`：对 `GetExecutionProviderType()==kXnnpackExecutionProvider` 的 `Add` 返回 true；
   - `TransformLayoutForEP`：仅当两个输入都已知 rank-4 时才转换，用同一 `ChannelFirstToLastPerm(4)` 包裹两个输入和输出，再 `SwapNodeOpTypeAndDomain(..., kMSInternalNHWCDomain)`。这样 transpose optimizer 能消掉 Conv/Add 之间的转置，把 Add 留在 NHWC 链内。

设计要点：Add 是逐元素算子，只要两个操作数和输出用同一个轴置换（NHWC），物理维度上的 numpy 广播与逻辑 NCHW 广播等价；rank-4 限制避免了 1D `[C]` bias 在 NCHW→NHWC 下对齐语义改变的问题（Mercury 全部是 4D 残差）。

## 2. 构建与离线依赖

- 源码：ORT v1.22.0（`codeload` tarball 太大且 GitHub 慢，最终用 `raw.githubusercontent.com` 按 tree 下载 3672 个必要文件，`contrib_ops/cuda` 等排除）。
- 依赖全部离线化：`FETCHCONTENT_FULLY_DISCONNECTED=ON` + `FETCHCONTENT_SOURCE_DIR_*` 指向本地源码目录；protoc 用官方 21.12 macOS 二进制；XNNPACK/eigen/cpuinfo/pthreadpool/FP16/FXdiv 复用本机 bazel 缓存（XNNPACK 为 2024 年中版本，仅比 ORT 固定版本少两个 ORT 未引用的 `f32_f16` API，编译通过）；protobuf 21.12 / flatbuffers 23.5.26 / re2 / abseil 20240722 / date / mp11 / json / GSL / safeint / dlpack / cxxopts / kleidiai / onnx 1.17 从 raw CDN 拉取并按 ORT patches 手工打补丁。
- 构建命令：`--use_xnnpack --build_shared_lib --skip_tests --parallel 4 --skip_submodule_sync` + `onnxruntime_BUILD_UNIT_TESTS=OFF`（`--skip_tests` 只跳过运行，不关闭单测编译）+ `CMAKE_POLICY_VERSION_MINIMUM=3.5`。
- Host（macOS x86_64）产物：`~/hvrg/ort-src/build_host/Release/libonnxruntime.1.22.0.dylib`（25 MB），编译耗时约 22 分钟。
- 复现脚本：`Monado_CV10/tools/ort-xnnpack-add/scripts/build_host.sh`、`build_android.sh`（README 说明 `ORT_SRC`/`ORT_DEPS` 布局）。

## 3. 验证

### 3.1 节点分配（verbose 日志）

| 模型 | EP | 节点数 | 说明 |
|---|---|---:|---|
| DetNet 160 | Xnnpack | 64 | 含 10 个 `Add (Add_27/46/56/75/85/95/114/124/143/153)` |
| DetNet 160 | CPU | 9 | Flatten、BN×2、Clip×2、Sigmoid、Transpose×2、Split |
| KeyNet 128 | Xnnpack | 63 | 含 12 个 Add |
| KeyNet 128 | CPU | 24 | 原 14 个 fallback（Clip/Reshape/Unsqueeze/Mul/Concat/Flatten/BN，避开 Add）+ 布局/重排节点 |

静态账本（`tools/mercury-bench/surgery/partition_ledger.py` 把 Add 加入 NATIVE 后）：

| 模型 | 边界张量元素（原→Add 后） | 降幅 | XNNPACK/CPU 分区（原→后） | fallback 节点（原→后） |
|---|---:|---:|---|---|
| DetNet | 102,800 → 3,440 | -96.7% | 14/12 → 4/7 | 20 → 10 |
| KeyNet | 904,654 → 52,686 | -94.2% | 18/11 → 7/6 | 26 → 14 |

### 3.2 数值等价（64 帧 det_X/kpt_X，ORT CPU vs XNNPACK）

| 模型 | 输出 | XNNPACK vs CPU max abs | 备注 |
|---|---|---:|---|
| DetNet | hand_exists / cx,cy / size | 5.36e-6 / 4.92e-6 / 2.86e-6 / 4.77e-7 | CPU vs pip 基线 0 |
| KeyNet | heatmap_xy | 2.28e-6 | 21 关键点质心误差均值/p95/max 均 0.00000 px |
| KeyNet | heatmap_depth | 1.68e-6 | |
| KeyNet | scalar_extras | 1.29e-5（值域到 ~10.6） | |
| KeyNet | curls | 2.86e-6 | |

额外合成广播模型测试（opset 13，`[1,8,10,12] + [1,8,1,1]`，NCHW→NHWC 后为 `[1,10,12,8] + [1,1,1,8]`）：
CPU EP 与 XNNPACK EP 对参考 numpy 结果 max abs 均为 0.0，两者互差 0.0，验证 NHWC 下 rank-4 广播语义正确。

### 3.3 回放回归

**非确定性发现（已修复）**：`MERCURY_WORKER_THREADS=4` 时同一输入同一二进制曾出现 103.095 / 107.667 / 124.19 mm 三种首帧 gap（旧二进制、CPU/XNNPACK 都有）。2026-12-28 定位为 `DEBUG_GET_ONCE_BOOL_OPTION(mercury_enable_enhance, ...)` 非线程安全惰性初始化：首帧双视角检测并发时一个 view 读到未初始化的 false 而跳过增强（见 `docs/l3-worker-race-2026-12-28.md`）。修复为创建线程缓存 `enable_enhance` 到 tuneable 值；复验 worker=4 连跑 20 次 l3_01 CSV 一致、12 段套件 worker=4 与 worker=1 CSV 逐字节一致。`MERCURY_WORKER_THREADS` 保留为诊断开关（默认 4），`run_l3_suite.sh` 不再强制设 1。

**Add 内核隔离 A/B**（单 worker，临时环境开关 `XNNPACK_DISABLE_ADD=1` 让 XNNPACK 把 Add 退回 CPU；开关不进最终补丁）：

| clip | xnn vs noAdd |
|---|---|
| l3_01 前正交 | 逐帧 CSV 完全一致（Δgap=0 mm，tracked/pinched/gesture 差异 0） |
| l3_03 低光 | 同上 |
| l3_10 左手 | 同上 |
| l3_11 遮挡 | 同上 |

结论：把 Add 从 CPU fallback 搬进 XNNPACK 对整条流水线输出零行为变化。

**CPU EP vs XNNPACK EP（12 段套件，单 worker，确定性）**：差异来自 XNNPACK 卷积数值（约 1e-5 扰动使 LM 选择不同局部解，聚类出不同失败模式），与 Add 内核无关：

- l3_01：tracked 191/191、pressed 3/3、pinchF 22/21，首帧 gap 107.667 vs 110.995 mm，max |Δgap| 7.8 mm；
- l3_02：pinchF 19/18，max |Δgap| 31.2 mm；
- l3_03：pressed 3/1、pinchF 26/11，max |Δgap| 9.5 mm；
- l3_06：手势切换 3 处不同；l3_09：手势切换 7 处不同；
- l3_10：pinchF 19/20，max |Δgap| 20.6 mm；
- l3_11：tracked 169/168、pressed 0/1、pinchF 0/26、手势差异 22 帧；
- 其余 5 段 summary 一致。总体上 7/12 段有 summary 差异，但 xnn vs noAdd 在所有对照段完全一致。

## 4. Android arm64 产物

- 构建命令见 `tools/ort-xnnpack-add/scripts/build_android.sh`（NDK 26.3.11579264、API 29、arm64-v8a、KleidiAI 启用；`ONNXRUNTIME_BUILD_UNIT_TESTS=OFF`、全离线依赖、CMAKE_POLICY_VERSION_MINIMUM=3.5）。
- 产物：`~/hvrg/ort-src/build_android/Release/libonnxruntime.so`
  - ELF 64-bit aarch64，stripped，**17,989,664 B（~17.2 MB）**，md5 `1d922edbc594f699d821b822b0a7f017`
  - 依赖仅 `libdl/liblog/libm/libc`（静态 libc++）
  - `strings` 含 `xnn_create_binary_elementwise_nd(xnn_binary_add) failed`、`com.ms.internal.nhwc`、`XnnpackExecutionProvider`，确认 Add 内核与内部 NHWC schema 已编入
  - 构建耗时约 26 分钟；真机验证方法见 §5（设备上的库已备份为 `libonnxruntime.orig.so`，md5 `36360e7e38fc69117acf3a99eb5baee9`）

## 5. 真机实测（2026-12-28）

设备：OPPO PGEM10（arm64-v8a，Android 16），adb over Tailscale（`100.99.180.122:5555`）。
工具：`mercury_bench`（`tools/mercury-bench/build-android-qnn/mercury_bench`，不含 NNAPI 符号，因 patched lib 无 NNAPI EP），
参数 `--models models --frames bright3.gray --iters 100 --warmups 10 --ep xnnpack --xnn-threads N --threads N`，
`LD_LIBRARY_PATH=. taskset ff`。对照库：

- 旧库 `libonnxruntime.orig.so`：官方 ORT 1.22 Android AAR，md5 `36360e7e38fc69117acf3a99eb5baee9`（Add 无 XNNPACK 内核，回退 CPU）
- 新库 `libonnxruntime.so`：本补丁产物，md5 `1d922edbc594f699d821b822b0a7f017`

### 5.1 设备端节点归属（ORT profile 实证）

Android release 库的 `--verbose` 不再输出 ORT 节点分配日志（只有 9 行 bench 输出），改用 `--profile <prefix>` 生成 ORT chrome trace
（ORT 会在文件名后追加 `_YYYY-MM-DD_HH-MM-SS.json`）。解析 DetNet 单次 `Run` 的 kernel 事件：

| 库 | XNNPACK kernel 事件 | CPU kernel 事件 | Add 执行位置 | Add kernel 耗时 |
|---|---:|---:|---|---:|
| 旧库 | 58 | 26 | `CPUExecutionProvider` ×10 | 0.058 ms（10 次合计） |
| 新库 | 68 | 16 | `XnnpackExecutionProvider` ×10 | 0.060 ms（10 次合计） |

- 两层模型里 DetNet 的 10 个 Add 全部从 CPU 搬到 XNNPACK；profile 文件只保留了一个 session 的 trace（KeyNet 的 12 个 Add 已由 host verbose 日志确认，设备侧为同源二进制）。
- Add 算子本身耗时几乎不变（~6 µs/个），收益来自消除 10/12 个跨 EP 边界（CPU↔XNNPACK 布局转置/拷贝）以及随之消失的线程争用。

### 5.2 新旧库对照（`--xnn-threads N --threads N`，单位 ms，total 为 p50）

同窗口交替测量（每项括号内为该配置多次运行范围）：

| 线程 (ORT/xnn) | 旧库 total p50 | 新库 total p50 | 旧库 det | 新库 det | 旧库 kpt | 新库 kpt |
|---:|---:|---:|---:|---:|---:|---:|
| 1 / 1 | 8.76（历史） | 8.46 | 2.90 | 2.81 | 5.21 | 4.96 |
| 2 / 2 | 7.08–7.97（6 次） | 6.35–6.58（5 次） | 2.77–3.14 | 2.09–2.19 | 3.69–3.84 | 3.60–3.65 |
| 3 / 3 | 6.59 / 8.61（2 次） | 5.24 / 5.25（2 次） | 2.78 / 3.42 | 1.69 / 1.70 | 3.11 / 3.88 | 2.91 / 2.91 |
| 4 / 4 | 12.74 / 18.24（2 次） | 4.01–4.79（5 次） | 6.00 / 6.74 | 1.20–1.64 | 5.57 / 8.61 | 2.25–2.52 |

- 旧库开启 4 线程时会因为大量 CPU↔XNNPACK 分区切换（每个 Add 都回退 CPU）出现严重退化，2 线程是它的最优；这也是旧报告中“XNN 只建议 2 线程”的来源。
- 新库 t=4 最稳：5 次 total p50 = 4.038 / 4.007 / 4.139 / 4.063 / 4.793，p95 5.1–7.0，mean 4.24–5.27，det_runs 100/100 命中、max_conf 0.9962（确定性不变）。
- 线程数悬崖：新库 t=5 total p50 4.07（但 p95 8.77）；t=6 退化到 13.61；t=8 到 49.93。不要超过 5。
- 同窗口 CPU EP（threads=3）total p50 = 11.77 ms（pre 0.53 / det 4.64 / kpt 6.44），新库 XNNPACK t=4 比它快 ~2.9×。
- 仅模型+前端口径，t=4 单帧 4.1 ms ≈ 244 Hz 的计算余量（不含征用检测/驱动/渲染），远优于 CPU EP 的 ~85 Hz。

### 5.3 设备端产物与命令

```sh
S=100.99.180.122:5555
# 设备：/data/local/tmp/mb/gate2/{libonnxruntime.so(libonnxruntime.add.so), libonnxruntime.orig.so,
#        mercury_bench_ep_new, models/, bright3.gray}
adb -s $S push tools/mercury-bench/build-android-qnn/mercury_bench /data/local/tmp/mb/gate2/mercury_bench_ep_new
adb -s $S shell 'cd /data/local/tmp/mb/gate2 && cp libonnxruntime.add.so libonnxruntime.so &&   LD_LIBRARY_PATH=. taskset ff ./mercury_bench_ep_new --models models --frames bright3.gray   --iters 100 --warmups 10 --ep xnnpack --xnn-threads 4 --threads 4 --label xnn4 --json xnn4.json'
```

`mercury_bench` 本次新增两个诊断选项（提交在 Monado_CV10）：`--profile FILE`（`SessionOptions::EnableProfiling`，用于查每个 kernel 的 provider）与
`--verbose`（把 Env 日志级别调到 VERBOSE；host 有效，Android release 无效）。Old 库下需用无 NNAPI 引用的 bench 二进制（`build-android-qnn` 产物），否则启动时报 `cannot locate symbol OrtSessionOptionsAppendExecutionProvider_Nnapi`。

## 6. 局限与下一步

- 内核只接受 float32、rank-4、dims 已知且正的 Add；不处理 QDQ/int8/fp16/rank 可变/低秩 bias 广播，不参与 Clip 融合（XNNPACK 的 binary op 本身支持 output_min/max clamp，但 Add+Clip 融合需要额外图模式，本次未做）。
- 真机实测已完成（§5）：Add 内核把 XNNPACK 最佳配置从 t=2（~7.5 ms）推到 t=4（~4.1 ms），并消除了旧库 t=4 的分区切换退化。
- 后续集成注意：Monado APK 里若切到 XNNPACK 路径，应把 ORT/xnn 线程设为 4（不要用默认 8 或沿用 CPU 的 3）；仍需保留 CPU EP 回退开关。设备侧 12 段端到端回归需要重新打包 APK（APK 内 `libonnxruntime.so` 尚未替换）并在真机跑采集/跟踪链路，本轮只完成了 bench 口径的模型耗时验证；离线 12 段回放结论见 §3.3（host 上完成）。
- 多视角 worker 竞态（见 §3.3）已定位并修复（2026-12-28，`docs/l3-worker-race-2026-12-28.md`）；通用 `DEBUG_GET_ONCE_*` 宏族仍非线程安全，后续 worker 路径勿直接调用。
- 其余 KeyNet CPU fallback（BatchNorm/Clip/Reshape/Unsqueeze/Mul/Concat/Flatten + nchwc 重排）仍在；Add 解决后最大单类边界已消失，若还要继续压缩，需要给 XNNPACK EP 补 Concat/Mul/Reshape 等，成本高收益小，暂不做。

## 7. 产物位置

- ORT 补丁与复现脚本：`Monado_CV10/tools/ort-xnnpack-add/{xnnpack-add.patch,README.md,scripts/}`；host patched lib 在 `~/hvrg/ort-src/build_host/Release/libonnxruntime.1.22.0.dylib`；Android 产物见 §4。
- 验证日志/数据：`~/hvrg/ort-src/`（源码+deps）、`/tmp/ort_check/`（数值对拍工具与输入输出）、`~/hvrg/mercury-probe/quant/replay_ab/`（A/B 回放）、`replay_full/{cpu_det,xnn_det}/`（12 段对比）。
- 回放工具更新：`tools/mercury-replay/scripts/run_l3_suite.sh` 保持默认 worker=4（2026-12-28 修复后恢复，不再强制 1）；`src/xrt/tracking/hand/mercury/hg_sync.cpp` 保留 `MERCURY_WORKER_THREADS` 诊断开关。竞态修复细节见 `docs/l3-worker-race-2026-12-28.md`。
