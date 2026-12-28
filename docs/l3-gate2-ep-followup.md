# L3 / Gate 2 后续研究备忘：端侧 EP、图手术与量化（2026-12-26）

> 目的：把 Gate 2 端侧 bench 之后的优化线索记下来，方便后续直接接着做；
> 结论与实测数据见 `docs/gate2-bench-report-2026-12-26.md`，过程见 `docs/session-2026-12-26.md`。

## 0. 已确认的基线（2026-12-26，OPPO PGEM10 / 骁龙 8 Gen 2 / ORT 1.22.0）

| 配置（全核 `taskset ff`，iters=100，3 张 l3_01 亮帧，`--enhance`） | det p50 | kpt p50 | total p50 |
|---|---:|---:|---:|
| CPU EP，threads=3 | 3.8–4.0 | 5.4–5.5 | 9.8–10.0 ms |
| **XNNPACK EP，ORT threads=2 / xnn=2（推荐默认）** | 3.3–3.5 | 3.76 | **7.75–7.91 ms** |
| XNNPACK，1 线程 | **2.90** | 5.21 | 8.76 ms |
| XNNPACK，3 线程 | 3.78 | 4.44 | 9.47 ms |
| XNNPACK，4 / 8 线程 | 6.05 / 17.6 | 10.5 / 16.3 | 17.1 / 37.1 ms |
| NNAPI | 21.1 | 60.2 | 88.8 ms（iters=30，p95 139.6） |

- 设备 `Ort::GetAvailableProviders()`：`NnapiExecutionProvider`、`XnnpackExecutionProvider`、`CPUExecutionProvider`。
- 所有配置 det 命中 100/100，max_conf 0.9962（主机 0.9963）。
- 设备频率/温度状态会造成 ±25% 绝对差异（同日首测 CPU 3 线程 13.1 ms，稍后 9.8–10.0 ms），
  后续任何对比必须在同一时段交错复测，至少 2 轮。
- 手机端工具与数据在 `/data/local/tmp/mb/gate2/`（`mercury_bench_ep`、`libonnxruntime.so`、`models/`、`bright3.gray`），
  adb 走 Tailscale DERP 很慢（~5–10 KB/s），换 USB / 同网段前尽量少推大文件。
- **2026-12-28 更新（XNNPACK Add 内核上线后）**：patched lib（md5 `1d922edb…`）下最佳配置变为 **ORT t=4 / xnn=4**，
  total p50 **4.01–4.14 ms**（det 1.20–1.23 / kpt 2.25–2.34），比旧库同配置（12.7–18.2 ms）快 3–4×，比旧库最佳 t=2（~7.5 ms）快 ~1.8×，
  比同窗口 CPU t=3（11.77 ms）快 ~2.9×；t=5 无进一步收益（p95 8.8），t≥6 悬崖（t=6 13.6 ms、t=8 49.9 ms）。详见 `docs/l3-xnnpack-add-kernel-2026-12-27.md` §5。

## 1. 方向 R1：QNN EP（骁龙 Hexagon HTP / NPU）——潜力最大、成本最高

> **预研结果（2026-12-27）：见 `docs/l3-quant-preresearch-2026-12-27.md`。**
> ① 包体：ORT QNN AAR 不含 QNN 库，需 `com.qualcomm.qti:qnn-runtime:2.33.0`（Qualcomm AI Hub Model License，非 MIT）；
>    HTP v73 在线构图 5 个库 64.9 MB raw / 26.0 MB gz（其中 `libQnnHtpPrepare.so` 51.8 MB raw / 21.5 MB gz），
>    QDQ 模型省 7.5 MB gz → 净增 APK ~18.5 MB（72.5→~91 MB）。离线 context 可去掉 Prepare（13.2 MB raw / 4.5 MB gz），
>    但需 x86 Linux/Windows + QAIRT SDK 且每 SoC 一份 context。
> ② 精度（主机 ORT CPU 模拟 QDQ + 生产路径 12 段回放，标定 clip 01–08 / 测试 09–12）：
>    **a8w8 淘汰**（DetNet 命中 99/192 vs 171；回放 l3_04 0/191、l3_08 67/170）；
>    **a16w8 仍非无损**：l3_03 低光捏合 0/0（FP32 3/3，最小 gap/palm 0.481→0.553 撞 0.565 门）、
>    l3_11 遮挡 tracked 141 vs 169，只量化 KeyNet 时 l3_01 捏合 0/0 / 手势 None 125 且 l3_11/l3_08 出现误捏合。
>    坑：KeyNet `lastKeypoints` 输入也会被量化，标定不能用全 0（scale 退化 1.0）。
> ③ 工具已就绪：`mercury-bench --ep qnn`、`--qnn-opt`、`--no-cpu-fallback`、
>    `scripts/fetch_qnn_android.sh`、`build_android.sh ... qnn`（Android arm64 交叉编译通过）。
> ④ 判定：a8w8 排除；a16w8 暂列「条件候选」——等真机实测速度（需 ≥2× XNNPACK 7.8 ms 才值得 18.5 MB/许可成本），
>    且需 QAT/混合精度 + 12 段阈值重扫，不直接进主线。量化脚本在 `Monado_CV10/tools/mercury-bench/quant/`。

**为什么值得记**：CPU/XNNPACK 下 det 3.3 + kpt 3.8 ms 已是大头；QNN HTP 走 Hexagon NPU，
公开样本（Qualcomm AI Hub，YOLOv5/FFNet 等）能到 10–18 ms 级（含更大模型），对两个小模型理论上还有数倍空间。
但它是**换精度/换运行时**的工程，不是改个参数。

**已知事实（2026-12-26 查证）**
- Maven 上存在 `com.microsoft.onnxruntime:onnxruntime-android-qnn`，版本覆盖 1.20.0–1.29.0（1.22.0 与当前 ORT 对齐）；
  ORT 1.22 发布说明提到 Android QNN 包使用 QNN SDK 2.33.0。官方文档称 QNN EP 预构建包“仅 Windows”，
  Android 侧需要确认 AAR 内是否携带 `libQnnHtp.so` 等专有库，缺则需自建 ORT（QNN EP）并单独打包 QAIRT 库。
- QNN 模型要求：**不支持动态形状**（本模型全部固定形状，满足）；**HTP 后端只支持量化模型**（INT8/INT16，
  FP32 需先做 QDQ 量化）；量化工具只在 x86_64 上可用（本机可用 x86 Python + `onnxruntime.quantization`）。
- QNN 支持算子表覆盖本模型的绝大多数：Conv、Add、Clip、BatchNormalization（fp16）、Concat、ConvTranspose、
  Flatten、Gemm、Mul、Pad、Slice、Sigmoid、Unsqueeze 等；未覆盖的会回退 CPU EP。
- 常用调优项（AI Hub 样本配置）：`htp_performance_mode="burst"`、
  `htp_graph_finalization_optimization_mode="3"`、`enable_htp_fp16_precision="1"`、
  `offload_graph_io_quantization="1"`（默认开）。

**落地步骤（待做）**
1. 下载 `onnxruntime-android-qnn:1.22.0` AAR，确认 `jni/arm64-v8a/` 下是否含 `libQnnHtp*.so`/`libQnnSystem.so` 和 headers；
   同时记录 QNN SDK 版本与 AAR 大小（包体影响）。
2. 用 x86 Python + `onnxruntime.quantization` 对 DetNet/KeyNet 做 INT8（或 INT16）QDQ 量化，先确认两模型能否全图落入 HTP
   （设 `session.disable_cpu_ep_fallback` 验证；记录 partitions 与回退节点）。
3. bench 增加 `--ep qnn`（provider name `"QNN"`，options 透传），
   复测顺序：① 3 帧延迟；② 与 CPU/XNNPACK 的**输出逐项对比**（det 置信度/cx/cy/size、KeyNet heatmap/深度/curls 的误差分布，
   注意 QNN 可能只支持 fp16/量化后输出有抖动）；③ L3 12 段回放的捏合/检出/手性回归；④ 冷启动 session 初始化时间（QNN 首次编译很慢，
   需测是否可用 context cache 落盘复用）。
4. 通过线：精度回归不劣于 XNNPACK FP32（或可用阈值校准补偿），端到端 p50 明显低于 7.8 ms；否则放弃或仅用于 det。

**风险**
- HTP 量化精度损失（尤其 keypoint heatmap 的亚像素精度、depth）；
- QNN AAR/QAIRT 生态变化快、库体积大（+几十 MB）、不同 ColorOS 版本驱动差异；
- 回退节点导致 CPU↔HTP 同步开销，可能反而不如 XNNPACK。

## 2. 方向 R2：XNNPACK 覆盖率与图手术（低风险，可能再省 1–2 ms）

> **预研结果（2026-12-27）：见 `docs/l3-graph-surgery-2026-12-27.md`。**
> 源码核实：ORT v1.22（及 main）XNNPACK EP 原生只支持 Conv/ConvTranspose/MaxPool/AveragePool/Resize/
> Gemm/MatMul/Softmax，Clip/Relu 仅融合进 Conv/MaxPool/AveragePool；**Add 不支持**。
> 静态分区账本：DetNet 原始 14 XNNPACK 分区/12 CPU 分区（20 fallback），KeyNet 18/11（26 fallback）；
> 边界张量量 96–97% 来自残差 Add（10+12 个）。
> 已实现并验证完整图手术（FC 尾→Conv、BN 折叠、Clip 接 Conv、no-op Pad/Unsqueeze 清理）：
> 输出 max abs diff 3.6e-7（det）/≤3.8e-6（kpt），分区降到 11/6 与 14/9，但边界量仅 -3.3%/-0.3%；
> **host 12 段回放 5/12 段发生变化**：l3_10 左手捏合 2→0、手势 None 24；l3_11 遮挡 tracked 169→161 + 1 次误捏合；
> 分模型各自也触发。位精确清理（KeyNet Pad/Unsqueeze，diff=0）回放完全一致但分区不变。
> 判定：**完整图手术不直接进主线**（收益小、1e-7 浮点重排即触发阈值/求解分支翻转）；真杠杆是给
> XNNPACK EP 补 Add 内核（可消 96–97% 边界）或保持 CPU NCHWc（已把 Add 融进 Conv residual）。
> 脚本 `Monado_CV10/tools/mercury-bench/surgery/`（提交 `c8f6ade`）。真机 `--ep xnnpack --models <术后目录>`
> 可量实际 ms；R2 的 per-session 线程与 `.ort` 格式仍待真机。

> **Add 内核已实现（2026-12-27 晚）：见 `docs/l3-xnnpack-add-kernel-2026-12-27.md`。**
> 给 ORT v1.22.0 XNNPACK EP 补了 float32 rank-4 Add 内核（`xnn_create_binary_elementwise_nd(xnn_binary_add)`，
> 注册在 `kMSInternalNHWCDomain` 13/14）+ layout transform 把 XNNPACK 名下 rank-4 Add 转 NHWC。
> Host verbose 日志：DetNet 10/10、KeyNet 12/12 Add **全部落到 XnnpackExecutionProvider**（CPU 仅 9 / 24 节点）；
> 静态账本边界量 102,800→3,440（-96.7%）、904,654→52,686（-94.2%），分区 14/12→4/7、18/11→7/6。
> 数值 vs CPU ≤1.3e-5、21 点质心 0.00000 px；合成 `[1,8,10,12]+[1,8,1,1]` 广播测试 CPU/XNN/参考全 0 差。
> 回放隔离 A/B（临时开关让 Add 退回 CPU，已从最终补丁移除）：l3_01/03/10/11 逐帧完全一致（Δgap=0）；
> XNNPACK vs CPU 整链差异源自 XNNPACK 卷积数值（LM 多解分支），与 Add 无关。补丁/脚本
> `Monado_CV10/tools/ort-xnnpack-add/`；Android arm64 `libonnxruntime.so` 已交叉编译（17.99 MB，md5 `1d922edb...`）。
> 额外发现既有双视角 worker 线程非确定性（同输入可出现 103.095/107.667/124.19 mm 三种首帧 gap），
> 2026-12-28 已定位并修复：为 `MERCURY_ENHANCE` 惰性初始化竞态（`DEBUG_GET_ONCE_BOOL_OPTION` 非线程安全，
> 首帧一个视角跳过 CLAHE）；修复后默认 worker=4 回放确定（l3_01×20、12 段套件与 worker=1 逐字节一致），
> 详见 `docs/l3-worker-race-2026-12-28.md`。
> 真机 ms 与整链回归仍待手机在线。

**现状**：XNNPACK 2 线程比 CPU 快约 20%，但模型里大量算子不在 XNNPACK EP 支持表里：
- DetNet：Conv 51（支持）、Clip 36（不支持）、Add 10（不支持）、Gemm 3（支持）、BatchNorm 2（运行时一般被折叠）、
  Slice 4、Sigmoid 1、Flatten 1（不支持）。
- KeyNet：Conv 45、Clip 30、Add 12、Gemm 5、ConvTranspose 1、AveragePool 3（支持）、Pad/Concat/Mul/Reshape/Unsqueeze/Flatten（不支持居多）。

因此计算图被切成多个 XNNPACK/CPU 分区，边界有拷贝与调度开销。

**待验证的优化点**
1. 先量化“分区账本”：用 ORT verbose log（`--log-severity verbose` 或 `SessionOptions` log) 看每个模型的
   节点分配（XNNPACK vs CPU）、分区数；确认 Gain 上限。
2. 图优化/图手术实验（在派生模型上做，保留原始模型与 L3 回归）：
   - 检查 ORT 图优化是否已把 Conv+Clip 融成 `ConvClip`/激活；若没有，尝试把 `Clip` 改写为可融合形式（如
     `Clip(0, 6)` ≈ `Relu6`/`HardTanh`），或导出时把激活换成 `Relu`/`LeakyRelu`（XNNPACK 是否覆盖需实测）。
   - 用 `onnx-simplifier` / 常量折叠消除 Slice/Reshape/Unsqueeze 等控制类节点。
   - 评估导出/训练侧能否减少 `Add`（残差结构是否可改为 Concat/融合卷积）。
   - 对 BN：确认 ORT 已折叠进 Conv 权重（否则手动 fold）。
3. **混合线程策略**：实测 det 在 XNNPACK 1 线程最快（2.90 ms），kpt 在 2 线程最快（3.76 ms）。
   bench 当前两个 session 共用一套 options，可扩展为 per-session `--det-threads / --kpt-threads`，
   估算 `pre 0.6 + det 2.9 + kpt 3.8 ≈ 7.3 ms`（约 -0.5 ms）。
4. ORT 格式（`.ort`）/ 精简构建：减少加载时间与包体（当前 `libonnxruntime.so` strip 后 18.2 MB，gzip 6.5 MB）。

**通过线**：不改精度前提下 total p50 ≤ 6.5 ms；若图手术需要重训/改模型结构，走模型层微调流程并做 12 段回归。

## 3. 已排除 / 不再投入

- **NNAPI**：Android 15 起 NNAPI NDK 被 Google 弃用，ORT 1.21 起标记 NNAPI EP 废弃；本机实测 88.8 ms（约慢 9×），
  大量算子回退 + 驱动路径不佳。保留 `--ep nnapi` 仅供复测，不做优化。
- **纯 CPU 线程数继续加**：超过 3 线程收益消失（4 线程 13.9 / 更多更差）；单核绑定时只能单线程（多线程会严重过订阅，159 ms）。
- **像素域补帧/帧生成**：见 `docs/l3-gate1-tune.md` §E，已评估不做。

## 4. 接入 Monado 时的已知事项（Gate 2 后半段）

- `tools/mercury-bench` 的 `kpt_pre` 是轴对齐 ROI 近似，正式接入 `hg_sync` 时须换回 Mercury stereographic 采样；
  该近似只影响 `kpt_pre` 计时口径（0.02–0.06 ms），不影响模型本身耗时。
- XNNPACK 路径必须 `session.intra_op.allow_spinning=0`；**旧库（Add 回退 CPU）线程数给 2**（4 线程会因频繁分区切换退化到 12–18 ms）；
  **Add 内核 patched lib 下改为 4/4**（5 线程内无进一步收益，≥6 悬崖），仍不要绑单核配多线程。
- 离线验证顺序：`mercury_bench` 3 帧 → 12 段 L3 回放（det/pinch/keypoint/手性）→ 真机 A/B（与 Java MediaPipe 对比，
  保留 MediaPipe 回退开关）→ 记录 15 Hz 下掉帧与端到端延迟。

## 5. 关键路径与命令速查

```sh
# 设备侧（adb 已连时）：EP 对比复测
cd /data/local/tmp/mb/gate2
# 旧库（无 Add 内核）：
LD_LIBRARY_PATH=. taskset ff ./mercury_bench_ep --models models --frames bright3.gray \
  --iters 100 --warmups 10 --ep xnnpack --xnn-threads 2 --threads 2 --json xnn2.json
# 新库（patched lib，bench 需用 build-android-qnn 的无 NNAPI 符号版本）：
LD_LIBRARY_PATH=. taskset ff ./mercury_bench_ep_new --models models --frames bright3.gray \
  --iters 100 --warmups 10 --ep xnnpack --xnn-threads 4 --threads 4 --json xnn4.json
LD_LIBRARY_PATH=. taskset ff ./mercury_bench_ep --models models --frames bright3.gray \
  --iters 100 --warmups 10 --ep cpu --threads 3 --json cpu3.json
```

- 代码：`Monado_CV10/tools/mercury-bench/`（`src/mercury_bench.*`、`src/main.cpp`、`src/image_ops.*`、
  `scripts/{fetch_ort_android,build_android,push_bench_android}.sh`）。
- 公开参考：ORT XNNPACK EP 文档（supported ops / allow_spinning 配置）、ORT NNAPI EP 文档（deprecated）、
  QNN EP 文档（HTP 量化要求、provider options）、Android NNAPI 迁移指南（Android 15 弃用）。
