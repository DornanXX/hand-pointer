# hg_pinch 侧向姿态自适应门控：离线参数试验（2027-01-01）

> 关联：`docs/l3-orion-eval-2026-12-31.md`（Orion 在侧向 07/08 检出 3/3 捏合，而 Mercury 0/3）、
> `docs/l3-gate1-tune.md`（双比值门来源）、`Monado_CV10/src/xrt/tracking/hand/mercury/hg_pinch.hpp`。
> 脚本：`hand-pointer/tools/pinch_eval/{pinch_gate.py,evaluate.py,README.md}`；
> 数据：`~/hvrg/mercury-probe/pinch/{samples,base_out}/`。

## 0. 结论

- **全局放宽阈值不可行**：把 `r2`（像面 gap/palm）和 `r3`（3D gap/palm）门限放松到能覆盖侧向捏合
  （07: r2 0.55–0.59 / r3 0.65–0.73；08: r2 0.48–0.54 / r3 0.63–0.70）时，11 并指/遮挡段和 12 双手重叠段
  出现误触，且前向片段会掉按压（详见 §2）。
- **纯“相对自身基线”的 dip 也不可行**：滚动 2 s 基线下的相对下陷在 11（0.64）和 12（0.58）比 07/08
  真实捏合（0.77–0.84）还深，信号本身不可分（§3）。
- **可行的方向是“侧向姿态自适应的相对门控”**（已实现为默认关闭的可选门控，§6）：从掌面法向计算姿态量 `nz = |palm_normal · z|`，
  侧向（`nz` 小）时切换到一套更宽的比例门限；前向保持生产配置不变。选定配置
  `nz<0.42；侧向 r2 enter<0.58 / release>0.64；r3 enter<0.80 / release>0.90`
  在 12 段上得到：

  | 片段组 | 基线 | 侧向自适应 |
  |---|---|---|
  | 01–04 前向组（12 次） | 12/12 | **12/12**（按压帧与基线完全一致） |
  | 10 左手（2 次） | 2/2 | **2/2**（按压帧不变） |
  | 09 / 11 / 12 负样本误触 | 0 | **0** |
  | 05 / 06 手背组 | 0/6 | 0/6（模型层拇指位置问题，见 §5） |
  | 07 侧向（左进） | 0/3 | **3/3**（press 帧 119/136/150） |
  | 08 侧向（右进） | 0/3 | **3/3**（press 帧 122/139/154） |

- 参数在 `nz 0.36–0.46`、`se2 0.57–0.59`、`sr2 0.62–0.66`、`se3 0.72–1.0`、`sr3 0.75–0.95`
  的一段区间内都能保持该结果（§4）；但只有 2 个侧向片段，阈值余量（尤其 08 张开帧的 r2）不宽，
  建议作为**默认关闭、可配置开关**落地，并先补采侧向验证片段后再考虑默认启用。

## 1. 方法与校验

- 导出：在 `mercury_hand_pipeline.cpp` 加 `MERCURY_PINCH_DUMP=<csv>` 诊断开关，用当前
  `mercury-replay` 跑 12 段，写出每帧送入 `PinchGate::update()` 的 `PinchSample`
  （含 `index_tip/thumb_tip/wrist/middle_proximal/palm_width` 以及为姿态量新增的 `index_prox/little_prox`）；
  亮帧共 200–201 帧/段，缺失帧也保留 `valid=0` 记录。导出后的 replay CSV 与 `/tmp/suite_w4` 逐字节一致。
- Python 复刻：`tools/pinch_eval/pinch_gate.py` 逐行对照 `hg_pinch.hpp`；与 replay CSV 的
  `pinched/pressed/released` 全 12 段逐帧比对 **0 差异**，press 帧完全一致（基线 01–04 各 3、10 两次，其余 0）。
- 真值窗口：01–04/10 用基线 Mercury 捏合区间（±4 帧），05/06 用采集清单中的 MediaPipe 捏合窗，
  07/08 用 Orion 检出的捏合窗（脚本 3 次、时间窗一致）；09/11/12 无捏合。按压帧落在窗口 ±5 帧内记 TP。
- 基线（生产配置 `r2<0.48 且 r3<0.565`，release 0.58/0.68）：
  `A+10=14/14，fp=0，neg_fp=0，B(05–08)=0/12`。

## 2. 全局阈值网格（不加姿态判断）

`r2` enter 0.48→0.60 × `r3` enter 0.565→0.80（release = enter+0.10）：

| r2 enter | r3 enter | A+10 | 01–04/10 额外误触 | 负样本误触 | B (05–08) | 07 / 08 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.48 | 0.565（基线） | 14/14 | 0 | 0 | 0 | 0 / 0 |
| 0.50 | 0.65 | 14/14 | 0 | 2 | 1 | 0 / 1 |
| 0.52 | 0.70 | 14/14 | 0 | 5 | 2 | 0 / 2 |
| 0.55 | 0.70 | 14/14 | 0 | 4 | 2 | 0 / 1 |
| 0.58 | 0.75 | 13/14 | 0 | 2 | 3 | 2 / 0 |
| 0.60 | 0.80 | 12/14 | 0 | 2 | 3 | 1 / 0 |

- 08 的第二、三次捏合（r2 0.48–0.54 / r3 0.62–0.69）比 07 更深，但 08 的第一次（0.49/0.65）稍浅；
  07 三次都在 r2 0.55–0.59 / r3 0.65–0.74。
- 11 的并指（b94–128，r2 0.51–0.62 / r3 0.56–0.65，ext 2.3–2.4）和遮挡（b137–145，r2 0.46–0.53 /
  r3 0.55–0.63）与侧向捏合落在同一比例区间；12 的重叠（b62–70，r2 0.31–0.53 / r3 0.57–0.75）
  也一样。仅靠 `(r2, r3)` 绝对阈值无法区隔。
- 阈值放宽还会改变 release/arming 行为，导致 01–04/10 部分真实按压合并或漏掉（A+10 降到 12–13/14）。

## 3. 纯相对基线的 dip

对每帧算滚动 2 s（30 个有效帧）60 分位基线下的相对比值 `rel2=r2/base_r2`、`rel3=r3/base_r3`：

| 片段 | 真实捏合窗内 rel2 最小 | 窗内 rel3 最小 | 非捏合段 rel2 最小 |
|---|---:|---:|---:|
| 07 侧向 | 0.770 / 0.774 / 0.844 | 0.856 / 0.904 / 0.960 | 0.830 |
| 08 侧向 | 0.787 / 0.776 / 0.825 | 0.910 / 0.870 / 0.914 | 0.763 |
| 11 遮挡/并指（负） | — | — | **0.639**（rel3 0.681） |
| 12 双手（负） | — | — | **0.576**（rel3 0.617） |
| 09 快挥（负） | — | — | 0.707（rel3 0.789） |

侧向捏合的相对下陷反而比 11/12 的干扰更浅，因此“相对自身基线”本身不能作为召回依据，
只能先用姿态把“侧向”这个域分出来再放宽阈值。

## 4. 侧向姿态自适应门控

### 4.1 姿态量

用掌面三点 `middle_prox / index_prox / little_prox` 求法向
`n = (index_prox - middle_prox) × (little_prox - middle_prox)`，
`nz = |n_z / |n||`（相机光轴为 z）。手掌正对相机时 nz 接近 1，掌心侧对（手侧立）时接近 0。

| 片段 | nz p5 / p50 / p95 | nz<0.45 的帧占比 |
|---|---|---:|
| 01 前向 | 0.94 / 0.96 / 0.97 | 0% |
| 02 远距 | 0.78 / 0.94 / 0.98 | 0% |
| 03 低光 | 0.82 / 0.89 / 0.91 | 0% |
| 04 逆光 | 0.85 / 0.89 / 0.92 | 0% |
| 05 手背 | 0.64 / 0.87 / 0.91 | 0% |
| 06 手背 | 0.58 / 0.77 / 0.83 | 0% |
| **07 侧向** | **0.30 / 0.50 / 0.63** | **35%** |
| **08 侧向** | **0.16 / 0.32 / 0.49** | **84%** |
| 09 快挥 | 0.80 / 0.88 / 0.91 | 0% |
| 10 左手 | 0.17 / 0.74 / 0.89 | 18%（仅 10–12.5 s 侧向段） |
| 11 遮挡 | 0.64 / 0.76 / 0.85 | 0% |
| 12 双手 | 0.58 / 0.67 / 0.76 | 0% |

仅 07/08（以及 10 的侧向段）进入侧向模式，11/12 的负样本保持前向严格门限，不会被放宽。

### 4.2 选定配置与结果

```
side_nz_threshold        = 0.42   # 侧向标志：|palm_normal·z| < 0.42（对 nz 取 3 帧中值或瞬时均可）
side_enter_ratio_image   = 0.58
side_release_ratio_image = 0.64
side_enter_ratio_3d      = 0.80
side_release_ratio_3d    = 0.90
# 前向参数保持生产：enter 0.48/0.565、release 0.58/0.68、median3、ext>1.9、refractory 6
```

全 12 段结果（按压帧为 0-based 亮帧索引）：

| clip | presses | 判定 | 相对基线的变化 |
|---|---|---|---|
| 01 | 114,129,143 | 3/3 | 不变 |
| 02 | 124,137,152 | 3/3 | 不变 |
| 03 | 105,119,136 | 3/3 | 不变 |
| 04 | 117,131,145 | 3/3 | 不变 |
| 05 | — | 0/3 | 不变（手背，模型层） |
| 06 | — | 0/3 | 不变（手背，模型层） |
| 07 | 119,136,150 | **3/3** | +3（真值窗 118–127/133–142/149–159） |
| 08 | 122,138,154 | **3/3** | +3（真值窗 123–130/139–147/155–165；C++ 逐帧瞬时 nz 版；Python 3 帧中值版为 122/139/154，同一窗） |
| 09 | — | 0/0 | 无变化 |
| 10 | 93,105 | 2/2 | 不变 |
| 11 | — | 0/0 | 无变化 |
| 12 | — | 0/0 | 无变化 |

说明：
- 侧向模式里实际起决定作用的是**像面比例 r2**（侧向捏合时拇指-食指在画面内合拢，r2 从张开 ~0.60–0.78
  降到 0.48–0.59）；`r3` 只作宽松合理性约束（≥0.74 即可全过），`sr3` 也几乎不触发，
  arming/release 主要由 r2 的 0.64 完成。
- 07 的三次按压在帧 119/136/150，08 在 122/138/154（C++ 瞬时 nz 版），比真值窗起点早 1–2 帧（门控在掰合后 median3
  确认即触发，属正常提前量；MediaPipe 参考 press 在 i=137/144 等）。
- 07 第三次捏合的 r2（median3 ≈0.573）离 0.58 门限只有 ~0.01 余量；08 张开时 r2 最低约 0.60，
  离 release 0.64 只有 ~0.04 余量。这是当前最大的过拟合风险点。

### 4.3 单参数敏感性（每次只动一个参数，其余取选定值）

| 参数 | 可用范围（保持 A10 14/14、fp=0、neg_fp=0、B 无额外误触、07/08 均 3/3） | 边界行为 |
|---|---|---|
| nz_thr | 0.36–0.46 | ≤0.35：07 掉第 1 次（只剩 136/150）；≥0.47：08 掉第 3 次（只剩 122/154） |
| se2（侧向像面 enter） | 0.57–0.59 | ≤0.56：07 只剩 1 次或 0 次；≥0.60：08 出现窗 78 的额外按压（b_fp=1） |
| sr2（侧向像面 release） | 0.62–0.66 | ≤0.61：08 出现窗 41 的额外按压；≥0.67：08 第 1 次无法重新 arm（掉 1） |
| se3（侧向 3D enter） | 0.72–1.00 | ≤0.70：07 掉第 3 次（只剩 119/136） |
| sr3（侧向 3D release） | 0.75–0.95 | 范围内容易满足，几乎不由 r3 触发（不敏感） |

注：评价时 B 组（05–08）的额外按压单独记为 `b_fp`；`fp` 只统计 01–04/10，负样本 09/11/12 记 `neg_fp`。

## 5. 遗留与建议

- **05/06 手背**仍是 0/6：手背时 Mercury 的拇指尖位置本身不对（Gate1 文档已归因为模型层），
  侧向姿态门控不影响它们；需要靠 KeyNet 微调或 Orion 那类 3D 关节教师来修。
- 本实验只用了 2 段侧向数据；阈值（尤其 se2 与 sr2）是在这 2 段上得到的，存在过拟合风险。
  建议：① 把侧向门控作为 `PinchGateConfig` 的可选项默认关闭；② 补采 1–2 段带侧向捏合、
  不同角度/距离的片段做留出验证；③ 若启用，需在真机 `hand-pinch` 链路做一次 A/B（含 11 遮挡、
  12 双手回归）。
- 真值窗口：07/08 的窗口来自 Orion（脚本 3 次捏合、时间窗与采集说明一致），不是人工逐帧标注；
  若后续补采，建议同时记录人工标记。
- 已在 `hg_pinch` 落地为默认关闭的可选门控（见 §6），pipeline 默认仍走原前向门；回放用 `MERCURY_PINCH_SIDE=1`，Android 真机用全局设置 `hvrg_pinch_side 1`（见 §7）。

## 6. 落地实现（2027-01-01）

- `Monado_CV10/src/xrt/tracking/hand/mercury/hg_pinch.hpp`：
  - `PinchGateConfig` 增加 `side_nz_threshold`（默认 0，关闭）、`side_enter/release_ratio_image`（0.58/0.64）、
    `side_enter/release_ratio_3d`（0.80/0.90）；
  - `PinchSample` 增加 `index_proximal[3]`、`little_proximal[3]`；`update()` 在 `side_nz_threshold > 0` 时
    用 `middle_proximal` 与这两点算掌面法向，`|n_z|/|n| < threshold` 时用侧向比例，否则用前向比例；
    点退化/全零时 `nlen <= 1e-12`，按前向处理（不会产生 NaN）。
  - 默认配置下行为与之前逐帧完全等价（阈值 0）。
- `mercury_hand_pipeline.cpp`：填 `sample.index_proximal/little_proximal`；`MERCURY_PINCH_SIDE=1`（且非 "0"）
  时构建配置带 `side_nz_threshold = 0.42`，否则保持关闭。`ht_ctrl_emu.cpp` 的 emulator 同步填这两组点。
- 单元测试：`tools/mercury-replay/pinch_gate_test.cpp`（CMake 目标 `mercury-pinch-test`，纯头文件）覆盖
  前向捏合、默认关闭拒绝侧向比例、侧向边缘掌触发、前向掌仍走严格门、退化法向、食指伸展门、回差/释放、
  缺帧恢复，全部通过（`all checks passed`）。
- 回放 A/B（12 段，`mercury-replay`）：
  - `MERCURY_PINCH_SIDE` 未设置：12 段 CSV 与 `/tmp/suite_w4` 基线 **逐字节一致**（默认关闭无回归）；
  - `MERCURY_PINCH_SIDE=1`：仅 `l3_07_side_45_left.csv`、`l3_08_side_45_right.csv` 的
    `pinched/pressed/released` 列变化；07 bright 120/137/151（frame 119/136/150，pinch_frames 23）、
    08 bright 123/139/155（frame 122/138/154，pinch_frames 31），其余 10 段（含 01–04、10、09/11/12）输出不变。
  - 与 Python 侧向仿真结果一致（Python 3 帧中值版与 C++ 瞬时版只在 08 第 2 次按压差 1 帧，均 3/3 且在真值窗内）。

## 7. Android 设置开关、重打包与真机 A/B 工具（2027-01-01）

`MERCURY_PINCH_SIDE` 是环境变量，App 进程里 adb 无法设置；因此把开关改成 `Settings.Global` 读取并在创建管线时显式传给 JNI：

- `Cv10HandTrackingService.java`：新增 `PINCH_SIDE_SETTING = "hvrg_pinch_side"`（`1` / `true` / `on` 为开，默认关），
  仅在 Mercury 后端生效；服务启动日志变为 `hand backend=<backend> pinch_side=<0|1>`；调用
  `MercuryBridge.nativeCreate(modelsDir, calibPath, sidePinch)`。
- `MercuryBridge.java`：`nativeCreate` 增加 `boolean sidePinch` 参数。
- `mercury_hand_jni.cpp`：`nativeCreate` 接 `jboolean side_pinch`，传给 `MercuryHandPipeline::init(..., side_pinch, ...)`；
  日志 `pipeline created (models=..., side_pinch=0|1)`。
- `mercury_hand_pipeline.{hpp,cpp}`：`init` 多一个 `bool side_pinch`，`PinchState` 改为
  `PinchState(bool)` → `config(bool)`；`side_pinch` 或 `MERCURY_PINCH_SIDE`（本地诊断回退）为真时
  `side_nz_threshold = 0.42`，其余参数沿用 `hg_pinch.hpp` 默认值。`side_pinch_` 记在管线成员上。
- 注意：设置只在**新建管线**时读取，改完要重启裸手追踪（或重开 App）。

重打包（macOS 本机离线）：

```sh
JAVA_HOME=~/hvrg/jdk17/Contents/Home ANDROID_HOME=~/Library/Android/sdk \
PATH=$HOME/hvrg/mercury-probe/env2/bin:$PATH \
./gradlew --offline -Pcv10Abi=arm64-v8a :src:xrt:targets:openxr_android:assembleOutOfProcessDebug
```

产物 `src/xrt/targets/openxr_android/build/outputs/apk/outOfProcess/debug/openxr_android-outOfProcess-debug.apk`：
81,251,624 B，md5 `7232526c40510edd8ebcb955cdf25815`；`lib/arm64-v8a/libonnxruntime.so` md5
`1d922edbc594f699d821b822b0a7f017`（patched Add 内核不变）；`libmercury_hand_jni.so` 含
`pipeline created (models=%s, side_pinch=%d)`，`classes.dex` 含 `hvrg_pinch_side`。

真机 A/B 工具（`hand-pointer/tools/device_ab/`，仅标准库，读 `CV10HandTrackingService` 现有日志）：

- `ab_capture.py set --backend mercury|mediapipe --pinch-side 0|1`：写全局设置并回显；
- `ab_capture.py capture --seconds N --out FILE --analyze`：`logcat -c` 后录 `CV10HandService:I` 并即时汇总；
- `ab_capture.py analyze FILE... [--events] [--json FILE]`：离线解析
  `latency`（hand tracked 每 2 s 一条 + pinch 事件）的 n/p50/p90/p95/mean/min/max、
  `stats` 首尾差值算 `bright_fps`/`uvc_fps`/`tracked% of bright`、pinch down/up 次数与事件时间线、
  gesture 变化次数，并核对日志里的 `backend`/`pinch_side` 实际生效值。详见 `tools/device_ab/README.md`。

状态：APK 已构建完成；手机当前离线，**尚未装机/跑真机 A/B**。装机后用三组对照：MediaPipe（默认）、
Mercury + `hvrg_pinch_side 0`、Mercury + `hvrg_pinch_side 1`（重点侧向 45°/手背/遮挡动作）。
