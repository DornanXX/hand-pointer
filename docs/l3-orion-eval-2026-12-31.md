# Orion 评估（2026-12-31）：能帮我们解决什么问题 + 离线验证脚本

> 对象：<https://github.com/abundance-company/orion>（Abundance，metric 3D stereo hand tracking for egocentric video）
> 结论：**不直接替换 Mercury**；值得做的低风险路径是 ① 在 L3 片段上离线对比它能否补低光/遮挡，② 借它的双目时序 fitter/门控/增强思路，③ 若效果好且许可允许，再考虑当离线教师给 CV10 数据打伪标签微调 Mercury。

## 1. 它是什么（代码与方法页核对）

- 输入：**已去畸变、行对齐的双目视频** + 针孔 `K_left/K_right` + `baseline_m`（也支持左右不同 K）。输出：每帧左右手各 21 个 3D 关节（米，左相机系）、21×4 局部旋转、左右眼 2D、置信度、`valid/stereo/filled` 标志。
- 结构：RTMDet 检测器（`orion-s` 8.86M / `orion-tiny` 4.87M，只检测佩戴者自己的左右手，左右为独立类别）→ `StereoFTL3D` 关节模型（CSPNeXt-L 骨干 32.0M；按标定内参/基线把左右特征 warp 到同一 3D 坐标再融合，即 Stereo Feature Transform；时序 ConvRNN 记忆；每眼 21 个 2D + 直接 3D 关节，SimCC 头）→ CPU 离线 fitter（双目配对/去重、速度感知跳变门控、≤5 帧补洞、单眼 ≤10 帧桥接、世界系 One-Euro 平滑）。
- 规模/速度：`orion-s` 40.9M、`orion-tiny` 36.9M 参数；A100 89.4 stereo fps（s）/91.6（tiny），RTX 5090 整链 7.5 ms（旗舰版）；纯 Conv+BN+SiLU，官方称可整网 int8 用于 A4 内置 NPU。仓库公开的是 **PyTorch 参考推理**，没有 ONNX/NPU 部署产物。
- 输入要求：针孔、已校正行对齐。A4 示例为 3008×1170（两目各 3008×1170），60 mm 基线；训练为多基线（60/86/113.5 mm）。
- 许可：**代码 Apache-2.0**（RTMDet-s/tiny 亦 Apache-2.0），**权重 CC BY-NC-SA 4.0**（非商业、署名、衍生同许可）。`NOTICE` 还列出训练数据/模型自身的条款。**商用项目不能直接打包权重或拿它做商用教师，除非另获授权。**

## 2. 对照 Mercury 现状

Mercury 已经是双目原生且不是“MediaPipe+三角化”：

- DetNet（7.3 MB，160×160 灰度）+ KeyNet（4.0 MB）→ 每目关键点热图 + 深度热图（stereographic 域）→ **21 个关键点** → 26 自由度运动学 LM → 跨目一致性/历史；真机 XNNPACK 4 线程整链模型+前端约 **4.1 ms**，包体约 11 MB ONNX。
- 因此 Orion **没有凭空多出“21 点 / 3D / metric 深度”能力**；我们的深度同样来自双目 + 出厂标定，不靠手大小猜深度。
- 我们当前痛点（L3 回放与真机已知）：
  - l3_03 低光（FP32 捏合 3/3；a16w8 丢捏合；XNNPACK vs CPU 也出现 pressed 3 vs 1）；
  - l3_11 遮挡（tracked 169 左右；XNNPACK vs CPU 出现 169/168、pressed 0/1、pinchF 0/26）；
  - LM 对 ~1e-5 卷积数值扰动敏感，会跳到不同解分支；
  - detector 单眼/低光不一致时跟丢；运动/头转下的平滑仍可改进。
- Orion 的潜在增益点：
  1. 标定几何进网络的 stereo-native 关节模型（Stereo FTL）+ 直接预测 3D，可能减少两目 2D 关键点不一致与 LM 解分支问题；
  2. 训练域更杂（工地、手套、8× 变暗/4× 过曝），对低光/遮挡可能更稳；
  3. fitter 规则可直接借鉴：速度感知跳变剔除、单眼 ≤10 帧桥接、≤5 帧补洞、世界系 One-Euro 平滑（Monado 有 1000 Hz 头追，可把“世界系”换成头系，避免转头拖尾/模糊）；
  4. 检测门控（极线行差、视差范围、框高比、先配对再去重、高置信未配对保留）对 l3_11 类单眼不对称有参考价值。

## 3. 不能直接替换的门槛

- **算力/体积**：36.9–40.9M 参数（PyTorch FP32 权重约 150 MB 级），公开仓库无移动部署；当前 Mercury 模型约 11 MB、真机 4.1 ms。即使理论上可 int8 上 NPU，也要自己做导出/校准/精度验证。
- **输入域**：Orion 要已校正的针孔行对齐双目；CV10 是 640×480 KB4 鱼眼（每目水平约 ±70°，两台相机互偏 ~44°，双目共视约 ±45°，基线 121.6 mm），必须先做 KB4→针孔校正+裁剪，分辨率低、单色、逆光/低光，和 A4 3008×1170 RGB 工地画面差距大。
- **fitter 离线**：`fit_stereo_sequence` 是整段 clip 级处理（CPU 数秒/clip），实时要自己改成因果流式；只能先借规则。
- **许可**：权重 CC BY-NC-SA 4.0；若项目商用/再分发，不能直接进产品。

## 4. 离线验证脚本（本次新增）

目录：`~/hvrg/hand-pointer/tools/orion_eval/`

| 文件 | 作用 |
|---|---|
| `rectify.py` | 读 CV10 `calibration.bin`（KB4），用外参基线/光轴构造虚拟针孔双目（默认 640×480、HFOV 90°、fx=320、baseline 121.599 mm），生成 remap 映射并自检（投影误差、行对齐误差均为 0） |
| `run_orion.py` | 读 `.hvrds` 亮帧 → 左右眼校正 → 转 3 通道 BGR 喂 Orion → 存 `orion_tracks.npz` / `orion_summary.json` / `orion.csv` / `meta.json`（含逐帧亮帧号、时间戳、valid/stereo/filled/conf、thumb-index gap、palm、wrist/index 3D） |
| `compare_mercury.py` | 按亮帧号对齐 Mercury replay CSV 与 Orion CSV，输出逐帧对比 CSV + 汇总：tracked%、valid%、both/M-only/O-only、gap MAE/RMSE/相关系数、捏合一致率/事件数、s/frame |

运行环境（本地临时，不提交）：`~/hvrg/mercury-probe/orion/venv`（Python 3.12 + torch 2.2.2 + opencv 等）、`~/hvrg/mercury-probe/orion/src`（Orion 源码 checkout）、`~/hvrg/mercury-probe/orion/weights`（HuggingFace `abundancerobots/orion` 权重，CC BY-NC-SA）。

### 使用步骤

```sh
# 1) 自检校正几何
python3 ~/hvrg/hand-pointer/tools/orion_eval/rectify.py

# 2) 跑 Orion（先用 tiny；CPU 慢可先降采样看可行性）
~/hvrg/mercury-probe/orion/venv/bin/python \
  ~/hvrg/hand-pointer/tools/orion_eval/run_orion.py \
  --calib ~/hvrg/hand-pointer/dataset/calibration/calibration.bin \
  --weights ~/hvrg/mercury-probe/orion/weights \
  --orion-src ~/hvrg/mercury-probe/orion/src \
  --variant orion-tiny --device cpu \
  --stride 3 --max-frames 60 --dump-rect \
  --out ~/hvrg/mercury-probe/orion/out/l3_smoke \
  ~/hvrg/captures/l3-20261221/l3_01_front_clean_35.hvrds \
  ~/hvrg/captures/l3-20261221/l3_03_front_lowlight.hvrds \
  ~/hvrg/captures/l3-20261221/l3_11_partial_occlusion.hvrds

# 3) Mercury 基线（已有 /tmp/suite_w4 可跳过；没有则重跑 12 段或单段）
cd ~/hvrg/Monado_CV10/tools/mercury-replay && \
  MERCURY_MODELS=~/hvrg/mercury-probe/models ./build/mercury-replay \
  <clip.hvrds> ~/hvrg/hand-pointer/dataset/calibration/calibration.bin \
  --quiet --csv <outdir>/<clip_stem>.csv --json <outdir>/<clip_stem>.json

# 4) 逐帧对比
~/hvrg/mercury-probe/orion/venv/bin/python \
  ~/hvrg/hand-pointer/tools/orion_eval/compare_mercury.py \
  --orion-root ~/hvrg/mercury-probe/orion/out/l3_smoke \
  --mercury-root /tmp/suite_w4 \
  --out ~/hvrg/mercury-probe/orion/out/l3_smoke/compare
```

### 判读标准（先看数据再决定）

- **覆盖**：在 l3_03（低光）/l3_11（遮挡）上 Orion `valid` 是否能接近或超过 Mercury `tracked`；`stereo` 比例与 `filled` 占比是否合理（`filled` 过高要警惕补洞幻觉）。
- **一致性**：双方都 tracked 的帧上，thumb-index `gap_mm` 的 MAE/RMSE 与相关系数、捏合状态一致率/事件数；若 gap 系统性偏大/偏小，先查校正/坐标系/拇指-食指关节定义，而非直接判失败。
- **3D 稳定性**：Orion wrist z / palm_mm 的时间抖动、`reproj_px`、换手/侧向是否稳；对比 Mercury 的 `gap_mm/palm_mm` 波动。
- **算力**：CPU s/frame 只用于可行性；真机可行要看参数量 + 导出/量化后模型大小与延迟，当前不建议直接上 Orion 模型。
- 如低光/遮挡明显更好：先确认许可/商用边界，再评估“离线教师伪标签微调 Mercury”或移植 fitter 规则；如无明显优势：只采纳规则与增强思路，不投入模型替换。

## 5. 首轮离线结果（2026-12-31，orion-tiny，Mac x86_64 CPU）

环境：`~/hvrg/mercury-probe/orion/venv`（Python 3.12 / torch 2.2.2 / opencv 4.10），
权重 `orion_32m_stereo_ftl.safetensors`（128,299,308 B）+ `orion_tiny_det_rtmdet_tiny.safetensors`
（22,272,144 B），来自 `hf-mirror.com/abundancerobots/orion`（**CC BY-NC-SA 4.0**）。

校正：640×480、HFOV 90°、fx=fy=320、cx,cy=(320,240)、baseline 0.121599 m；`rectify.py` 自检投影误差/行失配 = 0.0 px。
l3_01 / l3_03 / l3_11 均为全量亮帧（200 / 201 / 201），`--stride 1`；CPU 推理 0.42–0.53 s/帧，模型加载约 70 s。
（视觉核对：校正后左右目正确行对齐，手的位置有合理视差；曾发现脚本 bug 把左眼图同时喂给右眼映射，已修复并重跑。）

对比所用 Mercury 基线为 `/tmp/suite_w4`（12-28 生产默认 worker=4 回放，`l3_01` 191/200、`l3_03` 192/201、`l3_11` 169/201）。
Orion 捏合判据使用移植自 Mercury `PinchGate` 的版本（`enter_ratio_3d=0.565`、`release=0.68`、image 0.48/0.58、食指伸展门控），不是绝对 45/55 mm。
`side=auto` 时按 clip 主导手，并在该手无效帧回退另一只手（l3_01 有 93 帧回退）。

| clip | Mercury tracked% | Orion valid%（stereo%） | both / M-only / O-only | gap MAE / RMSE（mm） | gap r | 捏合一致率（Orion vs Mercury 帧数） | 按压事件 M/O |
|---|---:|---:|---|---:|---:|---|---:|
| l3_01 前向净场 | 95.5 | **98.5（98.0）** | 188 / 3 / 9 | **6.34 / 7.53** | 0.955 | **97.9%**（18 / 22；TP18 FN4 FP0） | 3 / 3 |
| l3_03 低光 | 95.5 | **100.0（100.0）** | 192 / 0 / 9 | **4.36 / 6.12** | 0.956 | **96.9%**（28 / 26；TP24 FN2 FP4） | 3 / 3 |
| l3_04 逆光 | 95.5 | **100.0（100.0）** | 191 / 0 / 9 | **3.49 / 4.62** | 0.982 | **98.4%** | 3 / 3 |
| l3_07 侧向（左进） | 94.5 | **100.0（100.0）** | 189 / 0 / 11 | 17.64 / 20.41 | 0.426 | 83.6% | **0 / 3** |
| l3_08 侧向（右进） | 84.6 | **100.0（99.5）** | 170 / 0 / 31 | 11.76 / 14.02 | 0.465 | 83.5% | **0 / 3** |
| l3_10 左手 | 95.5 | **100.0（97.5）** | 191 / 0 / 9 | 7.60 / 12.46 | 0.848 | **99.0%** | 2 / 2 |
| l3_11 遮挡 | 84.1 | **100.0（99.0）** | 169 / 0 / 32 | 10.38 / 13.95 | 0.821 | **77.5%**（38 / 0；FP38） | **0 / 1** |
| l3_12 双手 | 95.5 | **100.0（100.0）**（双手各 200/200） | 191 / 0 / 9 | 13.04 / 14.40（auto=lh）；**5.93 / 7.24（rh，Mercury 主手）** | 0.247（lh）/ 0.338（rh） | **100%** | 0 / 0 |

### 数据解读

1. **低光（l3_03）是 Orion 表现最好的一段**：覆盖 100%（Mercury 95.5%，9 帧 Mercury 预热/低光未锁），
   gap 与 Mercury 的 MAE 4.36 mm、相关 0.956，捏合一致率 96.9%，三次按压全对（TP24/FN2/FP4，阈值口径已对齐）。
   说明它的曝光增强/双目直接 3D 在 CV10 低光上是真有效，不只是“能跑”。
2. **净场（l3_01）整体一致，但手性分类会中途翻面**：同一只右手前 93 帧被 Orion 判为 `left`、之后 104 帧判为 `right`（另有 3 帧未检出）
   （`side` 状态只在 ~第 93 帧切一次）；合并回退后 valid 98.5%、gap MAE 6.34 mm、捏合 97.9%、3/3 按压。
   说明 Orion 的左右手类别在我们校正后的图像域不可直接信，需要自己做手性/轨迹关联（或只用单侧）。
3. **遮挡（l3_11）的“100% 覆盖”不是免费午餐**：Mercury 漏 32 帧（6.7–11.1 s 并指/被另一只手遮住）；
   Orion 全程 valid 并 stereo 99%，但遮挡段（b130–167）把拇指-食指 gap 从 Mercury 的 55–75 mm 压到 33–45 mm，
   穿过 0.565×palm 门限并保持 38 帧 → 误报 1 次按压（真值是全程不捏合）。
   也就是说 Orion 在重度遮挡下是“用错的关节补满覆盖”，其 `valid` 标志本身不能当可信度用；
   若当教师必须加双目一致性/与 Mercury 一致帧过滤，且遮挡段不能直接学。
4. **成本**：orion-tiny 36.9M 参数、pose 权重 128 MB；当前 CPU 0.43–0.52 s/帧（Mac x86_64，含检测 + 双目关节 + 离线 fitter）。
   即使换 `orion-s`（检测器更大）也不会改变量级；与 Mercury 真机 4.1 ms 相差约两个数量级，
   且仓库无 ONNX 导出/量化脚本，上端侧需要重做导出 + int8 + 校准，不是短期工作。
5. **结论（先看数据后的判断）**：
   - 不值得现在用 Orion 替换 Mercury 或投入端侧部署；
   - 明显值得借的：**双目检测极线门控、速度感知跳变门控、单眼 ≤10 帧桥接/≤5 帧补洞、头/世界系 One-Euro 平滑**（可先在 `hg_sync`/`hg_pinch` 层低成本试验）；
   - 若继续走“离线教师”路线：只把 Orion 当**低光/净场段的伪标签源**（l3_03 表现好），用双目一致性 + 与 Mercury 一致（gap 误差 < 阈值）过滤，**遮挡段不使用**；
     并且先确认 CC BY-NC-SA 4.0 对项目的适用性（非商用/研究可以，商用需另获授权或改自训）。
   - 下一步若要扩大证据：跑剩余 L3（04 逆光、07/08 侧向、10 左手、12 双手）确认 Orion 在侧向/逆光/双手的覆盖与手性错误率；否则只做后处理移植与低光伪标签可行性验证。

### 第二轮：剩余 5 段（04 逆光 / 07·08 侧向 / 10 左手 / 12 双手，12-31 晚）

数据：`~/hvrg/mercury-probe/orion/out/l3_rest/`（`--variant orion-tiny --stride 1`，CPU 0.41–0.64 s/帧，
5 段共约 9 min 含加载）；对比在 `out/l3_rest/compare/summary.md`。l3_12 额外存了按右手的逐帧表
`l3_12_two_hands_compare_rh.csv`（见下）。

1. **逆光 l3_04 与净场/低光同档**：覆盖 100%、gap MAE 3.49 mm / r 0.982，捏合 98.4%，3 次按压与 Mercury 逐帧吻合
   （Orion 118–122/131–137/145–151 vs Mercury 117–123/131–137/145–152）。Orion 的灰度域增强对逆光剪影同样有效。
2. **左手 l3_10 正常**：覆盖 100%（Mercury 缺最前 9 亮帧）、gap MAE 7.60 mm / r 0.848、捏合 99.0%、2/2；
   Orion 手性全程判为 `lh`（valid_lh=200，仅 5 帧多余 `rh`），左手类别正确。
   较差的帧集中在捏合段与手背/侧向段（|Δgap|>10 mm 共 42 帧，其中 i92–115 捏合、i123–133 手背）。
3. **侧向 07/08 是 Orion 的新短板，但有一个反直觉的亮点**：
   - **绝对 gap 有系统正偏**：张开手时 Orion gap ≈ 83–92 mm（07）/ 73–82（08），Mercury ≈ 60–71 / 62–73，
     偏大 ~+15–25 mm；mae 17.6 / 11.8 mm，r 仅 0.43 / 0.47（侧向薄片下 3D 关节精度明显下降）。
   - **但捏合事件 3/3 全部检出**：Orion 在 07 的 118–127 / 133–142 / 149–159 和 08 的 123–130 / 139–147 / 155–165
     出现清晰下陷（gap 降到 29–35 mm），与脚本的 3 次捏合及时间窗一致（MediaPipe 仅 2/3 和 1/3）；
     Mercury 两段都是 0 presses（3D ti 最小 44.3 / 48.2 mm，从未过门限）。
     原因是 Orion 的 Palm 也随侧向变大（比例门限 `0.565×palm` 未被绝对偏置卡死），而 Mercury 的 ti 门限失效。
     这说明 **侧向捏合检测是 Mercury 的现存弱点**，Orion 的相对门控思路值得借鉴；
     但 Orion 在该姿态下不能当绝对 gap 真值（若做教师需排除侧向或只学相对量）。
   - 覆盖方面 Orion 100% vs Mercury 94.5% / 84.6%（Mercury 缺前 9–13 帧预热及 08 的中段失锁）。
4. **双手 l3_12**：
   - Orion 双手均全程 valid + stereo（`valid_lh=200, valid_rh=200`），包括两掌重叠段（Mercury 实时管线该段抑制、回放 CSV 为单主手 191/200）；
     双手均 0 捏合（与真值一致，无 l3_11 那种误触）。
   - **对比脚本的 tie-break 需要人工指定手**：`side=auto` 在双手都 200 帧有效时选 `lh`，但 Mercury 回放 CSV 的单主手实际对应
     Orion 的 `rh`——`rh` 与 Mercury 的 gap 中位差仅 **+0.32 mm**、MAE 5.93 mm、均值 81.18 vs 81.05；
     `lh` 则要差 13.04 mm（均值 68.9 vs 81.2）。因此 l3_12 的 auto 行不可直接引用，应以 rh 行为准。
   - `rh` 的 r 仅 0.338 不代表精度差：Mercury 的 gap 在整段里 std 7.58 mm（范围 58.5–94.8，疑为主手在两手间/姿态间漂移），
     Orion 的同一只手只有 std 1.31 mm（76.9–86.1）；双手张开不捏合时 gap 本来就近似常数，低相关是低方差所致。
   - 手性：Orion 同时给出两只手（左右各一），未出现 l3_01 那种整段翻面；在双手同框场景下不能只依赖单一 side。

### 第三轮：剩余 4 段（02 远距 / 05·06 手背 / 09 快速运动，2027-01-01 早）

数据：`~/hvrg/mercury-probe/orion/out/l3_rest2/`（orion-tiny，CPU 0.49–0.67 s/帧，4 段约 8 min 含加载）；
对比在 `out/l3_rest2/compare/summary.md`。至此 **12/12 段全部跑完**。

| clip | side | M tracked% | O valid%（stereo%） | both / M-only / O-only | gap MAE/RMSE (mm) | gap r | 捏合一致率 | M/O presses |
|---|---|---:|---:|---|---:|---:|---:|---:|
| l3_02 远距 50 cm | rh | 89.1 | **100.0（100.0）** | 179 / 0 / 22 | 10.20 / 11.85 | 0.955 | 99.4% | 3 / 3 |
| l3_05 手背 35 cm | rh | 95.5 | **100.0（100.0）** | 191 / 0 / 9 | 11.47 / 18.38 | 0.941 | 85.3% | **0 / 3** |
| l3_06 手背 50 cm | rh | 94.5 | **100.0（100.0）** | 188 / 0 / 11 | 14.71 / 23.53 | 0.727 | 86.2% | **0 / 3** |
| l3_09 快速运动 | lh | 80.0 | **91.0（90.5）** | 159 / 1 / 23 | 5.68 / 6.55 | 0.160 | 100.0% | 0 / 0 |

1. **远距 02 与正面同档**：Orion 覆盖 100%（Mercury 89.1%，缺前段/预热 22 帧），gap r 0.955，捏合 99.4% 且 3/3
   与 Mercury 逐帧一致（124–129/137–142/152–157 vs 124–129/137–142/152–158）；绝对 gap 均值 Orion 偏小 ~4–5 mm
   （张开 ~95–101 vs Mercury ~108–112），MAE 10.2 mm 一部分来自这个系统偏置。
2. **手背 05/06：Orion 3/3 检出，Mercury 0/3**（Gate 1 文档归因于手背时 Mercury 拇指尖位置错误）。
   Orion 的 3 个捏合窗与脚本/MediaPipe 参考一致（05: 114–122/129–137/146–155；06: 111–117/126–134/142–151）。
   代价是绝对 gap 误差大（MAE 11.5 / 14.7 mm；06 的 r 0.727），且这是“Orion 检测/ Mercury 未检测”导致的
   捏合一致率 85–86%（非 Orion 误触）。即手背捏合是 Mercury 另一个模型层短板，Orion 能补上事件级，但数值仍粗糙。
3. **09 快速运动**：Orion 覆盖 91.0%（含 6 帧 fallback；Mercury 80.0%，缺出画段 b110–140 等）且 0 误触；
   gap 均值 88.3 vs 83.7 mm、std 2.8 vs 4.3（Mercury 抖动更大），r 0.160 是因为整段无捏合、gap 近似常数，
   lag 扫描 -5..+5 帧均无相关峰（不是滞后）。**但 Orion 把右手整段标成了 `lh`**（valid_l=176 vs valid_r=6），
   再次说明左右手类别不可靠（继 l3_01 翻面后的第二次）。

### 更新后的结论

- **不建议替换 Mercury** 的结论不变（成本、输入域、许可），新增证据：Orion 的强项是低光/逆光/左手/遮挡覆盖与侧向捏合检出，
  弱项是侧向绝对 3D gap（正偏 +15–25 mm）与遮挡段虚假关节；左右手类别在部分片段仍会翻转（l3_01 首 93 帧全反）。
- **最值得借鉴的是侧向捏合的相对比例门控**：Mercury 在 07/08 均 0/3 按压（3D ti 最小 44.3/48.2 mm），
  而 Orion 用 `gap/palm` 相对门在同样侧向片段 3/3 检出（下调到 29–35 mm）。值得在 `hg_pinch` 做一次离线参数试验：
  把绝对 ratio_3d 门限从 `0.565` 放宽或改为对手型尺度/侧向角自适应，看能否补上 Mercury 侧向漏检又不引入 l3_12 那种误触。
- **离线教师仍只限正面低光/逆光/净场**（01/03/04 与左手 10）：侧向不能用绝对 gap，遮挡不能用（l3_11）；双手若要用需先做手-手关联。
- **12/12 段已全部跑完**。综合：Orion 在覆盖（12 段均 ≥91%，多数 100%）、低光/逆光/远距/左手/遮挡/侧向/手背的
  捏合事件检出上强于 Mercury（侧向 07/08 3/3+3/3、手背 05/06 3/3+3/3，Mercury 均 0），但绝对 3D gap 在侧向/手背/远距
  偏差 10–20 mm、遮挡段会补出错误关节、手性标签会翻面（l3_01、l3_09）。
- 已据第二轮线索完成 `hg_pinch` 侧向离线参数试验（`docs/l3-pinch-side-gate-2027-01-01.md`）：
  用掌心法向做姿态自适应（nz<0.42 侧向模式，r2 enter 0.58/release 0.64、r3 enter 0.80/release 0.90），
  12 段上 01–04 12/12、10 2/2、09/11/12 0 误触、07/08 各 3/3；默认关闭、参数/风险见该文档。


## 6. 待办

- [x] 下载权重并跑通 l3_01 / l3_03 / l3_11 的离线全量对比
- [x] 根据首轮数据给出“先不替换、借后处理/低光伪标签”的结论（见 §5）
- [x] 跑剩余 5 段（04 逆光 / 07·08 侧向 / 10 左手 / 12 双手）并更新结论（见 §5 第二轮）
- [x] 补跑 02/05/06/09（远距、手背、快速运动）——12/12 完成（见 §5 第三轮）
- [x] `hg_pinch` 侧向比例门控离线参数试验（`docs/l3-pinch-side-gate-2027-01-01.md`）
- [ ] 若要继续离线教师路线：先确认权重 CC BY-NC-SA 4.0 的项目适用性
