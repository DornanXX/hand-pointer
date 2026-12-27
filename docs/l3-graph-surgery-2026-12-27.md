# XNNPACK 图手术预研记录（2026-12-27）

> 对应 `docs/l3-gate2-ep-followup.md` 方向 R2（XNNPACK 覆盖率与图手术）。
> 结论：**图手术可消掉尾部/控制类 fallback 节点，但 96–97% 的跨区张量量来自 22 个残差 Add；
> ORT 1.22（乃至 main）XNNPACK EP 都不支持 Add/Concat 等，升级 ORT 无解。** 实测把 FC 尾改 Conv + BN 折叠
> 后数值等价（det max abs diff 3.6e-7），分区明显减少，但 host L3 回放 5/12 段发生变化
> （l3_10 左手捏合 2→0、l3_11 遮挡 0→1 次误捏合），属于下游 26-DoF 求解器在阈值/分支上的混沌放大。
> 判定：完整图手术不直接进主线；纯位精确清理无收益；真正杠杆是给 XNNPACK EP 补 Add 内核
> （或改模型结构/训练），不是图改写本身。

## 1. XNNPACK EP 支持面（ORT v1.22.0 源码核实）

`core/providers/xnnpack/detail/node_support_checker.cc`（v1.22.0 与当前 main 基本一致）：

- 原生支持（`IsNodeSupported`）：`Conv`、`ConvTranspose`、`QLinearConv`、`MaxPool`、`AveragePool`、
  `Resize`、`Gemm`、`MatMul`、`Softmax`（FP32 实际 8 个）；
- 仅通过**融合**支持：`Clip`、`Relu`，且要求输入直接来自 `Conv` / `MaxPool` / `AveragePool`
  且 min/max 为常量（`ClipReluChecker`）；
- 其余全部回落 CPU EP：`Add`、`BatchNormalization`、`Flatten`、`Reshape`、`Unsqueeze`、`Mul`、
  `Concat`、`Slice`、`Sigmoid`、`Pad` 等。**Add 在 v1.22 和 main 都不支持**，`xnnpack/math/` 下只有
  gemm/matmul/softmax —— 升 ORT 版本解决不了残差 Add。

## 2. 静态分区账本（`partition_ledger.py`，按上面的规则近似）

> 本机没有 XNNPACK EP（host ORT 1.22.2 仅 CPU），用静态规则统计：同类别节点连通分量为一个分区，
> 边界量 = 跨 XNNPACK↔CPU 的每条边张量元素数之和（proxy，不是真机实测；真机 verbose 分区日志为准）。
> no-op `Pad`（pads 全 0）按 ORT level-1 消除处理；`Clip` 按上述融合规则计入原生侧。

| 模型 / 版本 | 节点 | 原生(+融合Clip) | fallback | XNNPACK 分区 | CPU 分区 | 边界边 | 边界元素 | Add 占边界元素 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DetNet 原始 | 108 | 88 (+34) | 20 | 14 | 12 | 35 | 102,800 | 96.7% |
| DetNet 术后 | 106 | 90 (+36) | 16 | **11** | **6** | 26 | 99,368 | 100% |
| KeyNet 原始 | 107 | 81 (+27) | 26 | 18 | 11 | 40 | 904,654 | 96.0% |
| KeyNet 术后 | 102 | 83 (+29) | 19 | **14** | **9** | 34 | 901,600 | 96.3% |
| KeyNet 位精确清理 | 104 | 81 (+27) | 23 | 18 | 11 | 40 | 904,654 | 96.0% |

- 原始 fallback 节点构成：DetNet = Add 10 + Flatten 1 + BN 2 + 未融合 Clip 2 + Slice 4 + Sigmoid 1；
  KeyNet = Add 12 + 未融合 Clip 3 + Reshape 2 + Unsqueeze 3 + Mul 1 + Concat 1 + Flatten 2 + BN 2。
- 结构结论：**残差 Add 把主干切成 11 / 14 个 XNNPACK 分区**（DetNet 10 个 Add → 11 段；KeyNet 12 个）
  且占 96–97% 边界张量量（例如 KeyNet 首批 block `[1,32,64,64]` 每处 131,072 元素 × 3 条边）。
  尾部/控制类手术只能把剩余的 3–4% 抹掉。

## 3. 图手术实现与数值等价

脚本 `Monado_CV10/tools/mercury-bench/surgery/`：`graph_surgery.py`、`partition_ledger.py`、`README.md`。
产物在 `~/hvrg/mercury-probe/quant/models_surg/`（含原名副本供 `mercury-replay`）与 `models_exact/`。

**改动（full）**
1. **DetNet FC 尾 → Conv**：`Flatten+Gemm_164 (1440→256)+BN_165` → `Conv3×3 160→256`（BN 折进 weight/bias）；
   `Gemm_169 (256→8)+BN_170` → `Conv1×1 256→8`；`Gemm_174 (8→8)` → `Conv1×1 8→8`；末尾加一个
   `Reshape [1,8]` 接回原 `Slice`/`Sigmoid` 输出尾（保持输出名/shape 不变）。BN 折叠后两个 `Clip`
   直接跟在 Conv 后，可按 XNNPACK 规则融合。
2. **KeyNet extras/curls 头 → Conv**：`AvgPool(2×2)→Flatten→Gemm(640→128)→BN→Clip→Gemm` 改为
   `Conv2×2 160→128`（BN 折叠，Clip 跟在 Conv 后）+ `Conv1×1 128→8 / 128→10` + `Reshape [1,8]/[1,10]`；
   输出名/shape 不变。
3. **KeyNet 控制节点**：3 个 no-op `Pad`（pads 全 0）删除；`Unsqueeze×3 + Mul(useLastKeypoints, prior)`
   改为 `Mul([1] 标量, [1,32,16,16])` 直接广播（opset 13 numpy 广播），`Unsqueeze` 全删。

**数值等价（host ORT CPU）**
- DetNet：576 帧全部输出 max abs diff **3.58e-7**；
- KeyNet：563 个 crop、`useLastKeypoints=0/1` 两种：`heatmap_xy`/`heatmap_depth` max abs diff **0**；
  `scalar_extras` ≤3.81e-6，`curls` ≤1.43e-6；
- 纯清理模式（`--det-mode skip --kpt-mode exact`）：输出 **bit-exact 0**。

## 4. 12 段 L3 生产路径回放（`mercury-replay`，标定无关）

| clip | FP32 基线 | full 术后 | 差异 |
|---|---|---|---|
| l3_01 正面 | 191 track / 3-3 / pinchF 22 | 191 / 3-3 / **21** | pinchF -1 |
| l3_02 正面远 | 179 / 3-3 / 19 | 同左 | 一致 |
| l3_03 低光 | 192 / **3-3** / 26 | 192 / **2-2** / **20** | 丢 1 次按压 |
| l3_04 逆光 | 191 / 3-3 / 22 | 同左 | 一致 |
| l3_05–08 手背/侧向 | 191,188,189,170 / 0-0 | 同左 | 一致 |
| l3_09 快速运动 | 160 / 0-0 / stable[None=61,Palm=99] | 160 / 0-0 / **[None=4,Palm=156]** | 手势 None 61→4 |
| l3_10 左手 | 191 / **2-2** / pinchF 19 / raw None 0 | 191 / **0-0** / pinchF **0** / raw **None 23**, stable[24,0,167] | 捏合全丢 + 手势乱 |
| l3_11 部分遮挡 | 169 / 0-0 / pinchF 0 | **161** / **1-1（误捏合）** / pinchF **19** | 掉跟踪 + 误触 |
| l3_12 双手 | 191 / 0-0 | 同左 | 一致 |

- 分模型隔离（同一组 clip）：
  - 仅 DetNet 术后：l3_10 `2→1` 按压、pinchF `19→11`；l3_11 `0→1` 误按、pinchF `0→13`、tracked 169→169；
  - 仅 KeyNet 术后：l3_10 `2→1`、pinchF `19→10`；l3_11 `0→3` 误按、pinchF `0→50`、tracked `169→165`。
- 仅 KeyNet 位精确清理（输出 diff 0）：l3_01/03/10/11 回放与基线**逐项一致**。
  → host 回放本身是确定性的；差异来自 1e-7 量级的浮点重排被下游运动学求解/阈值链离散放大
  （l3_10 左手/ l3_11 遮挡/ l3_03 低光本就贴着阈值，quant 预研里也在这几段翻车）。
  **"数学等价"不等于"回放行为等价"**，任何会改浮点累加顺序的图改写都必须重跑 12 段 + 阈值重验。

## 5. 判定与下一步

- **完整图手术不直接进主线**：预期收益小（边界张量量只降 3.3% / 0.3%，省下的都是尾部和控制节点），
  但 l3_10/l3_11 在 1e-7 浮点扰动下出现丢捏合/误捏合，风险/收益不划算。真机收益未测
  （本机无 XNNPACK；Android `mercury_bench --ep xnnpack --models <surgery_dir>` 可直接对比，
  若实测 <0.2–0.3 ms 直接关掉此方向）。
- **位精确清理**（KeyNet Pad/Unsqueeze，输出 bit-exact、回放一致）可做但不改变分区与边界量，
  对延迟无可见收益，不必单独上线。
- **真正的杠杆**（按优先级）：
  1. **给 XNNPACK EP 补 `Add` 内核**：XNNPACK 库本身有 `xnn_define_add2`，ORT EP 只需注册 Add 的
     NodeSupport + kernel（需从源码构建 ORT；上游在 v1.22 与 main 均无此支持，可提 PR 或本地补丁）；
     消掉 22 个 Add 即可把 96–97% 的跨区边界和 11/14 个 XNNPACK 分区合并成 1 个。`Concat`/`Flatten`
     等控制节点对延迟影响小，可暂不管。
  2. 若不想动 ORT 源码：接受 CPU EP 的 NCHWc 路径（它把 Add 融进 Conv 的 residual，当前 9.8–10 ms），
     XNNPACK 保持现状（7.8 ms）。
  3. 模型结构/训练侧去掉残差或换可融合结构 — 需重新训练，不在本轮范围。
- R2 其余项未动、待真机：① per-session 线程（det XNN 1 线程最快 2.90 ms、kpt 2 线程 3.76 ms）；
  ② `.ort` 格式/加载时间与包体；③ 真机 verbose 分区日志核对上面的静态账本。

## 6. 复现

```sh
cd Monado_CV10/tools/mercury-bench/surgery
python graph_surgery.py --models ~/hvrg/mercury-probe/models --out ~/hvrg/mercury-probe/quant/models_surg
python partition_ledger.py ~/hvrg/mercury-probe/models/*.onnx \
       ~/hvrg/mercury-probe/quant/models_surg/grayscale_*.onnx
# 回放：MERCURY_MODELS=<dir> ../../../mercury-replay/scripts/run_l3_suite.sh <calib> <out> <clips>
```

工作数据：`~/hvrg/mercury-probe/quant/{models_surg,models_exact,models_mix_det,models_mix_kpt,replay_full/surg}`；
代码提交 `Monado_CV10 c8f6ade`。


## 7. 后续（2026-12-27 晚）：XNNPACK EP Add 内核已实现

按 §5 的第 1 条杠杆完成主机预研：给 ORT v1.22.0 XNNPACK EP 补了 float32 rank-4 Add 内核 + layout transform NHWC 转换，
**22 个残差 Add 全部从 CPU fallback 消失**（DetNet 10 + KeyNet 12），跨区边界量预计 -96.7% / -94.2%，
模型级数值与 CPU 差 ≤1.3e-5、关键点质心差 0 px；回放 A/B（Add 在 XNNPACK vs Add 回退 CPU）逐帧完全一致。
完整报告：`docs/l3-xnnpack-add-kernel-2026-12-27.md`，补丁与脚本：`Monado_CV10/tools/ort-xnnpack-add/`。
本报告的 FC→Conv 完整手术仍不建议进主线（Add 已解决，手术收益更小且会引入 1e-7 级行为翻转）。
