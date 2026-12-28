# 多视角 worker 非确定性根因与修复（2026-12-28）

## 0. 结论

- 12 月初报的「多视角 worker 线程导致回放非确定性」**不是** KeyNet 双视角并发数值问题，根因是
  `DEBUG_GET_ONCE_BOOL_OPTION(mercury_enable_enhance, "MERCURY_ENHANCE", true)` 的**惰性初始化数据竞争**：
  首帧左右眼手检测并发进入 worker 时，一个线程把 `gotten` 置 true 后尚未写入 `stored`，另一个线程看到
  `gotten == true` 直接返回零初始化的 `false`，于是该视角在这一帧**跳过了 median3 + CLAHE 增强**。
- 首帧检测框因此偏移（例：view1 conf 0.9927 / size 240.17 vs 0.9774 / 260.01，正好等于 `MERCURY_ENHANCE=false`
  的结果），后续关键点/运动学 LM 进入不同解分支，放大成 103.095 / 107.667 / 124.19 mm 三种首帧 gap。
- 修复：创建线程在初始化阶段（`t_hand_tracking_sync_mercury_create`，单线程）读取一次 `MERCURY_ENHANCE`
  缓存进 `tuneable_values.enable_enhance`，检测 worker 只读该缓存，不再在并发路径调用 `DEBUG_GET_ONCE_*`。
- 验证：`MERCURY_WORKER_THREADS=4`（生产默认）下 l3_01 连跑 20 次 CSV 逐字节一致且与 worker=1 基线一致；
  12 段套件 worker=4 与 worker=1 的 CSV 全部逐字节一致（JSON 仅 `wall_ms` 不同）。`run_l3_suite.sh`
  不再强制 `MERCURY_WORKER_THREADS=1`，恢复生产默认 4。

## 1. 现象

- `MERCURY_WORKER_THREADS=4` 跑 l3_01（default `MERCURY_ENHANCE=true`）：同一二进制多次运行出现
  `pinch_frames` 0 或 22、首帧 gap 103.095 / 107.667 / 124.19 mm 等不同结果；`worker=1` 永远一致（107.667）。
- 旧 ORT（env2 1.23.2）与 patched ORT、CPU/XNNPACK 都复现，与 XNNPACK Add 内核无关。

## 2. 定位过程

**临时插桩**（仅本地调试，未提交）：在 `run_hand_detection_unsafe` 末尾打印每个 view/hand 的检测结果、在
`run_keypoint_estimation_unsafe` 末尾打印 `active / is_hand_explicit / 21 点聚合 / curl[0]`、在 keypoint
`wait_all` 后打印聚合输出，带 `ts_ns` 和线程 id；对比分叉运行的日志（先按 `(tag, ts, view, hand)` 归一化，
消除线程打印顺序差异）。

**定位**：l3_01 两次运行（worker=4）首个数值差异出现在**第 0 帧检测**（不是关键点）：

| 输出 | run A（正常） | run B（分叉） | `MERCURY_ENHANCE=false` 参考 |
|---|---:|---:|---:|
| view0 det conf / size | 0.993633 / 217.44 | 0.993633 / 217.44 | 0.996300 / 230.60 |
| **view1 det conf / size** | **0.992671 / 240.17** | **0.977439 / 260.01** | **0.977439 / 260.01** |

分叉 run 的 view1 检测输出与关闭增强的参考**逐位相同**，说明这一帧只有 view1 没做增强。首帧检测框不同
直接导致 view1 关键点采样 ROI 不同（KPT 输出也随之分叉），LM 从不同初值收敛到不同解分支并持续。

**根因**：`src/xrt/auxiliary/util/u_debug.h` 的宏展开为：

```c
static bool gotten = false;
static bool stored;
if (!gotten) {
    gotten = true;                                  // 先置位
    stored = debug_get_bool_option(name, _default); // 后写值
}
return stored;                                      // 竞争线程会读到 0/false
```

首帧若进入 `dispatch_and_process_hand_detections` 的双视角分支（`hand_size_refinement.isOptimizing()` 或
`detection_model_in_both_views`），左右眼检测会并发调用 `debug_get_bool_option_mercury_enable_enhance()`；
线程交错即出现「一个 view 用 true、另一个 view 用 false（甚至两线程都算作尝试）」。`debug_get_bool_option()`
内部调用的 `debug_get_bool_option_print()` 也是同一宏，同样有数据竞争（只影响是否打印选项日志）。

## 3. 修复

改动 4 个文件（`Monado_CV10`）：

1. `hg_debug_instrumentation.hpp`：`hg_tuneable_values` 增加 `bool enable_enhance = true;`（注释标明初始化时读取）。
2. `hg_model.cpp`：保留 `DEBUG_GET_ONCE_BOOL_OPTION` 定义，导出 `mercury_get_enable_enhance()` 供创建线程调用；
   `run_hand_detection_unsafe` 改用 `hgt->tuneable_values.enable_enhance`（worker 不再调用 once getter）。
3. `hg_sync.hpp`：声明 `mercury_get_enable_enhance()`。
4. `hg_sync.cpp`：在 `t_hand_tracking_sync_mercury_create` 的 tuneable 初始化段（主线程、任何任务提交前）执行
   `hgt->tuneable_values.enable_enhance = mercury_get_enable_enhance();`。
   同时把 `MERCURY_WORKER_THREADS` 注释改为纯诊断开关，默认仍 4。

`tools/mercury-replay/scripts/run_l3_suite.sh` 删除 `MERCURY_WORKER_THREADS:-1` 的默认导出，回放恢复默认 4。

## 4. 验证

- l3_01，worker=4 连跑 20 次：CSV md5 全部 `11b49474f3…`，与 worker=1 基线一致；`pinch_frames=22, presses=3`。
- 12 段套件（01–12），worker=1 vs worker=4：`*.csv` 全部逐字节一致；JSON 除 `wall_ms` 外所有字段一致。
- `MERCURY_ENHANCE=false`（worker=4）仍生效且稳定：l3_01 `pinch_frames=0, presses=0`（增强确有实际影响）。
- 结果汇总（worker=4，默认增强）：l3_01/02/03/04 各 3 次按压，l3_10 左手 2 次；l3_05–09/11/12 0 次，
  与 `docs/session-2026-12-27.md` §6 基线一致。

## 5. 遗留

- `DEBUG_GET_ONCE_*` 宏族本身仍非线程安全（`u_debug.h` 上游代码）。当前 mercury 并发路径唯一调用点已消除；
  若后续在 worker 中新增 option 读取，应在创建线程预热/缓存，或把宏改为平台级 once 初始化。
- `MERCURY_ORT_EP` / `MERCURY_ORT_THREADS` 在 `OnnxWrapper` 构造函数中用 `std::getenv`，各 session 在创建
  线程串行构造，目前无并发写环境的问题；仅提醒不要在 worker 中动态改 env。
