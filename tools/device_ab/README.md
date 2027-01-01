# 真机 A/B 日志采集与统计（Mercury vs MediaPipe、侧向捏合开关）

`ab_capture.py` 用 `CV10HandTrackingService` 已有的 `Log.i` 输出做离线统计，不改动采集路径。
日志字段（均已有）：

- `hand backend=<backend> pinch_side=<0|1>`（服务启动时打印实际读取到的开关）
- `pipeline created (<backend>); waiting for stereo frames`
- `hand tracked: wrist=(...) pinch=%d gap=%.1fmm palm=%.0fmm gesture=%d raw=%d latency=%.0fms`（每 2 s 一条）
- `pinch down|up gap=%.1fmm latency=%.0fms`
- `stats frames=%d tracked=%d uvc=%d bright=%d dark=%d mismatch=%d ...`（每 5 s 一条）

## 开关

Android 侧从 `Settings.Global` 读取（`Cv10HandTrackingService`，启动管线时一次性读取，
**改完设置必须重启裸手追踪或重开 App**）：

| 设置 | 取值 | 作用 |
|---|---|---|
| `hvrg_hand_backend` | `mercury` / 其它（默认 MediaPipe） | 手追后端 |
| `hvrg_pinch_side` | `1` 开启、`0`/未设关闭（默认关闭） | 仅在 Mercury 后端生效：启用侧向姿态自适应捏合门控（`side_nz_threshold = 0.42`） |

APK 中 JNI 接口变更：`MercuryBridge.nativeCreate(modelsDir, calibPath, sidePinch)`（新增布尔参数，经
`MercuryHandPipeline::init(..., side_pinch, ...)` 传入 `PinchGateConfig`；本地诊断仍保留 `MERCURY_PINCH_SIDE` 环境变量回退）。

## 步骤

```sh
cd ~/hvrg/hand-pointer

# 0. 看当前设置
python3 tools/device_ab/ab_capture.py show

# 1. 对照组：MediaPipe（保持默认捏合）
python3 tools/device_ab/ab_capture.py set --backend mediapipe --pinch-side 0
# 在眼镜里开启/重启裸手追踪，做同一套动作（约 25 s）
python3 tools/device_ab/ab_capture.py capture --seconds 25 --out /tmp/ab_mediapipe.log --analyze

# 2. 实验组 A：Mercury，侧向门控关
python3 tools/device_ab/ab_capture.py set --backend mercury --pinch-side 0
# 重启裸手追踪，同一套动作
python3 tools/device_ab/ab_capture.py capture --seconds 25 --out /tmp/ab_mercury_s0.log --analyze

# 3. 实验组 B：Mercury，侧向门控开（重点做侧向 45°、手背、遮挡动作）
python3 tools/device_ab/ab_capture.py set --backend mercury --pinch-side 1
# 重启裸手追踪，同一套动作
python3 tools/device_ab/ab_capture.py capture --seconds 25 --out /tmp/ab_mercury_s1.log --analyze

# 4. 汇总对比
python3 tools/device_ab/ab_capture.py analyze /tmp/ab_*.log --events --json /tmp/ab_summary.json
```

`capture` 会先 `adb logcat -c` 再录 `CV10HandService:I`（`-v threadtime`），输出原始日志到 `--out`；
`analyze` 只依赖日志文件，可以离线重跑。

## 指标口径

- **latency**：`hand tracked` 里的 `latency=(now - mapped)`，即亮帧时间戳到服务拿到输出的端到端耗时（含 UVC 送达延迟、模型、后处理与 Java 侧开销），每 2 s 采样一条；`pinch down/up` 事件另有一组 latency。给出 n / p50 / p90 / p95 / mean / min / max。
- **tracked%**：`stats` 为累计计数，脚本取首尾两条的差值：`tracked% of bright`（有效跟踪帧 / UVC 亮帧，主要看这个）和 `tracked% of frames`（分母含暗帧循环，仅参考）；同时给出 `bright_fps` 和 `uvc_fps`。
- **pinch**：`pinch down` / `pinch up` 次数、事件时间线（`--events`）与事件延迟。
- **gesture**：2 s 采样中稳定手势变化的次数（粗看，非逐帧）。
- **backend / pinch_side**：核对日志里的实际生效值，避免设置没被新管线读取。

## 注意

- 服务日志的 `stats.tracked` 只在亮帧处理后累计，所以 `tracked%` 可能 >100 的情况（若 `bright` 统计滞后）会被脚本按实际比值输出，判读时以 `bright_fps` 是否正常为准。
- 设置改了但未重启手追时，日志顶部的 `backend/pinch_side` 仍是旧值，脚本会照实显示。
- 上一次会话的旧日志（如果 `logcat -c` 前没有清）可能混入 `hand backend=` 多段；`sessions` 字段会显示出现次数，最好每次 `capture` 单独存文件。
