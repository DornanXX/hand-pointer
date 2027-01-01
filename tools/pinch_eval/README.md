# hg_pinch offline parameter experiments

Tools for tuning Mercury's `PinchGate` (`Monado_CV10/src/xrt/tracking/hand/mercury/hg_pinch.hpp`)
on the 12-clip L3 suite without re-running the full tracker for every parameter set.

## Pipeline

1. **Dump samples** (Monado pipeline, exact `PinchSample` fed to the gate):
   ```sh
   export MERCURY_MODELS=~/hvrg/mercury-probe/models
   MERCURY_PINCH_DUMP=~/hvrg/mercury-probe/pinch/samples/<clip>.csv \
     Monado_CV10/tools/mercury-replay/build/mercury-replay <clip.hvrds> <calibration.bin> --quiet
   ```
   Columns: `processed,ts_ns,valid,ix,iy,iz,tx,ty,tz,wx,wy,wz,mx,my,mz,palm_width,ipx,ipy,ipz,lpx,lpy,lpz`
   (index tip, thumb tip, wrist, middle proximal, palm width, index proximal, little proximal; metres).
   Only bright frames are dumped (dark frames never reach the gate).

2. **`pinch_gate.py`** — faithful Python port of `PinchGate` (`enter_ratio_image=0.48`,
   `enter_ratio_3d=0.565` production override, median3, extension gate, coasting...).
   Validated frame-by-frame against `mercury-replay` CSV on all 12 clips
   (0 mismatches in pinched/pressed/released; press frames identical).
   It also has an optional `side=True` mode (`side_*` config fields, disabled by default)
   for the pose-adaptive experiment.

3. **`evaluate.py`** — runs the 12 clips, matches press frames to truth windows, reports
   group A (01–04) + 10 event recall / FP, group B (05–08) reference, and negative-clip FP.
   ```sh
   python3 -m tools.pinch_eval.evaluate --mode baseline
   python3 -m tools.pinch_eval.evaluate --mode global
   python3 -m tools.pinch_eval.evaluate --mode side
   ```
   Truth windows are defined in `TRUTH_WINDOWS` from the L3 capture manifest
   (MediaPipe pinches for 01–06/10, Orion-detected windows for 07/08 side clips, none for 09/11/12).

## Current result

See `hand-pointer/docs/l3-pinch-side-gate-2027-01-01.md` for the full analysis.
Short version: pure threshold loosening and rolling-baseline relative dips cannot recover
the side-view clips (07/08) without false presses on 11/12; a pose-adaptive side gate
(`|palm_normal · z| < 0.42`, side ratios r2 enter 0.58 / release 0.64, r3 enter 0.80 /
release 0.90; front unchanged) gets 07/08 3/3 + 3/3 while keeping 01–04 12/12, 10 2/2 and
09/11/12 at 0 FP in this experiment.

The gate is now implemented in `hg_pinch.hpp` (default off; `MERCURY_PINCH_SIDE=1` enables
`side_nz_threshold = 0.42` in the pipeline). Unit test: `mercury-pinch-test`; replay A/B
(side off byte-identical to the baseline; side on changes only 07/08 pinch columns) is
recorded in the doc §6.
