# Orion offline evaluation (CV10 L3)

Scripts to evaluate [Orion](https://github.com/abundance-company/orion) on CV10 `.hvrds`
L3 clips after KB4 fisheye -> pinhole rectification, and compare against the Mercury
replay CSV.

> License note: Orion **code** is Apache-2.0, but **weights** are CC BY-NC-SA 4.0
> (non-commercial, share-alike). These scripts are an offline research harness only;
> do not ship Orion weights in the product without a separate licence.

## Files

- `rectify.py` — CV10 KB4 stereo calibration -> virtual pinhole row-aligned stereo
  (default 640x480, HFOV 90 deg, fx=320, baseline 121.5987 mm). Includes `self_check()`.
- `run_orion.py` — extract bright frames, rectify, run Orion, write `orion_tracks.npz`,
  `orion_summary.json`, `orion.csv`, `meta.json`.
- `compare_mercury.py` — align bright-frame index with Mercury replay CSVs and report
  per-frame + summary comparison (tracking, gap mm, pinch hysteresis, palm).

## Environment (local, not committed)

- Python: `~/hvrg/mercury-probe/orion/venv` (3.12, torch 2.2.2, opencv 4.10, etc.)
- Orion source: `~/hvrg/mercury-probe/orion/src`
- Weights: `~/hvrg/mercury-probe/orion/weights` (`abundancerobots/orion`,
  `orion_32m_stereo_ftl.safetensors` + detector)

## Quick start

```sh
# geometry sanity check
python3 tools/orion_eval/rectify.py

# run a quick CPU-friendly sample (stride + frame cap)
~/hvrg/mercury-probe/orion/venv/bin/python tools/orion_eval/run_orion.py \
  --calib ~/hvrg/hand-pointer/dataset/calibration/calibration.bin \
  --weights ~/hvrg/mercury-probe/orion/weights \
  --orion-src ~/hvrg/mercury-probe/orion/src \
  --variant orion-tiny --device cpu --stride 3 --max-frames 60 --dump-rect \
  --out ~/hvrg/mercury-probe/orion/out/l3_smoke \
  ~/hvrg/captures/l3-20261221/l3_01_front_clean_35.hvrds \
  ~/hvrg/captures/l3-20261221/l3_03_front_lowlight.hvrds \
  ~/hvrg/captures/l3-20261221/l3_11_partial_occlusion.hvrds

~/hvrg/mercury-probe/orion/venv/bin/python tools/orion_eval/compare_mercury.py \
  --orion-root ~/hvrg/mercury-probe/orion/out/l3_smoke \
  --mercury-root /tmp/suite_w4 \
  --out ~/hvrg/mercury-probe/orion/out/l3_smoke/compare
```

Mercury baseline CSVs come from `Monado_CV10/tools/mercury-replay` (12-clip suite
output; `/tmp/suite_w4` is the production-default worker=4 run). File names must
match `orion-root/<stem>/` with `<mercury-root>/<stem>.csv`.

See `docs/l3-orion-eval-2026-12-31.md` for the full assessment and how to read the
numbers.
