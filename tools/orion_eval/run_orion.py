#!/usr/bin/env python3
"""Run Orion on CV10 .hvrds L3 clips after KB4 -> pinhole stereo rectification.

This is an offline evaluation harness, not a deployable integration:
  * Orion model weights are CC BY-NC-SA 4.0 (non-commercial, share-alike).
  * Orion expects rectified, row-aligned stereo images and pinhole K + baseline.
  * Frames are 640x480 grayscale (replicated to 3 channels); bright frames only.

Output layout:
  <out>/<clip_stem>/meta.json
  <out>/<clip_stem>/orion_tracks.npz   (Orion TrackResult)
  <out>/<clip_stem>/orion_summary.json
  <out>/<clip_stem>/orion.csv          (one row per processed bright frame)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.hand_tracking.capture import bright_frames, eye_image  # noqa: E402
from tools.orion_eval.rectify import Cv10Rectifier  # noqa: E402

DEFAULT_CALIB = REPO_ROOT / "dataset" / "calibration" / "calibration.bin"


def _median_fps(timestamps_ns: list[int]) -> float:
    if len(timestamps_ns) < 2:
        return 15.0
    dt = np.diff(np.asarray(timestamps_ns, dtype=np.int64))
    dt = dt[dt > 0]
    if dt.size == 0:
        return 15.0
    med = float(np.median(dt)) / 1e9
    return 1.0 / med if med > 0 else 15.0


def _bgr(gray: np.ndarray) -> np.ndarray:
    return np.repeat(gray[:, :, None], 3, axis=2)


def _gap_mm(joints: np.ndarray) -> float:
    # 21-joint OpenPose order: 4 = thumb_tip, 8 = index_tip.
    return float(np.linalg.norm(joints[4] - joints[8]) * 1000.0)


def _palm_mm(joints: np.ndarray) -> float:
    # Wrist (0) -> middle MCP (9), same palm-length proxy as Mercury.
    return float(np.linalg.norm(joints[9] - joints[0]) * 1000.0)


def process_clip(
    clip: Path,
    out_root: Path,
    calib: Path,
    tracker,
    rect_kwargs: dict,
    stride: int,
    start: int,
    max_frames: int | None,
    dump_rect: bool,
    smooth: bool,
) -> dict:
    frames = bright_frames(clip)
    if not frames:
        raise RuntimeError(f"no bright frames in {clip}")
    selected_idx = list(range(start, len(frames), stride))
    if max_frames is not None and max_frames > 0:
        selected_idx = selected_idx[:max_frames]
    if not selected_idx:
        raise RuntimeError(f"no frames selected from {clip}")

    rect = Cv10Rectifier(calib, **rect_kwargs)
    check = rect.self_check()

    frames_l: list[np.ndarray] = []
    frames_r: list[np.ndarray] = []
    ts_list: list[int] = []
    for idx in selected_idx:
        payload = frames[idx].payload
        left_eye = eye_image(payload, 0)   # 480x640 uint8
        right_eye = eye_image(payload, 1)
        left_gray, right_gray = rect.rectify_pair(left_eye, right_eye)
        frames_l.append(_bgr(left_gray))
        frames_r.append(_bgr(right_gray))
        ts_list.append(int(frames[idx].timestamp_ns))

    if dump_rect:
        import cv2

        d = out_root / clip.stem
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "rect_left.png"), frames_l[len(frames_l) // 2])
        cv2.imwrite(str(d / "rect_right.png"), frames_r[len(frames_r) // 2])

    fps = _median_fps(ts_list)
    from orion.pipeline import OrionConfig  # type: ignore

    config = OrionConfig(variant=tracker.variant, smooth=smooth)
    tracker.config = config
    t0 = time.time()
    result = tracker.track_clip(
        frames_l,
        frames_r,
        K_left=rect.K,
        K_right=rect.K,
        baseline=rect.baseline_m,
        fps=fps,
        smooth=smooth,
    )
    elapsed = time.time() - t0

    out_dir = out_root / clip.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    result.save_npz(out_dir / "orion_tracks.npz")

    joints = result.joints_3d  # (N, 2, 21, 3) metres, left camera / rectified frame
    n = len(selected_idx)
    rows = []
    for i in range(n):
        row = {
            "bright_index": selected_idx[i],
            "ts_ns": ts_list[i],
        }
        for side, tag in ((0, "lh"), (1, "rh")):
            j = joints[i, side]
            row[f"valid_{tag}"] = int(bool(result.valid[i, side]))
            row[f"stereo_{tag}"] = int(bool(result.stereo[i, side]))
            row[f"filled_{tag}"] = int(bool(result.filled[i, side]))
            row[f"conf_{tag}"] = f"{float(result.conf[i, side]):.4f}"
            row[f"gap_{tag}_mm"] = f"{_gap_mm(j):.2f}" if result.valid[i, side] else ""
            row[f"palm_{tag}_mm"] = f"{_palm_mm(j):.2f}" if result.valid[i, side] else ""
            row[f"wrist_{tag}_x"] = f"{float(j[0, 0]):.5f}"
            row[f"wrist_{tag}_y"] = f"{float(j[0, 1]):.5f}"
            row[f"wrist_{tag}_z"] = f"{float(j[0, 2]):.5f}"
            row[f"index_{tag}_x"] = f"{float(j[8, 0]):.5f}"
            row[f"index_{tag}_y"] = f"{float(j[8, 1]):.5f}"
            row[f"index_{tag}_z"] = f"{float(j[8, 2]):.5f}"
        rows.append(row)

    fields = list(rows[0].keys())
    with (out_dir / "orion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    meta = {
        "clip": str(clip),
        "calib": str(calib),
        "variant": tracker.variant,
        "device": str(tracker.device),
        "bright_frames_total": len(frames),
        "selected_bright_indices": [int(i) for i in selected_idx],
        "stride": stride,
        "start": start,
        "max_frames": max_frames,
        "smooth": smooth,
        "fps_estimate": fps,
        "rect": rect.as_calib_json(),
        "rect_self_check": check,
        "elapsed_s": elapsed,
        "s_per_frame": elapsed / max(1, n),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    result_summary = {k: v for k, v in result.stats.items() if isinstance(v, (int, float, str, bool, list, tuple))}
    (out_dir / "orion_summary.json").write_text(
        json.dumps({"stats": result_summary, "elapsed_s": elapsed, "s_per_frame": elapsed / max(1, n)}, indent=2, default=str) + "\n"
    )
    print(
        f"{clip.stem}: frames={n}/{len(frames)} fps~{fps:.1f} elapsed={elapsed:.1f}s "
        f"({elapsed / max(1, n):.3f}s/frame) valid_l={int(result.valid[:, 0].sum())} "
        f"valid_r={int(result.valid[:, 1].sum())} stereo_l={int(result.stereo[:, 0].sum())} "
        f"stereo_r={int(result.stereo[:, 1].sum())}"
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--orion-src", type=Path, default=Path(os.environ.get("ORION_SRC", Path.home() / "hvrg/mercury-probe/orion/src")))
    ap.add_argument("--weights", default=os.environ.get("ORION_WEIGHTS_DIR", str(Path.home() / "hvrg/mercury-probe/orion/weights")))
    ap.add_argument("--variant", default="orion-tiny", choices=("orion-tiny", "orion-s"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all selected frames")
    ap.add_argument("--rect-width", type=int, default=640)
    ap.add_argument("--rect-height", type=int, default=480)
    ap.add_argument("--hfov-deg", type=float, default=90.0)
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--dump-rect", action="store_true", help="write middle rectified left/right PNGs")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(args.orion_src))
    import torch  # type: ignore
    from orion.pipeline import OrionTracker  # type: ignore

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    tracker = OrionTracker.from_pretrained(str(args.weights), variant=args.variant, device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    rect_kwargs = dict(width=args.rect_width, height=args.rect_height, hfov_deg=args.hfov_deg)
    max_frames = args.max_frames if args.max_frames > 0 else None
    for clip in args.clips:
        process_clip(
            clip=clip,
            out_root=args.out,
            calib=args.calib,
            tracker=tracker,
            rect_kwargs=rect_kwargs,
            stride=max(1, args.stride),
            start=max(0, args.start),
            max_frames=max_frames,
            dump_rect=args.dump_rect,
            smooth=not args.no_smooth,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
