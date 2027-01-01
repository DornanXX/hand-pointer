#!/usr/bin/env python3
"""Offline pinch-gate parameter experiments on the 12-clip L3 suite.

Samples: ~/hvrg/mercury-probe/pinch/samples/<clip>.csv written by
mercury-replay with MERCURY_PINCH_DUMP=<path>.  Truth windows come from the
L3 capture manifest / Orion ref (05/06 MediaPipe windows, 07/08 Orion windows,
01-04/10 baseline Mercury pinched intervals +/-4 frames).
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .pinch_gate import PinchGate, PinchGateConfig, PinchSample

SAMPLE_DIR = Path.home() / "hvrg/mercury-probe/pinch/samples"
CLIPS = [
    "l3_01_front_clean_35",
    "l3_02_front_far_50",
    "l3_03_front_lowlight",
    "l3_04_front_backlit",
    "l3_05_back_of_hand_35",
    "l3_06_back_of_hand_50",
    "l3_07_side_45_left",
    "l3_08_side_45_right",
    "l3_09_fast_motion",
    "l3_10_left_hand",
    "l3_11_partial_occlusion",
    "l3_12_two_hands",
]
GROUP_A = CLIPS[0:4]
GROUP_B = CLIPS[4:8]
NEG = ["l3_09_fast_motion", "l3_11_partial_occlusion", "l3_12_two_hands"]
LEFT = "l3_10_left_hand"
EXPECTED = {c: 3 for c in CLIPS[:8]}
EXPECTED[LEFT] = 2
for c in NEG:
    EXPECTED[c] = 0

# Frame-index windows (0-based bright frame index, same as press frames below).
TRUTH_WINDOWS = {
    "l3_01_front_clean_35": [(110, 124), (125, 140), (139, 155)],
    "l3_02_front_far_50": [(120, 134), (133, 147), (148, 162)],
    "l3_03_front_lowlight": [(101, 115), (115, 129), (132, 147)],
    "l3_04_front_backlit": [(113, 128), (127, 142), (141, 157)],
    "l3_05_back_of_hand_35": [(116, 123), (131, 138), (149, 156)],
    "l3_06_back_of_hand_50": [(113, 119), (129, 135), (144, 152)],
    "l3_07_side_45_left": [(118, 127), (133, 142), (149, 159)],
    "l3_08_side_45_right": [(123, 130), (139, 147), (155, 165)],
    "l3_10_left_hand": [(89, 101), (101, 114)],
    "l3_09_fast_motion": [],
    "l3_11_partial_occlusion": [],
    "l3_12_two_hands": [],
}
MATCH_TOL = 5  # frames tolerance around truth windows


def load_clip(name: str) -> tuple[list[PinchSample], list[float]]:
    samples: list[PinchSample] = []
    nz: list[float] = []
    with open(SAMPLE_DIR / f"{name}.csv", newline="") as f:
        for r in csv.DictReader(f):
            v = int(r["valid"])
            samples.append(
                PinchSample(
                    valid=bool(v),
                    index_tip=np.array([float(r["ix"]), float(r["iy"]), float(r["iz"])]),
                    thumb_tip=np.array([float(r["tx"]), float(r["ty"]), float(r["tz"])]),
                    wrist=np.array([float(r["wx"]), float(r["wy"]), float(r["wz"])]),
                    middle_proximal=np.array([float(r["mx"]), float(r["my"]), float(r["mz"])]),
                    palm_width=float(r["palm_width"]),
                    timestamp_ns=int(r["ts_ns"]),
                )
            )
            if v:
                m = np.array([float(r["mx"]), float(r["my"]), float(r["mz"])])
                ip = np.array([float(r["ipx"]), float(r["ipy"]), float(r["ipz"])])
                lp = np.array([float(r["lpx"]), float(r["lpy"]), float(r["lpz"])])
                n = np.cross(ip - m, lp - m)
                nn = np.linalg.norm(n)
                nz.append(abs(n[2]) / nn if nn > 1e-9 else float("nan"))
            else:
                nz.append(float("nan"))
    return samples, nz


_DATA: dict[str, tuple[list[PinchSample], list[float]]] = {c: load_clip(c) for c in CLIPS}


def side_flags(nz: list[float], thr: float, median_n: int = 3) -> list[bool]:
    """True when the trailing median |palm_normal . z| is below thr."""
    out: list[bool] = []
    hist: list[float] = []
    last = False
    for v in nz:
        if not np.isnan(v):
            hist.append(v)
            hist = hist[-median_n:]
            last = float(np.median(hist)) < thr
        out.append(last if thr > 0 else False)
    return out


def eval_config(cfg: PinchGateConfig) -> dict:
    result = {"clips": {}, "tp": 0, "fp": 0, "fn": 0, "neg_fp": 0, "b_tp": 0, "b_fn": 0, "b_fp": 0}
    for c in CLIPS:
        samples, nz = _DATA[c]
        sides = side_flags(nz, cfg.side_nz_threshold) if cfg.side_nz_threshold > 0 else [False] * len(samples)
        gate = PinchGate(cfg)
        presses = []
        for i, (s, side) in enumerate(zip(samples, sides)):
            o = gate.update(s, side=side)
            if o.pressed:
                presses.append(i)
        windows = TRUTH_WINDOWS[c]
        used = [False] * len(windows)
        fps = []
        for p in presses:
            hit = None
            for wi, (a, b) in enumerate(windows):
                if not used[wi] and a - MATCH_TOL <= p <= b + MATCH_TOL:
                    hit = wi
                    break
            if hit is None:
                fps.append(p)
            else:
                used[hit] = True
        tp = sum(used)
        fn = len(windows) - tp
        result["clips"][c] = {"presses": presses, "tp": tp, "fp": len(fps), "fn": fn, "fp_frames": fps}
        if c in GROUP_A:
            result["tp"] += tp
            result["fn"] += fn
            result["fp"] += len(fps)
        elif c == LEFT:
            result["tp"] += tp
            result["fn"] += fn
            result["fp"] += len(fps)
        elif c in GROUP_B:
            result["b_tp"] += tp
            result["b_fn"] += fn
            result["b_fp"] += len(fps)
        else:
            result["neg_fp"] += len(fps)
    return result


def summarize(r: dict) -> str:
    return (
        f"A10={r['tp']:2d}/14 fn={r['fn']:2d} fp={r['fp']:2d} | "
        f"B(05-08)={r['b_tp']:2d}/12 b_fp={r['b_fp']:2d} | neg(09/11/12) fp={r['neg_fp']:2d}"
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("baseline", "global", "side"), default="baseline")
    args = ap.parse_args()

    if args.mode == "baseline":
        r = eval_config(PinchGateConfig())
        print("baseline:", summarize(r))
        for c in CLIPS:
            cr = r["clips"][c]
            print(f"  {c:28s} presses={cr['presses']} tp={cr['tp']} fp={cr['fp']} fn={cr['fn']}")
        return

    if args.mode == "global":
        print("=== global threshold grid (r2enter, r3enter; release = enter+0.10) ===")
        rows = []
        for e2 in (0.48, 0.50, 0.52, 0.55, 0.58, 0.60):
            for e3 in (0.565, 0.60, 0.65, 0.70, 0.75, 0.80):
                cfg = PinchGateConfig(
                    enter_ratio_image=e2,
                    release_ratio_image=e2 + 0.10,
                    enter_ratio_3d=e3,
                    release_ratio_3d=e3 + 0.10,
                )
                r = eval_config(cfg)
                w07 = r["clips"]["l3_07_side_45_left"]["tp"]
                w08 = r["clips"]["l3_08_side_45_right"]["tp"]
                rows.append((e2, e3, r["tp"], r["fp"], r["neg_fp"], r["b_tp"], w07, w08))
                print(
                    f"r2<{e2:.2f} r3<{e3:.3f} | A+10={r['tp']:2d}/14 fp={r['fp']:2d} "
                    f"neg_fp={r['neg_fp']:2d} B={r['b_tp']:2d}/12 07={w07} 08={w08}"
                )
        return

    if args.mode == "side":
        print("=== side-adaptive grid (nz_thr, side r2, side r3) front fixed 0.48/0.565 ===")
        for nz_thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            for e2 in (0.54, 0.56, 0.58, 0.60, 0.62):
                for e3 in (0.64, 0.68, 0.72, 0.76, 0.80):
                    cfg = PinchGateConfig(
                        side_nz_threshold=nz_thr,
                        side_enter_ratio_image=e2,
                        side_release_ratio_image=e2 + 0.10,
                        side_enter_ratio_3d=e3,
                        side_release_ratio_3d=e3 + 0.10,
                    )
                    r = eval_config(cfg)
                    w07 = r["clips"]["l3_07_side_45_left"]["tp"]
                    w08 = r["clips"]["l3_08_side_45_right"]["tp"]
                    side_fp = sum(
                        r["clips"][c]["fp"] for c in (LEFT, "l3_09_fast_motion", "l3_11_partial_occlusion", "l3_12_two_hands")
                    )
                    if w07 + w08 > 0:
                        print(
                            f"nz<{nz_thr:.2f} s2<{e2:.2f} s3<{e3:.2f} | A+10={r['tp']:2d}/14 fp={r['fp']:2d} "
                            f"neg_fp={r['neg_fp']:2d} 07={w07} 08={w08} nonB_fp={side_fp} "
                            f"| 07p={r['clips']['l3_07_side_45_left']['presses']} 08p={r['clips']['l3_08_side_45_right']['presses']}"
                        )


if __name__ == "__main__":
    main()
