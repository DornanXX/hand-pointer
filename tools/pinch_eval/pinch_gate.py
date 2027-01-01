#!/usr/bin/env python3
"""Faithful Python port of Monado_CV10 hg_pinch.hpp PinchGate for offline tuning.

Samples come from mercury-replay with MERCURY_PINCH_DUMP=<path> (one row per
bright frame: the exact PinchSample fed to the gate by
mercury_hand_pipeline.cpp).  Validate with validate_against_replay().
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PinchGateConfig:
    enter_ratio_image: float = 0.48
    release_ratio_image: float = 0.58
    enter_ratio_3d: float = 0.565  # production value in mercury_hand_pipeline.cpp
    release_ratio_3d: float = 0.68
    enter_mm: float = 45.0
    release_mm: float = 55.0
    median_window: int = 3
    release_confirm_frames: int = 2
    refractory_frames: int = 6
    min_index_extension: float = 1.9
    min_palm_length_mm: float = 30.0
    min_missing_frames: int = 1
    max_missing_ms: float = 450.0
    # Optional side-view (edge-on palm) adaptive ratios. Disabled by default:
    # side_nz_threshold <= 0 keeps the exact production behaviour.
    # When enabled and the caller marks a frame as side (|palm normal . z| <
    # threshold), these looser enter/release ratios replace the front ratios.
    side_nz_threshold: float = 0.0
    side_enter_ratio_image: float = 0.58
    side_release_ratio_image: float = 0.64
    side_enter_ratio_3d: float = 0.80
    side_release_ratio_3d: float = 0.90


@dataclass
class PinchSample:
    valid: bool
    index_tip: np.ndarray
    thumb_tip: np.ndarray
    wrist: np.ndarray
    middle_proximal: np.ndarray
    palm_width: float
    timestamp_ns: int


@dataclass
class GateOut:
    pinched: bool = False
    pressed: bool = False
    released: bool = False


def load_samples(path: Path) -> list[PinchSample]:
    out: list[PinchSample] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = int(r["valid"])
            out.append(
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
    return out


class PinchGate:
    """Mirror of xrt::tracking::hand::mercury::PinchGate (hg_pinch.hpp)."""

    def __init__(self, config: PinchGateConfig | None = None):
        self.cfg = config or PinchGateConfig()
        self.cfg.median_window = max(1, min(self.cfg.median_window, 9))
        self.cfg.release_confirm_frames = max(self.cfg.release_confirm_frames, 1)
        self.cfg.refractory_frames = max(self.cfg.refractory_frames, 0)
        self.cfg.min_missing_frames = max(self.cfg.min_missing_frames, 0)
        self.cfg.max_missing_ms = max(self.cfg.max_missing_ms, 0.0)
        self.reset()

    def reset(self) -> None:
        self.pinched_ = False
        self.armed_ = False
        self.has_pressed_ = False
        self.open_frames_ = 0
        self.gap_count_ = 0
        self.missing_frames_ = 0
        self.missing_ms_ = 0.0
        self.hole_start_ns_ = 0
        self.frame_ = 0
        self.last_press_frame_ = 0
        self.gaps_ = [0.0] * self.cfg.median_window
        self.image_gaps_ = [0.0] * self.cfg.median_window

    def pinched(self) -> bool:
        return self.pinched_

    @staticmethod
    def _median(vals: list[float], count: int) -> float:
        return sorted(vals[:count])[count // 2]

    def _push(self, gap: float, image_gap: float) -> None:
        w = self.cfg.median_window
        if self.gap_count_ < w:
            self.gaps_[self.gap_count_] = gap
            self.image_gaps_[self.gap_count_] = image_gap
            self.gap_count_ += 1
            return
        self.gaps_.pop(0)
        self.gaps_.append(gap)
        self.image_gaps_.pop(0)
        self.image_gaps_.append(image_gap)

    def _on_missing(self, ts: int) -> GateOut:
        out = GateOut()
        self.frame_ += 1
        if self.missing_frames_ == 0:
            self.hole_start_ns_ = ts
            self.missing_ms_ = 0.0
        self.missing_frames_ += 1
        if self.hole_start_ns_ > 0 and ts > self.hole_start_ns_:
            self.missing_ms_ = (ts - self.hole_start_ns_) / 1e6
        if self.missing_frames_ <= self.cfg.min_missing_frames or self.missing_ms_ < self.cfg.max_missing_ms:
            return out
        if self.pinched_:
            out.released = True
        self.pinched_ = False
        self.armed_ = False
        self.open_frames_ = 0
        self.gap_count_ = 0
        return out

    def update(self, s: PinchSample, side: bool = False) -> GateOut:
        out = GateOut()
        if not s.valid:
            return self._on_missing(s.timestamp_ns)

        d = s.index_tip - s.thumb_tip
        gap_mm = float(np.linalg.norm(d)) * 1000.0
        image_gap_mm = float(np.hypot(d[0], d[1])) * 1000.0
        p = s.wrist - s.middle_proximal
        palm_mm = float(np.linalg.norm(p)) * 1000.0
        if not (np.isfinite(gap_mm) and np.isfinite(image_gap_mm) and np.isfinite(palm_mm)):
            return self._on_missing(s.timestamp_ns)

        self.missing_frames_ = 0
        self.missing_ms_ = 0.0
        self.hole_start_ns_ = 0
        self._push(gap_mm, image_gap_mm)
        self.frame_ += 1

        gap = self._median(self.gaps_, self.gap_count_)
        image_gap = self._median(self.image_gaps_, self.gap_count_)

        image_active = False
        enter_mm = self.cfg.enter_mm
        release_mm = self.cfg.release_mm
        enter_image_mm = 0.0
        release_image_mm = 0.0
        if palm_mm >= self.cfg.min_palm_length_mm:
            enter_ratio_3d = self.cfg.enter_ratio_3d
            release_ratio_3d = self.cfg.release_ratio_3d
            enter_ratio_image = self.cfg.enter_ratio_image
            release_ratio_image = self.cfg.release_ratio_image
            if side and self.cfg.side_nz_threshold > 0.0:
                enter_ratio_3d = self.cfg.side_enter_ratio_3d
                release_ratio_3d = self.cfg.side_release_ratio_3d
                enter_ratio_image = self.cfg.side_enter_ratio_image
                release_ratio_image = self.cfg.side_release_ratio_image
            enter_mm = enter_ratio_3d * palm_mm
            release_mm = release_ratio_3d * palm_mm
            enter_image_mm = enter_ratio_image * palm_mm
            release_image_mm = release_ratio_image * palm_mm
            image_active = True

        past_release = gap > release_mm or (image_active and image_gap > release_image_mm)
        below_enter = gap < enter_mm and (not image_active or image_gap < enter_image_mm)

        if self.pinched_:
            if past_release:
                self.open_frames_ += 1
                if self.open_frames_ >= self.cfg.release_confirm_frames:
                    self.pinched_ = False
                    self.armed_ = True
                    self.open_frames_ = 0
                    out.released = True
            else:
                self.open_frames_ = 0
            out.pinched = self.pinched_
            return out
        self.open_frames_ = 0

        if past_release:
            self.armed_ = True
            out.pinched = self.pinched_
            return out
        if not self.armed_:
            out.pinched = self.pinched_
            return out
        if self.gap_count_ < self.cfg.median_window:
            out.pinched = self.pinched_
            return out
        if not below_enter:
            out.pinched = self.pinched_
            return out
        if s.palm_width > 0.0 and self.cfg.min_index_extension > 0.0:
            rx = s.index_tip - s.wrist
            extension = float(np.linalg.norm(rx)) / s.palm_width
            if extension <= self.cfg.min_index_extension:
                out.pinched = self.pinched_
                return out
        if self.has_pressed_ and (self.frame_ - self.last_press_frame_) < self.cfg.refractory_frames:
            out.pinched = self.pinched_
            return out

        self.pinched_ = True
        self.armed_ = False
        self.has_pressed_ = True
        self.last_press_frame_ = self.frame_
        out.pressed = True
        out.pinched = self.pinched_
        return out


def run_clip(samples: list[PinchSample], cfg: PinchGateConfig | None = None):
    gate = PinchGate(cfg)
    rows = []
    for s in samples:
        o = gate.update(s)
        rows.append((o.pinched, o.pressed, o.released))
    return rows


def frame_features(samples: list[PinchSample]):
    """Per-frame diagnostics (NaN when invalid)."""
    out = []
    for s in samples:
        if not s.valid:
            out.append(dict(valid=0))
            continue
        d = s.index_tip - s.thumb_tip
        g3 = float(np.linalg.norm(d)) * 1000.0
        g2 = float(np.hypot(d[0], d[1])) * 1000.0
        palm = float(np.linalg.norm(s.wrist - s.middle_proximal)) * 1000.0
        ext = float(np.linalg.norm(s.index_tip - s.wrist)) / s.palm_width if s.palm_width > 0 else float("nan")
        out.append(
            dict(
                valid=1,
                gap3=g3,
                gap2=g2,
                palm=palm,
                r3=g3 / palm if palm > 0 else float("nan"),
                r2=g2 / palm if palm > 0 else float("nan"),
                palm_width_mm=s.palm_width * 1000.0,
                ext=ext,
            )
        )
    return out


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--replay-csv", type=Path, required=True)
    ap.add_argument("--clip", default="")
    args = ap.parse_args()

    samples = load_samples(args.samples)
    rows = run_clip(samples)
    replay = list(csv.DictReader(open(args.replay_csv)))
    assert len(rows) == len(replay), (len(rows), len(replay))
    mism = {"pinched": 0, "pressed": 0, "released": 0}
    presses_py, presses_cpp = [], []
    for i, (py, rp) in enumerate(zip(rows, replay)):
        for k, col in enumerate(("pinched", "pressed", "released")):
            if int(rp[col]) != int(py[k]):
                mism[col] += 1
        if py[1]:
            presses_py.append(i + 1)
        if rp["pressed"] == "1":
            presses_cpp.append(int(rp["bright"]))
    print(json.dumps({"clip": args.clip, "frames": len(rows), "mismatch": mism,
                      "presses_py": presses_py, "presses_cpp": presses_cpp}))
