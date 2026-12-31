#!/usr/bin/env python3
"""Compare per-frame Orion outputs (run_orion.py) against Mercury replay CSVs.

Mercury CSV is produced by tools/mercury-replay (Monado_CV10):
  rec,bright,ts_ns,tracked,pinched,pressed,released,gap_mm,palm_mm,gesture_raw,gesture_stable
`bright` is 1-based; Orion bright_index is 0-based.

Pinch comparison uses a Python port of Mercury's PinchGate
(Monado_CV10/src/xrt/tracking/hand/mercury/hg_pinch.hpp, production config
enter_ratio_3d=0.565) applied to Orion's 21 3D joints, rather than an absolute
45/55 mm threshold. Orion has no gesture classifier, so gesture output is not
compared.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _load_orion(clip_dir: Path):
    meta = json.loads((clip_dir / "meta.json").read_text())
    rows = {}
    with (clip_dir / "orion.csv").open() as f:
        for r in csv.DictReader(f):
            rows[int(r["bright_index"])] = r
    npz = None
    npz_path = clip_dir / "orion_tracks.npz"
    if npz_path.is_file():
        npz = np.load(npz_path)
    return meta, rows, npz


def _load_mercury(path: Path):
    out = []
    with path.open() as f:
        for r in csv.DictReader(f):
            r["bright_index"] = int(r["bright"]) - 1
            out.append(r)
    return out


class OrionJointPinchGate:
    """Port of Mercury PinchGate applied to Orion 21-joint 3D output."""

    def __init__(self):
        self.enter_ratio_3d = 0.565
        self.release_ratio_3d = 0.68
        self.enter_ratio_image = 0.48
        self.release_ratio_image = 0.58
        self.median_window = 3
        self.release_confirm_frames = 2
        self.refractory_frames = 6
        self.min_index_extension = 1.9
        self.min_palm_length_mm = 30.0
        self.min_missing_frames = 1
        self.max_missing_ms = 450.0
        self.reset()

    def reset(self):
        self.pinched = False
        self.armed = False
        self.has_pressed = False
        self.open_frames = 0
        self.gap_count = 0
        self.missing_frames = 0
        self.missing_ms = 0.0
        self.hole_start_ns = 0
        self.frame = 0
        self.last_press_frame = 0
        self.gaps = []
        self.image_gaps = []

    def update(self, joints, valid, timestamp_ns):
        """joints (21,3) metres or None; returns (pinched, pressed, released)."""
        if not valid or joints is None:
            self.frame += 1
            if self.missing_frames == 0:
                self.hole_start_ns = timestamp_ns
                self.missing_ms = 0.0
            self.missing_frames += 1
            if self.hole_start_ns > 0 and timestamp_ns > self.hole_start_ns:
                self.missing_ms = (timestamp_ns - self.hole_start_ns) / 1e6
            if self.missing_frames <= self.min_missing_frames or self.missing_ms < self.max_missing_ms:
                return self.pinched, False, False  # coast
            released = self.pinched
            self.pinched = False
            self.armed = False
            self.open_frames = 0
            self.gap_count = 0
            self.gaps = []
            self.image_gaps = []
            return False, False, released

        self.missing_frames = 0
        self.missing_ms = 0.0
        self.hole_start_ns = 0

        j = np.asarray(joints, dtype=np.float64)
        wrist, index_tip, thumb_tip, middle_mcp = j[0], j[8], j[4], j[9]
        index_prox, little_prox = j[5], j[17]
        d = index_tip - thumb_tip
        gap_mm = float(np.linalg.norm(d) * 1000.0)
        image_gap_mm = float(np.hypot(d[0], d[1]) * 1000.0)
        palm_mm = float(np.linalg.norm(wrist - middle_mcp) * 1000.0)
        palm_width = float(np.linalg.norm(index_prox - little_prox))
        if not (np.isfinite(gap_mm) and np.isfinite(image_gap_mm) and np.isfinite(palm_mm)):
            return self.update(None, False, timestamp_ns)

        self.gaps.append(gap_mm)
        self.image_gaps.append(image_gap_mm)
        self.gap_count += 1
        if len(self.gaps) > self.median_window:
            self.gaps.pop(0)
            self.image_gaps.pop(0)
        self.frame += 1

        gap = float(np.median(self.gaps))
        image_gap = float(np.median(self.image_gaps))
        if palm_mm >= self.min_palm_length_mm:
            enter_mm = self.enter_ratio_3d * palm_mm
            release_mm = self.release_ratio_3d * palm_mm
            enter_image_mm = self.enter_ratio_image * palm_mm
            release_image_mm = self.release_ratio_image * palm_mm
            image_active = True
        else:
            enter_mm, release_mm = 45.0, 55.0
            enter_image_mm = release_image_mm = 0.0
            image_active = False

        past_release = gap > release_mm or (image_active and image_gap > release_image_mm)
        below_enter = gap < enter_mm and (not image_active or image_gap < enter_image_mm)

        if self.pinched:
            if past_release:
                self.open_frames += 1
                if self.open_frames >= self.release_confirm_frames:
                    self.pinched = False
                    self.armed = True
                    self.open_frames = 0
                    return False, False, True
            else:
                self.open_frames = 0
            return True, False, False
        self.open_frames = 0

        if past_release:
            self.armed = True
            return False, False, False
        if not self.armed:
            return False, False, False
        if self.gap_count < self.median_window:
            return False, False, False
        if not below_enter:
            return False, False, False
        if palm_width > 0.0 and self.min_index_extension > 0.0:
            extension = float(np.linalg.norm(index_tip - wrist)) / palm_width
            if extension <= self.min_index_extension:
                return False, False, False
        if self.has_pressed and (self.frame - self.last_press_frame) < self.refractory_frames:
            return False, False, False
        self.pinched = True
        self.armed = False
        self.has_pressed = True
        self.last_press_frame = self.frame
        return True, True, False


def compare_clip(clip_dir: Path, mercury_csv: Path, side: str):
    meta, orion_rows, npz = _load_orion(clip_dir)
    mercury = _load_mercury(mercury_csv)
    selected = sorted(orion_rows.keys())
    joints_npz = npz["joints_3d"] if npz is not None and "joints_3d" in npz else None
    valid_npz = npz["valid"] if npz is not None and "valid" in npz else None
    if joints_npz is None:
        raise RuntimeError(f"{clip_dir}: missing orion_tracks.npz with joints_3d")

    if side == "auto":
        vl = sum(int(orion_rows[i]["valid_lh"]) for i in selected)
        vr = sum(int(orion_rows[i]["valid_rh"]) for i in selected)
        chosen = "lh" if vl >= vr else "rh"
        fallback_allowed = True
    else:
        chosen = "lh" if side == "left" else "rh"
        fallback_allowed = False
    chosen_idx = 0 if chosen == "lh" else 1
    other_idx = 1 - chosen_idx

    def orion_hand_at(pos):
        """Return (joints, valid, used_side_idx) with dominant side + optional fallback."""
        if bool(valid_npz[pos, chosen_idx]):
            return joints_npz[pos, chosen_idx], True, chosen_idx
        if fallback_allowed and bool(valid_npz[pos, other_idx]):
            return joints_npz[pos, other_idx], True, other_idx
        return None, False, chosen_idx

    # Run Mercury-like pinch gate over selected Orion frames.
    gate = OrionJointPinchGate()
    orion_gate_pinched = []
    orion_gate_pressed = []
    used_side = []
    gap_vals = []
    palm_vals = []
    for pos, i in enumerate(selected):
        j, v, sidx = orion_hand_at(pos)
        used_side.append(sidx)
        t_ns = int(orion_rows[i]["ts_ns"])
        pinched, pressed, _ = gate.update(j, v, t_ns)
        orion_gate_pinched.append(pinched)
        orion_gate_pressed.append(pressed)
        if v:
            gap_vals.append(float(np.linalg.norm(j[8] - j[4]) * 1000.0))
            palm_vals.append(float(np.linalg.norm(j[9] - j[0]) * 1000.0))
        else:
            gap_vals.append(None)
            palm_vals.append(None)

    m_by_idx = {int(r["bright_index"]): r for r in mercury}
    full_tracked = sum(1 for r in mercury if int(r["tracked"]) == 1)
    full_n = len(mercury)
    full_presses = sum(int(r["pressed"]) for r in mercury if r["pressed"] != "")

    compare_rows = []
    both_gaps = []
    mercury_gaps = []
    orion_gaps = []
    mercury_pinch_both = []
    orion_pinch_both = []
    n_m_tracked = n_o_valid = n_o_stereo = n_o_filled = n_both = n_m_only = n_o_only = 0
    n_o_any = n_both_any = n_fallback = 0

    for pos, i in enumerate(selected):
        r = orion_rows[i]
        m = m_by_idx.get(i)
        m_tracked = bool(m and int(m["tracked"]) == 1)
        m_pinched = bool(m and int(m["pinched"]) == 1)
        m_pressed = bool(m and int(m["pressed"]) == 1)
        m_gap = _f(m["gap_mm"]) if m else None
        m_palm = _f(m["palm_mm"]) if m else None
        sidx = used_side[pos]
        s_txt = "lh" if sidx == 0 else "rh"
        o_valid = gap_vals[pos] is not None
        o_any = bool(int(r["valid_lh"]) or int(r["valid_rh"]))
        o_stereo = bool(int(r[f"stereo_{s_txt}"]))
        o_filled = bool(int(r[f"filled_{s_txt}"]))
        o_conf = _f(r[f"conf_{s_txt}"])
        o_gap = gap_vals[pos]
        o_palm = palm_vals[pos]
        o_pinched = orion_gate_pinched[pos]
        if fallback_allowed and o_valid and sidx != chosen_idx:
            n_fallback += 1

        n_m_tracked += int(m_tracked)
        n_o_valid += int(o_valid)
        n_o_stereo += int(o_stereo)
        n_o_filled += int(o_filled)
        n_o_any += int(o_any)
        if m_tracked and o_valid:
            n_both += 1
        elif m_tracked and not o_valid:
            n_m_only += 1
        elif (not m_tracked) and o_valid:
            n_o_only += 1
        n_both_any += int(m_tracked and o_any)

        if m_tracked and o_valid:
            if m_gap is not None and o_gap is not None:
                mercury_gaps.append(m_gap)
                orion_gaps.append(o_gap)
                both_gaps.append(o_gap - m_gap)
            mercury_pinch_both.append(int(m_pinched))
            orion_pinch_both.append(int(o_pinched))

        compare_rows.append({
            "bright_index": i,
            "ts_ns": r["ts_ns"],
            "mercury_tracked": int(m_tracked),
            "mercury_pinched": int(m_pinched),
            "mercury_pressed": int(m_pressed),
            "mercury_gap_mm": "" if m_gap is None else f"{m_gap:.2f}",
            "mercury_palm_mm": "" if m_palm is None else f"{m_palm:.2f}",
            "orion_valid": int(o_valid),
            "orion_used_side": s_txt,
            "orion_any_valid": int(o_any),
            "orion_stereo": int(o_stereo),
            "orion_filled": int(o_filled),
            "orion_conf": "" if o_conf is None else f"{o_conf:.4f}",
            "orion_gap_mm": "" if o_gap is None else f"{o_gap:.2f}",
            "orion_palm_mm": "" if o_palm is None else f"{o_palm:.2f}",
            "orion_pinched": int(o_pinched),
            "orion_pressed": int(orion_gate_pressed[pos]),
            "both_tracked": int(m_tracked and o_valid),
            "gap_diff_mm": f"{o_gap - m_gap:.2f}" if (m_tracked and o_valid and m_gap is not None and o_gap is not None) else "",
        })

    n = len(selected)

    def pct(x):
        return 100.0 * x / n if n else 0.0

    stats = {
        "clip": clip_dir.name,
        "chosen_side": chosen,
        "orion_processed_frames": n,
        "mercury_full_frames": full_n,
        "mercury_tracked_pct_full": pct(full_tracked) if full_n else 0.0,
        "mercury_tracked_on_selected": n_m_tracked,
        "mercury_tracked_pct_selected": pct(n_m_tracked),
        "orion_valid": n_o_valid,
        "orion_valid_pct": pct(n_o_valid),
        "orion_any_valid_pct": pct(n_o_any),
        "orion_stereo_pct": pct(n_o_stereo),
        "orion_filled_pct": pct(n_o_filled),
        "orion_side_fallback_frames": n_fallback,
        "both_tracked": n_both,
        "mercury_only": n_m_only,
        "orion_only": n_o_only,
        "neither": n - n_both - n_m_only - n_o_only,
        "both_tracked_any_hand": n_both_any,
        "mercury_presses_selected": sum(int(r["mercury_pressed"]) for r in compare_rows),
        "orion_pinch_onsets": sum(1 for x in orion_gate_pressed if x),
    }
    if both_gaps:
        bg = np.asarray(both_gaps)
        mg = np.asarray(mercury_gaps)
        og = np.asarray(orion_gaps)
        stats["gap_both_n"] = int(bg.size)
        stats["gap_mae_mm"] = float(np.mean(np.abs(bg)))
        stats["gap_rmse_mm"] = float(np.sqrt(np.mean(bg * bg)))
        stats["gap_bias_mm"] = float(np.mean(bg))
        stats["mercury_gap_p50_mm"] = float(np.median(mg))
        stats["orion_gap_p50_mm"] = float(np.median(og))
        if bg.size > 2 and np.std(mg) > 1e-9 and np.std(og) > 1e-9:
            stats["gap_pearson_r"] = float(np.corrcoef(mg, og)[0, 1])
        else:
            stats["gap_pearson_r"] = None
    if mercury_pinch_both:
        mp = np.asarray(mercury_pinch_both, dtype=bool)
        op = np.asarray(orion_pinch_both, dtype=bool)
        stats["pinch_both_frames"] = int(mp.size)
        stats["pinch_mercury_frames"] = int(mp.sum())
        stats["pinch_orion_frames"] = int(op.sum())
        stats["pinch_agreement"] = float(np.mean(mp == op))
        tp = int(np.sum(mp & op))
        fp = int(np.sum((~mp) & op))
        fn = int(np.sum(mp & (~op)))
        stats["pinch_tp"] = tp
        stats["pinch_fp"] = fp
        stats["pinch_fn"] = fn
        stats["pinch_precision"] = tp / (tp + fp) if tp + fp else None
        stats["pinch_recall"] = tp / (tp + fn) if tp + fn else None
    if "elapsed_s" in meta:
        stats["orion_s_per_frame"] = meta.get("s_per_frame")
    return stats, compare_rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orion-root", type=Path, required=True)
    ap.add_argument("--mercury-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--side", choices=("auto", "left", "right"), default="auto")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    clip_dirs = sorted(p for p in args.orion_root.iterdir() if p.is_dir() and (p / "orion.csv").is_file())
    results = []
    md_lines = [
        "# Orion vs Mercury — L3 bright-frame comparison",
        "",
        "Pinch state uses Mercury's PinchGate ported to Orion's 21 3D joints (enter_ratio_3d=0.565, release_ratio_3d=0.68, image 0.48/0.58, index-extension gate).",
        "`side=auto` picks the dominant valid hand per clip and falls back to the other hand on frames where the dominant side is invalid (reported as fallback frames).",
        "",
        "| clip | side | frames | M tracked% | O valid% | O stereo% | fallback | both | M-only | O-only | gap MAE/RMSE (mm) | gap r | pinch agree | M/O presses | s/frame |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for cdir in clip_dirs:
        mpath = args.mercury_root / f"{cdir.name}.csv"
        if not mpath.is_file():
            print(f"skip {cdir.name}: missing mercury csv {mpath}")
            continue
        stats, rows = compare_clip(cdir, mpath, args.side)
        results.append(stats)
        with (args.out / f"{cdir.name}_compare.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        gap_txt = (
            f"{stats.get('gap_mae_mm', float('nan')):.2f}/{stats.get('gap_rmse_mm', float('nan')):.2f}"
            if stats.get("gap_both_n") else "-"
        )
        r_txt = f"{stats['gap_pearson_r']:.3f}" if stats.get("gap_pearson_r") is not None else "-"
        agree_txt = f"{stats['pinch_agreement'] * 100:.1f}%" if "pinch_agreement" in stats else "-"
        presses_txt = f"{stats['mercury_presses_selected']}/{stats['orion_pinch_onsets']}"
        spf_txt = f"{stats.get('orion_s_per_frame', 0):.2f}" if stats.get("orion_s_per_frame") else "-"
        md_lines.append(
            f"| {stats['clip']} | {stats['chosen_side']} | {stats['orion_processed_frames']} | "
            f"{stats['mercury_tracked_pct_selected']:.1f} | {stats['orion_valid_pct']:.1f} | "
            f"{stats['orion_stereo_pct']:.1f} | {stats.get('orion_side_fallback_frames', 0)} | "
            f"{stats['both_tracked']} | {stats['mercury_only']} | {stats['orion_only']} | "
            f"{gap_txt} | {r_txt} | {agree_txt} | {presses_txt} | {spf_txt} |"
        )

    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "summary.md").write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
