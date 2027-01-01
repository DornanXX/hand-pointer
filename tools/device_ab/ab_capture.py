#!/usr/bin/env python3
"""On-device A/B helper for Mercury vs MediaPipe hand tracking.

Reads CV10HandTrackingService logcat output, which already logs:

  hand backend=<backend> pinch_side=<0|1>
  pipeline created (<backend>); waiting for stereo frames
  hand tracked: ... pinch=%d gap=%.1fmm palm=%.0fmm gesture=%d raw=%d latency=%.0fms   (every 2 s)
  pinch down|up gap=%.1fmm latency=%.0fms
  stats frames=%d tracked=%d uvc=%d bright=%d dark=%d ...                                     (every 5 s)

Usage (adb serial from --serial, ANDROID_SERIAL, or the single connected device):

  python3 tools/device_ab/ab_capture.py set --backend mercury --pinch-side 0
  python3 tools/device_ab/ab_capture.py capture --seconds 25 --out /tmp/ab_mercury_side0.log
  python3 tools/device_ab/ab_capture.py analyze /tmp/ab_*.log

Changing the global settings only takes effect when the tracking service
starts a new pipeline (toggle bare-hand tracking off/on, or relaunch the app).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

TAG = "CV10HandService"
SETTING_BACKEND = "hvrg_hand_backend"
SETTING_PINCH_SIDE = "hvrg_pinch_side"

RE_BACKEND = re.compile(r"hand backend=(\S+)(?: pinch_side=(\d))?")
RE_STATS = re.compile(
    r"stats frames=(\d+) tracked=(\d+) uvc=(\d+) bright=(\d+) dark=(\d+) mismatch=(\d+)"
)
RE_TRACKED = re.compile(
    r"hand tracked: wrist=\(([-0-9.]+), ([-0-9.]+), ([-0-9.]+)\) pinch=(\d) gap=([-0-9.]+)mm "
    r"palm=([-0-9.]+)mm gesture=(-?\d+) raw=(-?\d+) latency=(\d+)ms"
)
RE_PINCH = re.compile(r"pinch (down|up) gap=([-0-9.]+)mm latency=(\d+)ms")
RE_TS = re.compile(r"^(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})\.(\d{3})\s")

MAX_TRACKED_SAMPLES = 0  # unlimited


def _adb_prefix(serial: str | None) -> list[str]:
    adb = shutil.which("adb")
    if adb is None:
        raise SystemExit("adb not found on PATH")
    cmd = [adb]
    if serial:
        cmd += ["-s", serial]
    return cmd


def _detect_serial() -> str | None:
    adb = shutil.which("adb")
    if adb is None:
        raise SystemExit("adb not found on PATH")
    out = subprocess.run([adb, "devices"], capture_output=True, text=True).stdout
    devices = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    if len(devices) == 1:
        return devices[0]
    if not devices:
        raise SystemExit("no adb device online (connect the phone first)")
    raise SystemExit("multiple adb devices; pass --serial: " + ", ".join(devices))


def _shell(serial: str | None, *args: str) -> str:
    cmd = _adb_prefix(serial) + ["shell", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise SystemExit(f"adb shell failed: {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def _parse_ts(line: str, year: int) -> float | None:
    m = RE_TS.match(line)
    if not m:
        return None
    month, day, hh, mm, ss, ms = (int(x) for x in m.groups())
    try:
        dt = datetime(year, month, day, hh, mm, ss, ms * 1000)
    except ValueError:
        return None
    return dt.timestamp()


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def _stats_block(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(s),
        "p50": round(statistics.median(s), 2),
        "p90": round(_percentile(s, 0.90), 2),
        "p95": round(_percentile(s, 0.95), 2),
        "mean": round(statistics.fmean(s), 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
    }


def parse_log(text: str, year: int | None = None) -> dict:
    year = year or datetime.now().year
    result: dict = {
        "backend": None,
        "pinch_side": None,
        "pipeline_created": None,
        "models_staged": None,
        "sessions": 0,
        "latency_ms": [],
        "pinch_event_latency_ms": [],
        "pinch_events": [],
        "gap_mm": [],
        "palm_mm": [],
        "gesture_changes": 0,
        "stats": [],
        "first_ts": None,
        "last_ts": None,
    }
    last_gesture = None
    for line in text.splitlines():
        ts = _parse_ts(line, year)
        if ts is not None:
            if result["first_ts"] is None:
                result["first_ts"] = ts
            result["last_ts"] = ts
        m = RE_BACKEND.search(line)
        if m:
            result["sessions"] += 1
            result["backend"] = m.group(1)
            result["pinch_side"] = int(m.group(2)) if m.group(2) else None
            continue
        if "Mercury models staged:" in line:
            result["models_staged"] = line.split("Mercury models staged:", 1)[1].strip()
            continue
        if "pipeline created (" in line:
            result["pipeline_created"] = line.split("pipeline created (", 1)[1].split(")", 1)[0]
            continue
        m = RE_TRACKED.search(line)
        if m:
            result["latency_ms"].append(float(m.group(9)))
            result["gap_mm"].append(float(m.group(5)))
            result["palm_mm"].append(float(m.group(6)))
            g = int(m.group(7))
            if last_gesture is not None and g != last_gesture:
                result["gesture_changes"] += 1
            last_gesture = g
            continue
        m = RE_PINCH.search(line)
        if m:
            ev = {"kind": m.group(1), "gap_mm": float(m.group(2)), "latency_ms": float(m.group(3))}
            if ts is not None:
                ev["t_rel_s"] = round(ts - result["first_ts"], 2) if result["first_ts"] else 0.0
            result["pinch_events"].append(ev)
            result["pinch_event_latency_ms"].append(ev["latency_ms"])
            continue
        m = RE_STATS.search(line)
        if m:
            result["stats"].append(
                {
                    "ts": ts,
                    "frames": int(m.group(1)),
                    "tracked": int(m.group(2)),
                    "uvc": int(m.group(3)),
                    "bright": int(m.group(4)),
                    "dark": int(m.group(5)),
                    "mismatch": int(m.group(6)),
                }
            )
    return result


def summarize(parsed: dict) -> dict:
    stats = parsed["stats"]
    summary: dict = {
        "backend": parsed["backend"],
        "pinch_side": parsed["pinch_side"],
        "sessions": parsed["sessions"],
        "pipeline_created": parsed["pipeline_created"],
        "models_staged": parsed["models_staged"],
        "duration_s": None,
        "hand_tracked_latency_ms": _stats_block(parsed["latency_ms"]),
        "pinch_event_latency_ms": _stats_block(parsed["pinch_event_latency_ms"]),
        "pinch_down": sum(1 for e in parsed["pinch_events"] if e["kind"] == "down"),
        "pinch_up": sum(1 for e in parsed["pinch_events"] if e["kind"] == "up"),
        "pinch_events": parsed["pinch_events"],
        "gesture_changes": parsed["gesture_changes"],
        "gap_mm": _stats_block(parsed["gap_mm"]),
    }
    if parsed["first_ts"] is not None and parsed["last_ts"] is not None:
        summary["duration_s"] = round(parsed["last_ts"] - parsed["first_ts"], 2)
    if len(stats) >= 2:
        a, b = stats[0], stats[-1]
        dt = (b["ts"] - a["ts"]) if (a["ts"] is not None and b["ts"] is not None) else None
        frames = b["frames"] - a["frames"]
        tracked = b["tracked"] - a["tracked"]
        bright = b["bright"] - a["bright"]
        dark = b["dark"] - a["dark"]
        summary["stats_delta"] = {
            "frames": frames,
            "tracked": tracked,
            "bright": bright,
            "dark": dark,
            "tracked_pct_of_bright": round(100.0 * tracked / bright, 2) if bright > 0 else None,
            "tracked_pct_of_frames": round(100.0 * tracked / frames, 2) if frames > 0 else None,
            "bright_fps": round(bright / dt, 2) if dt and dt > 0 else None,
            "uvc_fps": round((b["uvc"] - a["uvc"]) / dt, 2) if dt and dt > 0 else None,
            "window_s": round(dt, 2) if dt else None,
        }
    elif stats:
        b = stats[-1]
        summary["stats_last"] = {
            "frames": b["frames"],
            "tracked": b["tracked"],
            "bright": b["bright"],
            "dark": b["dark"],
            "tracked_pct_of_bright": round(100.0 * b["tracked"] / b["bright"], 2) if b["bright"] else None,
        }
    return summary


def cmd_set(args: argparse.Namespace) -> int:
    serial = args.serial or _detect_serial()
    if args.backend is not None:
        _shell(serial, "settings", "put", "global", SETTING_BACKEND, args.backend)
    if args.pinch_side is not None:
        _shell(serial, "settings", "put", "global", SETTING_PINCH_SIDE, str(args.pinch_side))
    backend = _shell(serial, "settings", "get", "global", SETTING_BACKEND)
    side = _shell(serial, "settings", "get", "global", SETTING_PINCH_SIDE)
    print(f"device={serial} {SETTING_BACKEND}={backend} {SETTING_PINCH_SIDE}={side}")
    print("note: restart bare-hand tracking (or relaunch the app) so a new pipeline picks these up")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    serial = args.serial or _detect_serial()
    backend = _shell(serial, "settings", "get", "global", SETTING_BACKEND)
    side = _shell(serial, "settings", "get", "global", SETTING_PINCH_SIDE)
    print(f"device={serial} {SETTING_BACKEND}={backend} {SETTING_PINCH_SIDE}={side}")
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    serial = args.serial or _detect_serial()
    prefix = _adb_prefix(serial)
    subprocess.run(prefix + ["logcat", "-c"], capture_output=True)
    cmd = prefix + ["logcat", "-v", "threadtime", "-s", f"{TAG}:I"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline = time.time() + args.seconds
    lines = []
    try:
        while time.time() < deadline:
            line = proc.stdout.readline() if proc.stdout else ""
            if not line:
                if proc.poll() is not None:
                    break
                continue
            lines.append(line)
    finally:
        try:
            proc.send_signal(signal.SIGINT)
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
    out.write_text("".join(lines))
    print(f"captured {len(lines)} lines in {args.seconds}s -> {out}")
    if args.analyze:
        print(fmt_summary(summarize(parse_log(out.read_text()))))
    return 0


def fmt_summary(s: dict) -> str:
    lines = []
    lines.append(
        f"backend={s['backend']} pinch_side={s['pinch_side']} sessions={s['sessions']} "
        f"pipeline={s['pipeline_created']} duration={s['duration_s']}s"
    )
    if s.get("models_staged"):
        lines.append(f"models_staged={s['models_staged']}")
    lat = s["hand_tracked_latency_ms"]
    if lat["n"]:
        lines.append(
            f"latency(hand tracked samples, n={lat['n']}): p50={lat['p50']} p90={lat['p90']} "
            f"p95={lat['p95']} mean={lat['mean']} min={lat['min']} max={lat['max']} ms"
        )
    else:
        lines.append("latency(hand tracked samples): none")
    pl = s["pinch_event_latency_ms"]
    if pl["n"]:
        lines.append(
            f"latency(pinch events, n={pl['n']}): p50={pl['p50']} p95={pl['p95']} max={pl['max']} ms"
        )
    lines.append(f"pinch down={s['pinch_down']} up={s['pinch_up']} gesture_changes={s['gesture_changes']}")
    if s.get("stats_delta"):
        d = s["stats_delta"]
        lines.append(
            f"tracking: bright_fps={d['bright_fps']} uvc_fps={d['uvc_fps']} "
            f"tracked% of bright={d['tracked_pct_of_bright']} of frames={d['tracked_pct_of_frames']} "
            f"(tracked={d['tracked']} bright={d['bright']} dark={d['dark']} over {d['window_s']}s)"
        )
    elif s.get("stats_last"):
        d = s["stats_last"]
        lines.append(
            f"tracking(last stats only): tracked={d['tracked']} bright={d['bright']} "
            f"tracked% of bright={d['tracked_pct_of_bright']}"
        )
    if s.get("gap_mm", {}).get("n"):
        g = s["gap_mm"]
        lines.append(f"gap_mm: p50={g['p50']} min={g['min']} max={g['max']} (n={g['n']})")
    return "\n".join(lines)


def cmd_analyze(args: argparse.Namespace) -> int:
    results = []
    for path in args.logs:
        p = Path(path)
        text = p.read_text(errors="replace")
        parsed = parse_log(text)
        summary = summarize(parsed)
        summary["file"] = str(p)
        results.append(summary)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    for r in results:
        print(f"== {r['file']}")
        print(fmt_summary(r))
        if r["pinch_events"] and args.events:
            for e in r["pinch_events"]:
                print(f"   pinch {e['kind']:4s} t={e.get('t_rel_s')}s gap={e['gap_mm']}mm latency={e['latency_ms']}ms")
        print()
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", help="adb serial (default: unique online device / ANDROID_SERIAL)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_set = sub.add_parser("set", help="set hvrg_hand_backend / hvrg_pinch_side global settings")
    p_set.add_argument("--backend", choices=["mercury", "mediapipe"])
    p_set.add_argument("--pinch-side", choices=["0", "1"])
    p_set.set_defaults(func=cmd_set)

    p_show = sub.add_parser("show", help="print current settings")
    p_show.set_defaults(func=cmd_show)

    p_cap = sub.add_parser("capture", help="clear logcat, record CV10HandService for N seconds, analyze")
    p_cap.add_argument("--seconds", type=int, default=25)
    p_cap.add_argument("--out", required=True)
    p_cap.add_argument("--analyze", action="store_true")
    p_cap.set_defaults(func=cmd_capture)

    p_an = sub.add_parser("analyze", help="parse saved logcat text files")
    p_an.add_argument("logs", nargs="+")
    p_an.add_argument("--json", help="write parsed summaries to JSON")
    p_an.add_argument("--events", action="store_true", help="print every pinch event")
    p_an.set_defaults(func=cmd_analyze)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
