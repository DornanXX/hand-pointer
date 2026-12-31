"""CV10 (KB4 fisheye stereo) -> row-aligned pinhole stereo rectification.

Geometry (see tools/hand_tracking/stereo.py for the conventions):
    p_right = R_lr @ p_left + t_lr, right centre in left frame C_r = -R_lr.T @ t_lr.
The two CV10 cameras are toed out ~44 deg relative to each other, so rectification
is mandatory before feeding a rectified-stereo model (Orion).

Virtual cameras share one orientation R_v (rows = virtual x/y/z axes in left-frame
coordinates) with x along the baseline and z along the bisector of the two optical
axes. Right virtual centre is [baseline, 0, 0]. Both use the same pinhole K, so
epipolar lines are rows and disparity is non-negative along +x.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.hand_tracking.stereo import Kb4Camera, StereoRig, MAX_THETA  # noqa: E402


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return v / n


def _project_kb4(cam: Kb4Camera, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Kb4Camera.project. dirs (..., 3) in camera optical frame (z forward).

    Returns (pixels (..., 2), valid (...)) where valid is False for rays behind the
    camera or beyond the calibrated theta limit.
    """
    dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    radial = np.hypot(dx, dy)
    theta = np.arctan2(radial, dz)
    th2 = theta * theta
    k1, k2, k3, k4 = cam.k
    poly = 1.0 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4)))
    rd = theta * poly
    s = np.where(radial > 1e-12, rd / np.maximum(radial, 1e-12), 0.0)
    u = cam.fx * dx * s + cam.cx
    v = cam.fy * dy * s + cam.cy
    valid = (dz > 1e-6) & (theta <= MAX_THETA) & np.isfinite(u) & np.isfinite(v)
    return np.stack([u, v], axis=-1), valid


class Cv10Rectifier:
    """Builds and applies the KB4 -> pinhole stereo rectification maps."""

    def __init__(
        self,
        calib_path: str | Path,
        width: int = 640,
        height: int = 480,
        hfov_deg: float = 90.0,
        align: str = "bisector",
    ) -> None:
        self.rig = StereoRig.load(calib_path)
        self.width = int(width)
        self.height = int(height)
        self.hfov_deg = float(hfov_deg)
        if align != "bisector":
            raise ValueError("only align='bisector' is implemented")

        c_right = self.rig.centre_right
        self.baseline_m = float(np.linalg.norm(c_right))
        x_axis = _normalize(c_right)

        # Optical axes in the left-camera frame.
        d_left = np.array([0.0, 0.0, 1.0])
        d_right = self.rig.R.T @ np.array([0.0, 0.0, 1.0])
        forward = _normalize(d_left + d_right)
        z_axis = _normalize(forward - np.dot(forward, x_axis) * x_axis)
        y_axis = np.cross(z_axis, x_axis)  # x cross y = z (image y points down)
        self.R_v = np.stack([x_axis, y_axis, z_axis], axis=0)  # rows map left -> virtual

        fx = 0.5 * self.width / np.tan(np.radians(self.hfov_deg) / 2.0)
        fy = fx  # square pixels
        cx = 0.5 * self.width
        cy = 0.5 * self.height
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        u, v = np.meshgrid(
            np.arange(self.width, dtype=np.float64),
            np.arange(self.height, dtype=np.float64),
        )
        rays = np.stack(
            [(u - cx) / fx, (v - cy) / fy, np.ones_like(u)],
            axis=-1,
        )  # virtual camera frame

        # left: virtual direction -> left camera frame -> left KB4 projection
        dir_l = rays @ self.R_v  # rows: R_v.T @ ray
        uv_l, ok_l = _project_kb4(self.rig.left, dir_l)
        # right: left-frame direction -> right camera frame via R_lr -> right KB4
        dir_r = dir_l @ self.rig.R.T
        uv_r, ok_r = _project_kb4(self.rig.right, dir_r)

        self.map_x_left = np.where(ok_l, uv_l[..., 0], -1.0).astype(np.float32)
        self.map_y_left = np.where(ok_l, uv_l[..., 1], -1.0).astype(np.float32)
        self.map_x_right = np.where(ok_r, uv_r[..., 0], -1.0).astype(np.float32)
        self.map_y_right = np.where(ok_r, uv_r[..., 1], -1.0).astype(np.float32)
        self.valid_left = ok_l
        self.valid_right = ok_r

    def self_check(self, n: int = 200, seed: int = 0) -> dict:
        """Check vectorised projection against Kb4Camera.project and virtual row alignment."""
        rng = np.random.default_rng(seed)
        # Sample virtual-camera points inside the virtual FOV, 0.2..1.0 m.
        zs = rng.uniform(0.2, 1.0, n)
        tan_x = np.tan(np.radians(self.hfov_deg) / 2.0) * 0.9
        tan_y = tan_x * self.height / self.width
        xs = rng.uniform(-tan_x, tan_x, n) * zs
        ys = rng.uniform(-tan_y, tan_y, n) * zs
        pts_v = np.stack([xs, ys, zs], axis=-1)  # virtual left frame
        pts_l = pts_v @ self.R_v  # R_v.T @ p_v, in left camera frame
        pts_r = pts_l @ self.rig.R.T + self.rig.t  # right camera frame

        max_err_l = max_err_r = 0.0
        max_dy = 0.0
        for pv, pl, pr in zip(pts_v, pts_l, pts_r):
            if pv[2] <= 0 or pl[2] <= 0 or pr[2] <= 0:
                continue
            uv_l_ref = self.rig.left.project(pl)
            uv_r_ref = self.rig.right.project(pr)
            uv_l_vec, ok_l = _project_kb4(self.rig.left, pl)
            uv_r_vec, ok_r = _project_kb4(self.rig.right, pr)
            if ok_l:
                max_err_l = max(max_err_l, float(np.linalg.norm(uv_l_vec - uv_l_ref)))
            if ok_r:
                max_err_r = max(max_err_r, float(np.linalg.norm(uv_r_vec - uv_r_ref)))
            # Virtual pinhole projections: right virtual = X_v - [b,0,0].
            uv_l_virt = self._project_virtual(pv)
            uv_r_virt = self._project_virtual(pv - np.array([self.baseline_m, 0.0, 0.0]))
            max_dy = max(max_dy, abs(uv_l_virt[1] - uv_r_virt[1]))
        return {
            "max_projection_err_left_px": max_err_l,
            "max_projection_err_right_px": max_err_r,
            "max_row_mismatch_px": max_dy,
            "baseline_m": self.baseline_m,
            "baseline_virtual_x_m": float((self.R_v @ self.rig.centre_right)[0]),
        }

    def _project_virtual(self, p_v: np.ndarray) -> np.ndarray:
        z = float(p_v[2])
        return np.array(
            [
                self.K[0, 0] * float(p_v[0]) / z + self.K[0, 2],
                self.K[1, 1] * float(p_v[1]) / z + self.K[1, 2],
            ]
        )

    def rectify_eye(self, gray: np.ndarray, eye: int) -> np.ndarray:
        """Rectify one 480x640 eye image (eye 0=left, 1=right) to uint8 480x640."""
        if gray.shape != (480, 640):
            raise ValueError(f"expected 480x640 frame, got {gray.shape}")
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("OpenCV is required for rectification") from exc
        if eye == 0:
            mx, my = self.map_x_left, self.map_y_left
        elif eye == 1:
            mx, my = self.map_x_right, self.map_y_right
        else:
            raise ValueError("eye must be 0 (left) or 1 (right)")
        return cv2.remap(
            gray, mx, my, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    def rectify_pair(self, left_eye_gray: np.ndarray, right_eye_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rectify the two original eye images into the virtual row-aligned pair."""
        return self.rectify_eye(left_eye_gray, 0), self.rectify_eye(right_eye_gray, 1)

    def rectify(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Legacy helper: apply both maps to the same eye image (testing only)."""
        return self.rectify_eye(gray, 0), self.rectify_eye(gray, 1)

    def as_calib_json(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "K_left": self.K.tolist(),
            "K_right": self.K.tolist(),
            "baseline_m": self.baseline_m,
            "hfov_deg": self.hfov_deg,
            "source": "CV10 KB4 rectified via tools/orion_eval/rectify.py",
            "R_v": self.R_v.tolist(),
        }


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Print/check CV10 stereo rectification")
    ap.add_argument("--calib", default=str(Path.home() / "hvrg/hand-pointer/dataset/calibration/calibration.bin"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--hfov-deg", type=float, default=90.0)
    args = ap.parse_args()
    r = Cv10Rectifier(args.calib, args.width, args.height, args.hfov_deg)
    print(json.dumps({"calib": r.as_calib_json(), "self_check": r.self_check()}, indent=2))
