"""
Cricket ball speed measurement  -  v5 (line calibration + 2-D / 3-D Kalman filtering)

Pipeline
    stump detector -> near/far wicket centres -> automatic 20.12 m longitudinal line
    + extra ground landmarks (pitch edges x creases / pitch model / surveyed file)
    -> calibrated camera intrinsics -> ground homography (validated) -> camera pose
    -> multi-scale ball detection -> static removal -> Kalman-gated tracking
    -> 2-D Kalman filter -> 3-D reconstruction from ball size -> bounce detection
    -> reconstruction validation -> 3-D Kalman filter (gravity + drag) + fixed-interval (RTS) smoother
    -> C1 / C2 speed on accepted measurements -> checks, uncertainty, debug images, JSON

World frame (metres)
    X = lateral, positive to the camera's right
    Y = vertical height above the pitch, positive UP
    Z = along the pitch; 0 at the NEAR wicket (closer to camera), 20.12 at the FAR wicket

The homography is used for the GROUND PLANE only. The airborne ball is reconstructed from its
camera ray plus a depth estimated from its apparent diameter.

NOTE: no accuracy figure is claimed. Validate against radar on representative videos before
relying on any number this script prints.

Usage
    python cricket_speed_fixed.py --video v1.mov --intrinsics cam.json [--output-dir out]
    python cricket_speed_fixed.py --calibrate-ball-size clip.mov:8.0 --intrinsics cam.json
    python cricket_speed_fixed.py --demo                 # synthetic end-to-end self-check
    python cricket_speed_fixed.py --grid                 # pixel grid (to survey landmarks)
    python cricket_speed_fixed.py --calibrate-camera DIR # chessboard -> intrinsics JSON
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ============================================================================
# INPUT PATHS  (edit these first, or pass the command-line options)
# ============================================================================
VIDEO_PATH             = "/content/v1.mov"
BALL_MODEL_PATH        = "/content/best.pt"
BOWLER_MODEL_PATH      = "/content/Bowler.pt"     # None to skip
STUMP_MODEL_PATH       = "/content/Stumps.pt"     # REQUIRED: locates the two wickets
PITCH_MODEL_PATH       = None                     # optional pitch seg / keypoint / corner model
CAMERA_INTRINSICS_PATH = None                     # strongly recommended (JSON or NPZ, see load_intrinsics)
PITCH_LANDMARKS_PATH   = None                     # optional surveyed ground points (JSON)
OUTPUT_DIR             = "."

# ============================================================================
# Physical constants (metres, seconds)
# ============================================================================
PITCH_LENGTH_M  = 20.12      # wicket to wicket
PITCH_WIDTH_M   = 3.05       # lateral pitch width
WICKET_WIDTH_M  = 0.2286     # outer width of the three stumps (used ONLY to sanity-check pitch width)
BALL_DIAMETER_M = 0.0715
GRAVITY_MS2     = 9.80665

# All *_PX thresholds are quoted for a video whose LONGER side is this many pixels.
TUNED_FOR_LONG_SIDE_PX = 1920.0

# ============================================================================
# Speed configuration
# ============================================================================
WINDOW_MIN_M = 5.0                  # C2 is searched at this 3-D distance from C1 ...
WINDOW_MAX_M = 8.0                  # ... up to this one
ALLOW_C2_FALLBACK = False           # True: allow "after_8m" / "first_to_last" (flagged, low confidence).
#                                     False: without a measurement 5-8 m from C1 no speed is reported.
MAX_SEARCH_SECONDS = 0.8
MAX_GAP_FRAMES_S = 0.15             # longest hole between accepted points inside the speed segment
MAX_BALL_SPEED_MS = 50.0            # physical gate: 180 km/h
MIN_CONF = 0.05
MIN_PLAUSIBLE_KMH, MAX_PLAUSIBLE_KMH = 30.0, 175.0
MIN_FALLBACK_DIST_M = 2.0
MIN_FALLBACK_FRAMES = 3
MIN_ACCEPTED_FRACTION = 0.6         # accepted 3-D measurements / frames between C1 and C2
MAX_REJECTED_FRACTION = 0.4         # rejected 3-D measurements / all usable measurements
MIN_LONGITUDINAL_FRACTION = 0.5     # |dZ| / distance: a delivery travels mostly along the pitch
MAX_SPEED_SIGMA_KMH = 15.0          # max model RANDOM (1-sigma) speed uncertainty for a valid result
VERT_ACCEL_TOL_MS2 = 8.0            # allowed |fitted vertical acceleration + g| (or 3 sigma if larger)
GROUND_PENETRATION_TOL_M = 0.5      # smoothed path may not go further below ground than this
MIN_PRE_BOUNCE_POINTS = 5

# --- timing ---
FPS_OVERRIDE = None                 # e.g. 120.0 / 240.0 for slow-motion clips with a wrong playback fps
FPS_MISMATCH_TOL = 0.05
TIMESTAMP_SIGMA_S = 0.0005           # 1-sigma jitter of one frame timestamp
# Rolling shutter: a ball that moves across the sensor is exposed at a slightly different time in each
# row. None = readout time unknown (not corrected; added to the speed uncertainty).
ROLLING_SHUTTER_READOUT_S = None     # seconds to read one full frame (measure it for your phone / mode)
ROLLING_SHUTTER_AXIS = "+v"          # direction of readout in the decoded image: +v, -v, +u or -u

# ============================================================================
# Depth from ball size
# ============================================================================
# d_true_px = d_box_px * DIAMETER_CORRECTION - BALL_BOX_PADDING_PX
# This is a property of YOUR DETECTOR (how generous its boxes are). Measure it with a ball at a
# surveyed distance and then set DIAMETER_CORRECTION_CALIBRATED = True. Do NOT tune it per video.
DIAMETER_CORRECTION = 1.0
BALL_BOX_PADDING_PX = 0.0
DIAMETER_CORRECTION_CALIBRATED = False
DIAMETER_SYSTEMATIC_REL = 0.10      # 1-sigma relative scale uncertainty while uncalibrated
DIAMETER_SYSTEMATIC_REL_CALIBRATED = 0.03
DIAMETER_SIGMA_PX = 0.7             # random box-size noise (pixels) ...
DIAMETER_SIGMA_REL = 0.06           # ... plus this fraction of the diameter
DIAMETER_GATE_SIGMA = 4.0           # reject a box size this many sigmas from the fitted path
MIN_DEPTH_CONF = 0.10               # weaker detections may be tracked in 2-D but give no depth
MAX_BALL_ASPECT = 2.0               # box long/short side above this: blur / occlusion / not a ball
ASPECT_BLEND_SIGMAS = (3.0, 5.0)    # |w-h| in diameter sigmas: mean of both sides -> smaller side
GOOD_DIAMETER_REL_SIGMA = 0.12      # depth is "good" below this relative diameter noise, else "uncertain"
SIZE_JUMP_SIGMAS = 4.0              # abrupt apparent-size change against neighbouring frames ...
SIZE_JUMP_MIN_REL = 0.25            # ... and at least this relative difference
SIZE_NOISE_MAX_INFLATION = 3.0      # cap on the data-driven increase of the diameter noise
BALL_SIZE_MIN_SAMPLES = 20          # detections needed by --calibrate-ball-size
BALL_SIZE_REL_STD_FLOOR = 0.01      # surveying the distance is never better than this
MIN_BALL_DIAMETER_PX = 3.0
MAX_DIAMETER_REL_SIGMA = 0.40       # noisier than this -> depth declared unreliable
MIN_DEPTH_M, MAX_DEPTH_M = 1.0, 60.0
MAX_LATERAL_M = 8.0
MAX_HEIGHT_M = 4.5                  # an airborne delivery is never higher than this
Z_BOUNDS_M = (-4.0, 23.5)           # along the pitch (near wicket 0, far wicket 20.12)
RECON_MIN_VALID_FRACTION = 0.6      # usable depth / accepted detections before the bounce
RECON_MIN_INLIER_FRACTION = 0.7     # points consistent with ONE smooth 3-D flight (before any filtering)
RECON_MAX_REDUCED_CHI2 = 3.0        # robust (median based)
GROUND_CONTACT_MIN_TOL = 0.06       # size-based vs ground-ray depth at the bounce: allowed mismatch ...
GROUND_CONTACT_MAX_SIGMA = 0.07     # ... the comparison is inconclusive when noisier than this
GROUND_CONTACT_MIN_SCATTER = 0.35

# ============================================================================
# 2-D Kalman filter  (state u, v, vu, vv)
# ============================================================================
KF2D_ACCEL_PSD = 1500.0 ** 2        # white-acceleration spectral density, px^2/s^3 (best of a 25x grid on
#                                     synthetic trajectories, see tune_filters.py; check on your videos)
KF2D_BASE_SIGMA_PX = 1.5            # centre noise of a confidence-1 detection
KF2D_SIGMA_PER_DIAMETER = 0.08      # extra centre noise per pixel of ball diameter (blur)
KF2D_INIT_VEL_SIGMA = 3000.0        # px/s
KF2D_GATE_CHI2 = 16.0               # Mahalanobis^2 gate, 2 dof
KF2D_MAX_PIXEL_SPEED = 6000.0       # px/s, hard physical limit on accepted jumps
NEW_TRACK_MAX_PIXEL_SPEED = 3600.0  # px/s, gate for the second point of a track
MAX_TRACK_GAP_S = 0.10              # tentative-track expiry
MAX_PREDICT_GAP_S = 0.15            # prediction-only limit before a track is declared lost
KF2D_MAX_POS_SIGMA_PX = 250.0       # a 2-D track whose predicted position is this uncertain is lost
REINIT_MAX_GAP_S = 0.8              # after a loss, a later track may continue the same flight within this time
REINIT_MIN_POINTS = 4
REINIT_MIN_COS = 0.7                # direction agreement across the gap
REINIT_MAX_SPEED_RATIO = 3.0

# ============================================================================
# 3-D Kalman filter  (state X, Y, Z, Vx, Vy, Vz)
# ============================================================================
# Chosen with tune_filters.py on SYNTHETIC trajectories (drag mismatch + swing), not on real video.
KF3D_ACCEL_PSD = (2.0, 2.0, 4.0)    # m^2/s^3 for X (swing), Y (lift), Z (residual drag) beyond the model
# quadratic air drag a = -k |v| v with k = rho Cd A / (2 m) = 1.2 * 0.45 * 0.004015 / (2 * 0.160)
DRAG_COEFF_PER_M = 0.0068
DRAG_REL_UNCERTAINTY = 0.35         # Cd of a cricket ball is roughly 0.3 .. 0.6 (seam, wear, Reynolds number)
KF3D_INIT_VEL_SIGMA = 80.0          # m/s, weak velocity prior
KF3D_GATE_CHI2 = 16.27              # 99.9 %, 3 dof
KF3D_MAX_POS_SIGMA_M = 6.0          # track rejected if predicted position uncertainty exceeds this
KF3D_INIT_TRIES = 3                 # alternative start points tried (guards against a bad first point)
SPEED_ESTIMATE_SOURCE = "smoothed"  # "smoothed" (RTS, recommended) or "filtered" (forward only)

# ============================================================================
# Bounce detection
# ============================================================================
BOUNCE_MIN_POINTS_AFTER = 3
BOUNCE_Z_SCORE = 4.0                # significance of the upward velocity kink for "detected"
BOUNCE_Z_SCORE_WEAK = 2.5           # ... for "uncertain"
BOUNCE_MIN_KINK_PX_S = 200.0        # minimum change of image vertical velocity
BOUNCE_NOISE_FLOOR_PX = 1.5
BOUNCE_GUARD_S = 0.01               # also drop points this close before the estimated contact time
BOUNCE_MAX_HEIGHT_M = 0.8           # reconstructed height at contact must be below this (or 2 sigma)

# ============================================================================
# VIDEO / MODEL CONFIGURATION
# ============================================================================
SEARCH_ROI_MODE = "auto"            # "auto" (from validated camera model) or "manual"
SEARCH_ROI = (0.00, 0.25, 0.90, 0.70)
ROI_MAX_HEIGHT_M = 3.0
ROI_HALF_WIDTH_M = 2.5
ROI_NEAR_Z_M = 0.0
ROI_FAR_Z_M = 20.12
ROI_MIN_DEPTH_M = 3.0
ROI_MARGIN_FRAC = 0.03

RELEASE_FRAME = None

DETECT_CONF = 0.05
DETECT_SCALES = (1.0, 0.6, 0.35)
MAX_IMGSZ = 2048
CANDIDATES_PER_FRAME = 6

BOWLER_CONF = 0.30
BOWLER_IMGSZ = 960
BOWLER_CLASS_KEYWORD = None
RELEASE_LOOKBACK_S = 0.30
RELEASE_LOOKAHEAD_FRAMES = 6

# ============================================================================
# Calibration configuration
# ============================================================================
STUMP_CONF = 0.30
STUMP_IMGSZ = 1280
STUMP_CLASS_KEYWORD = "stump"
CALIB_MAX_SAMPLES = 40              # frames sampled across the video
CALIB_MEDIAN_FRAMES = 25            # frames in the temporal-median image used for line finding
MIN_WICKET_FRAMES = 3
WICKET_MIN_CONSISTENT_FRAC = 0.6
WICKET_CENTER_TOL_FRAC = 0.15       # of wicket box height
WICKET_MIN_SIZE_RATIO = 1.3         # near wicket must look this much bigger (identification only)

PITCH_CONF = 0.30
PITCH_IMGSZ = 1280
PITCH_AREA_CLASS_KEYWORD = "pitch"  # segmentation class whose side edges are the pitch boundaries
PITCH_KEYPOINT_NAMES: Optional[Sequence[str]] = None   # landmark name for each keypoint index
PITCH_CLASS_LANDMARKS: Dict[str, str] = {              # detector class name -> landmark name
    "near_left_corner": "near_left_corner", "near_right_corner": "near_right_corner",
    "far_left_corner": "far_left_corner", "far_right_corner": "far_right_corner",
}
ALLOW_COLOR_EDGE_CALIBRATION = True # classical colour-edge + crease method when no model result
EDGE_COLOR_MIN_DISTANCE = 12.0      # Lab units
EDGE_MIN_INLIERS = 15
EDGE_MIN_INLIER_FRAC = 0.6
VP_MAX_ANGLE_DEG = 3.0              # wicket line must pass through the pitch-edge vanishing point
PITCH_WIDTH_CHECK_RANGE_M = (2.4, 3.8)  # width implied by the stump-set width must fall in here
CREASE_MAX_ANGLE_DEG = 25.0

# --- crease-based calibration (white bowling + popping creases; no pitch edges / pitch width needed) ---
ALLOW_CREASE_CALIBRATION = True     # tried BEFORE the colour-edge method, which assumes a 3.05 m wide strip
POPPING_CREASE_Z_M = 1.22           # popping crease: 4 ft in front of the stumps, towards the far wicket
CREASE_BLUR_SET_FRAC = 0.28         # horizontal smoothing length / near stump-set width (px, clamped 21..81)
CREASE_RIDGE_FRAC = 0.35            # ridge threshold / 99.9th percentile of the ridge map (clamped 14..40)
CREASE_MIN_SPAN_SETS = 3.0          # a crease must span at least this many stump-set widths
CREASE_MIN_COVERAGE = 0.25          # fraction of its columns that must carry paint (stumps / people occlude)
CREASE_MAX_SLOPE = 0.35             # |dv/du| of a crease in the image
CREASE_MAX_CANDIDATES = 3           # popping-crease candidates that are each solved
CREASE_COST_AMBIGUITY = 2.0         # two poses with costs this close and different geometry -> refuse
CREASE_SLOPE_MODEL_SIGMA = 0.0025   # rad: painted creases are parallel only to ~0.15 deg (not a noise term)
CREASE_OFFSET_SIGMA_PX = 0.75       # crease position noise floor (at 1920 px long side)
CREASE_SPACING_SIGMA_M = 0.04      # painted creases are not exactly 1.22 m apart; f scales with this spacing
WICKET_EDGE_SIGMA_PX = 2.0          # stump-set edge / far wicket base noise from the detector (at 1920 px)

RANSAC_REPROJ_PX = 4.0
MAX_REPROJ_RMS_PX = 5.0
MIN_INLIER_FRAC = 0.75
MAX_HOMOGRAPHY_CONDITION = 1e6
WICKET_AXIS_X_TOL_M = 0.30          # mapped wicket centres must have |X| below this
WICKET_DISTANCE_TOL_M = 0.80        # mapped wicket separation must be 20.12 +/- this
CAMERA_HEIGHT_RANGE_M = (0.3, 15.0)
CAMERA_NEAR_DISTANCE_RANGE_M = (1.0, 80.0)

SPEED_METHOD = "first_to_last"    # "first_to_last": first measured 3-D point -> last measured 3-D point before the bounce
                                    # "window": legacy C1 -> first measured point 5-8 m from C1
ALLOW_ESTIMATED_INTRINSICS = True   # default ON so a run without an intrinsics file still gives a LOW-confidence result (set False to refuse); was: # opt-in (--allow-estimated-intrinsics): fx=fy estimated, cx/cy and
                                    # zero distortion ASSUMED; results are then always low confidence
FOCAL_HFOV_RANGE_DEG = (8.0, 100.0) # field of view along the longer image side
FOCAL_MC_SAMPLES = 40
FOCAL_MC_NOISE_PX = 2.0             # landmark noise used to test whether focal length is observable
FOCAL_MAX_REL_STD = 0.08
CALIBRATED_FOCAL_REL_STD = 0.01     # assumed (and reported) when an intrinsics file states no uncertainty
FOCAL_REL_STD_FLOOR = 0.003         # a pattern fit never justifies less than this (focus, video-mode crop)
MAX_CALIB_RMS_PX = 1.0              # chessboard calibration / intrinsics-file reprojection limit (at 1920 px)
MIN_CALIB_VIEWS = 10
MIN_CALIB_COVERAGE = 0.6            # fraction of a 4x4 image grid that must contain chessboard corners
MIN_CALIB_TILT_DEG = 15.0           # views must differ in board tilt, otherwise focal length is weak
MAX_FOCAL_ASPECT_DIFF = 0.05        # |fx/fy - 1|
PRINCIPAL_POINT_TOL_FRAC = 0.25     # |cx - W/2| / W and |cy - H/2| / H
PITCH_WIDTH_TOL_M = 0.30            # recovered pitch width at either end must be 3.05 +/- this
VALID_CALIBRATION = "VALID_CALIBRATION"
INVALID_CALIBRATION = "INVALID_CALIBRATION"

# ============================================================================
# False-ball removal
# ============================================================================
STATIC_RADIUS_PX = 3.0
STATIC_MIN_FRAMES = 10
STATIC_MIN_SPAN_S = 0.6
MIN_TRACK_POINTS = 6
MIN_TRACK_TRAVEL_PX = 100.0
OUTLIER_PX = 10.0
BACKWARD_PX = 3.0
LEAD_JUMP_FACTOR = 3.0

WORLD_LANDMARKS: Dict[str, Tuple[float, float]] = {    # name -> (X, Z)
    "near_wicket": (0.0, 0.0),
    "far_wicket": (0.0, PITCH_LENGTH_M),
    "near_left_corner": (-PITCH_WIDTH_M / 2, 0.0),
    "near_right_corner": (PITCH_WIDTH_M / 2, 0.0),
    "far_left_corner": (-PITCH_WIDTH_M / 2, PITCH_LENGTH_M),
    "far_right_corner": (PITCH_WIDTH_M / 2, PITCH_LENGTH_M),
}
WICKET_NAMES = ("near_wicket", "far_wicket")


# ============================================================================
# Data containers
# ============================================================================
@dataclass(frozen=True)
class Candidate:
    """One ball detection in ORIGINAL video pixel coordinates."""
    u: float
    v: float
    conf: float
    diameter: float                 # smaller box side (tracking gates; depth uses apparent_diameter())
    long_side: float = 0.0
    truncated: bool = False         # box touches the search ROI border
    width: float = 0.0              # box width / height in original pixels (0 = unknown)
    height: float = 0.0
    size_spread: float = 0.0        # disagreement of the box size between inference scales, px

    @property
    def sides(self) -> Tuple[float, float]:
        if self.width > 0 and self.height > 0:
            return self.width, self.height
        return self.diameter, self.long_side if self.long_side > 0 else self.diameter

    @property
    def aspect(self) -> float:
        return self.long_side / self.diameter if self.diameter > 0 and self.long_side > 0 else 1.0


Candidates = Dict[int, List[Candidate]]


@dataclass
class VideoMeta:
    path: str
    width: int
    height: int
    fps_container: float
    fps: float
    n_frames: int
    times: np.ndarray               # seconds, one per frame
    timing_source: str              # "ffprobe" | "opencv" | "override" | "assumed"


def resolution_scale(width: int, height: int) -> float:
    return max(width, height) / TUNED_FOR_LONG_SIDE_PX


def calculate_distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


# ============================================================================
# Video helpers and timing
# ============================================================================
def video_info(path: str) -> Tuple[float, int, int]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    ok, fr = cap.read()
    cap.release()
    if not ok or not np.isfinite(fps) or fps <= 0:
        raise RuntimeError("Could not read first frame / FPS unknown.")
    h, w = fr.shape[:2]
    return fps, w, h


def valid_timestamps(ts, n_frames: int) -> bool:
    if ts is None or len(ts) != n_frames or n_frames < 2:
        return False
    ts = np.asarray(ts, float)
    return bool(np.all(np.isfinite(ts)) and np.all(np.diff(ts) > 0))


def get_timestamps(path: str, n_frames: int) -> Optional[np.ndarray]:
    """Per-frame presentation timestamps from ffprobe, or None if unavailable / inconsistent."""
    try:
        raw = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True, timeout=120).stdout
        vals = []
        for tok in raw.replace(",", " ").split():
            try:
                vals.append(float(tok))
            except ValueError:
                continue
        if valid_timestamps(vals, n_frames):
            return np.asarray(vals) - vals[0]
    except Exception:
        pass
    return None


def resolve_timing(fps: float, n_frames: int, ffprobe_ts=None, opencv_ts=None
                   ) -> Tuple[float, np.ndarray, str, List[str]]:
    """Choose the time base. Returns (fps, times, source, warnings)."""
    warnings: List[str] = []
    if FPS_OVERRIDE:
        fps = float(FPS_OVERRIDE)
        return fps, np.arange(n_frames) / fps, "override", [f"FPS_OVERRIDE = {fps} (constant frame interval)"]
    for source, ts in (("ffprobe", ffprobe_ts), ("opencv", opencv_ts)):
        if valid_timestamps(ts, n_frames):
            ts = np.asarray(ts, float) - float(ts[0])
            dts = np.diff(ts)
            fps_ts = 1.0 / float(np.median(dts))
            if abs(fps_ts - fps) / fps > FPS_MISMATCH_TOL:
                warnings.append(f"container fps {fps:.2f} != timestamp fps {fps_ts:.2f}; using timestamps "
                                "(for slow-motion clips check they match the capture rate)")
                fps = fps_ts
            if dts.max() > 1.5 * dts.min():
                warnings.append("variable frame rate: per-frame timestamps are used")
            return fps, ts, source, warnings
    warnings.append("no usable timestamps: assuming constant frame rate. For slow-motion / iPhone clips "
                    "set FPS_OVERRIDE if the real capture rate differs.")
    return fps, np.arange(n_frames) / fps, "assumed", warnings


def read_frames(path: str, indices: Sequence[int]):
    """Yield (index, frame) for the requested frame numbers, decoding sequentially (seek-safe)."""
    wanted = sorted(set(int(i) for i in indices if i >= 0))
    if not wanted:
        return
    cap = cv2.VideoCapture(path)
    idx, k = 0, 0
    while k < len(wanted):
        if not cap.grab():
            break
        if idx == wanted[k]:
            ok, fr = cap.retrieve()
            if ok:
                yield idx, fr
            k += 1
        idx += 1
    cap.release()


def read_frame(path: str, index: int) -> Optional[np.ndarray]:
    for _, fr in read_frames(path, [index]):
        return fr
    return None


def _class_filter(model, cls_ids, keyword: Optional[str]) -> List[bool]:
    """Keep only detections of the wanted class. Never falls back to 'accept everything' when the
    model has several classes and none matches the keyword."""
    if not keyword:
        return [True] * len(cls_ids)
    names = getattr(model, "names", {}) or {}
    all_names = list(names.values()) if isinstance(names, dict) else list(names)
    if any(keyword.lower() in str(n).lower() for n in all_names):
        return [keyword.lower() in str(names[int(c)]).lower() for c in cls_ids]
    if len(all_names) <= 1:         # single-class model with a different label: unambiguous
        return [True] * len(cls_ids)
    print(f"  WARNING: no class of this model matches '{keyword}' (classes: {all_names})")
    return [False] * len(cls_ids)


def _np(x) -> np.ndarray:
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def undistort_normalized(pts, K: np.ndarray, dist: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Pixels (N,2) -> distortion-free normalised coordinates (N,2), iterated to convergence
    (OpenCV's default fixed iteration count is inaccurate for strong distortion)."""
    pts = np.asarray(pts, float).reshape(-1, 1, 2)
    x = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    if dist is None or not np.any(dist):
        return x
    target = cv2.undistortPoints(pts, K, np.zeros(5)).reshape(-1, 2)      # distorted normalised coords
    zero = np.zeros(3)
    for _ in range(iterations):
        distorted, _ = cv2.projectPoints(np.c_[x, np.ones(len(x))].reshape(-1, 1, 3), zero, zero, np.eye(3), dist)
        step = distorted.reshape(-1, 2) - target
        if not np.all(np.isfinite(step)):
            return np.full_like(x, np.nan)
        if np.max(np.abs(step)) < 1e-10:
            break
        x = x - step
    return x


def undistort_pixels(pts, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Pixels (N,2) -> ideal pinhole pixels (N,2)."""
    n = undistort_normalized(pts, K, dist)
    return np.c_[n, np.ones(len(n))] @ K.T[:, :2]


# ============================================================================
# Ground homography (pixel <-> pitch plane).  GROUND POINTS ONLY.
# ============================================================================
class Homography:
    """H_w2i maps ground (X, Z, 1) to ideal (undistorted) pixels; H_i2w is its inverse.
    Both are sign-normalised so that valid points have a positive homogeneous denominator."""

    def __init__(self, H_w2i: np.ndarray, ref_world: np.ndarray, K=None, dist=None):
        H_w2i = np.asarray(H_w2i, float)
        if H_w2i.shape != (3, 3) or not np.all(np.isfinite(H_w2i)):
            raise ValueError("homography is not a finite 3x3 matrix")
        if abs(np.linalg.det(H_w2i / (np.linalg.norm(H_w2i) + 1e-300))) < 1e-14:
            raise ValueError("homography is singular")
        ref = np.c_[np.asarray(ref_world, float), np.ones(len(ref_world))]
        w = ref @ H_w2i[2]
        if np.all(w < 0):
            H_w2i = -H_w2i
        elif not np.all(w > 0):
            raise ValueError("homography puts calibration points on both sides of the horizon")
        H_i2w = np.linalg.inv(H_w2i)
        img = ref @ H_w2i.T
        img = img[:, :2] / img[:, 2:3]
        w_inv = np.c_[img, np.ones(len(img))] @ H_i2w[2]
        if np.all(w_inv < 0):
            H_i2w = -H_i2w
        self.H_w2i, self.H_i2w = H_w2i, H_i2w
        self.K, self.dist = K, dist

    def _ideal(self, u: float, v: float) -> Tuple[float, float]:
        if self.K is None or self.dist is None or not np.any(self.dist):
            return u, v
        p = undistort_pixels([(u, v)], self.K, self.dist)
        return float(p[0, 0]), float(p[0, 1])

    @staticmethod
    def _apply(H: np.ndarray, a: float, b: float) -> Optional[Tuple[float, float]]:
        p = H @ np.array([a, b, 1.0])
        if not np.all(np.isfinite(p)) or p[2] <= 1e-12 * max(1.0, abs(p[0]), abs(p[1])):
            return None
        q = p[:2] / p[2]
        return (float(q[0]), float(q[1])) if np.all(np.isfinite(q)) else None

    def image_to_ground(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """(X, Z) of the ground point seen at pixel (u, v); None at/above the horizon."""
        return self._apply(self.H_i2w, *self._ideal(u, v))

    def ground_to_image(self, X: float, Z: float) -> Optional[Tuple[float, float]]:
        p = self._apply(self.H_w2i, X, Z)
        if p is None or self.K is None or self.dist is None or not np.any(self.dist):
            return p
        n = np.linalg.inv(self.K) @ np.array([p[0], p[1], 1.0])
        d, _ = cv2.projectPoints(n.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return float(d[0, 0, 0]), float(d[0, 0, 1])

    def condition_number(self, world: np.ndarray, img: np.ndarray) -> float:
        def norm_t(p):
            c = p.mean(0)
            s = math.sqrt(2) / (np.mean(np.linalg.norm(p - c, axis=1)) + 1e-12)
            return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
        Hn = norm_t(img) @ self.H_w2i @ np.linalg.inv(norm_t(world))
        return float(np.linalg.cond(Hn))


def has_nondegenerate_quad(pts: np.ndarray, min_rel_area: float = 1e-4) -> bool:
    """True if some 4 points contain no (nearly) collinear triple."""
    pts = np.asarray(pts, float)
    if len(pts) < 4:
        return False
    span = np.ptp(pts, axis=0)
    scale = max(float(np.hypot(*span)), 1e-12) ** 2

    def area(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0
    for quad in itertools.combinations(range(len(pts)), 4):
        if all(area(*pts[list(t)]) / scale > min_rel_area for t in itertools.combinations(quad, 3)):
            return True
    return False


def solve_homography(img_pts, world_pts, ransac_px: float, K=None, dist=None
                     ) -> Tuple[Homography, np.ndarray, np.ndarray]:
    """RANSAC fit of the ground homography. Returns (Homography, inlier_mask, error_px per point).
    `img_pts` are raw pixels; lens distortion is removed first when K/dist are given."""
    img = np.asarray(img_pts, float).reshape(-1, 2)
    world = np.asarray(world_pts, float).reshape(-1, 2)
    if len(img) < 4 or len(img) != len(world):
        raise ValueError("need at least 4 image/world correspondences")
    if not (np.all(np.isfinite(img)) and np.all(np.isfinite(world))):
        raise ValueError("non-finite correspondence")
    ideal = img
    if K is not None and dist is not None and np.any(dist):
        ideal = undistort_pixels(img, K, dist)
    if not has_nondegenerate_quad(world) or not has_nondegenerate_quad(ideal):
        raise ValueError("calibration points are degenerate (collinear or coincident)")
    method = cv2.RANSAC if len(img) > 4 else 0
    H, mask = cv2.findHomography(world, ideal, method, ransac_px)
    if H is None:
        raise ValueError("cv2.findHomography failed")
    mask = np.ones(len(img), bool) if method == 0 else mask.ravel().astype(bool)
    if mask.sum() < 4 or not has_nondegenerate_quad(world[mask]):
        raise ValueError("not enough non-degenerate RANSAC inliers")
    hom = Homography(H, world[mask], K, dist)
    err = np.full(len(img), np.inf)
    for i, (X, Z) in enumerate(world):
        p = Homography._apply(hom.H_w2i, X, Z)
        if p is not None:
            err[i] = math.hypot(p[0] - ideal[i, 0], p[1] - ideal[i, 1])
    return hom, mask, err


# ============================================================================
# Camera model
# ============================================================================
_FLIP_Y = np.diag([1.0, -1.0, 1.0])  # public world (Y up) <-> right-handed solver frame (Y down)


@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray                    # solver frame -> camera
    t: np.ndarray
    source: str                      # "calibrated_file" | "estimated_from_ground_plane" | ...
    focal_rel_std: float = CALIBRATED_FOCAL_REL_STD
    provenance: Dict[str, str] = field(default_factory=dict)    # where each intrinsic parameter came from

    @property
    def intrinsics_status(self) -> str:
        return "calibrated" if self.source == "calibrated_file" else "estimated"

    def camera_to_world(self, camera_xyz) -> np.ndarray:
        """Camera frame (x right, y down, z forward, metres) -> pitch world frame."""
        return _FLIP_Y @ (self.R.T @ (np.asarray(camera_xyz, float) - self.t))

    @property
    def focal(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2.0)

    @property
    def center(self) -> np.ndarray:
        return _FLIP_Y @ (-self.R.T @ self.t)

    @property
    def world_to_camera_rotation(self) -> np.ndarray:
        return self.R @ _FLIP_Y

    def to_camera(self, world) -> np.ndarray:
        w = np.asarray(world, float).reshape(-1, 3)
        return w @ self.world_to_camera_rotation.T + self.t

    def project(self, world) -> np.ndarray:
        """World (N,3) -> pixels (N,2); NaN for points behind the camera."""
        pc = self.to_camera(world)
        out = np.full((len(pc), 2), np.nan)
        front = pc[:, 2] > 0.1
        if front.any():
            p, _ = cv2.projectPoints(pc[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
            out[front] = p.reshape(-1, 2)
        return out

    def normalized(self, u: float, v: float) -> Tuple[float, float]:
        p = undistort_normalized([(u, v)], self.K, self.dist)
        return float(p[0, 0]), float(p[0, 1])

    def point_at_depth(self, u: float, v: float, depth: float) -> np.ndarray:
        """World point on the ray of pixel (u, v) whose depth along the optical axis is `depth`."""
        xn, yn = self.normalized(u, v)
        return self.camera_to_world(depth * np.array([xn, yn, 1.0]))


def distortion_round_trip_px(K: np.ndarray, dist: np.ndarray, width: int, height: int) -> float:
    """Largest pixel error of undistort -> re-distort over a grid covering the image. A large value
    means the distortion coefficients cannot be inverted and must not be used."""
    gu, gv = np.meshgrid(np.linspace(0, width - 1, 9), np.linspace(0, height - 1, 9))
    pts = np.c_[gu.ravel(), gv.ravel()].reshape(-1, 1, 2)
    und = undistort_normalized(pts, K, dist)
    if not np.all(np.isfinite(und)):
        return float("inf")
    back, _ = cv2.projectPoints(np.c_[und, np.ones(len(und))].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    err = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
    return float(np.max(err)) if np.all(np.isfinite(err)) else float("inf")


def load_intrinsics(path: str, width: int, height: int
                    ) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """JSON / NPZ with camera_matrix (3x3), dist_coeffs, image_size [W, H]; optional focal_rel_std,
    rms_px, n_images. Rescaled when the video has the same aspect ratio; otherwise rejected.
    Returns (K, dist, focal relative std, info)."""
    if path.lower().endswith(".npz"):
        data = dict(np.load(path))
    else:
        with open(path) as fh:
            data = json.load(fh)
    for key in ("camera_matrix", "image_size"):
        if key not in data:
            raise ValueError(f"intrinsics file is missing '{key}'")
    info: Dict[str, Any] = dict(path=path, warnings=[])
    K = np.asarray(data["camera_matrix"], float).reshape(3, 3)
    if "dist_coeffs" in data:
        dist = np.asarray(data["dist_coeffs"], float).ravel()
        dist_note = "from intrinsics file"
    else:
        dist, dist_note = np.zeros(5), "ASSUMED zero (file has no dist_coeffs)"
        info["warnings"].append("intrinsics file has no distortion coefficients: zero distortion assumed")
    if len(dist) not in (4, 5, 8, 12, 14):
        raise ValueError(f"dist_coeffs must have 4, 5, 8, 12 or 14 values (got {len(dist)})")
    cw, ch = (float(x) for x in np.asarray(data["image_size"]).ravel()[:2])
    if cw <= 0 or ch <= 0:
        raise ValueError("image_size must be positive")
    sx, sy = width / cw, height / ch
    if abs(sx - sy) / max(sx, sy) > 0.01:
        raise ValueError(f"intrinsics were measured at {cw:.0f}x{ch:.0f}; video is {width}x{height} "
                         "(different aspect ratio / orientation: recalibrate in the same camera mode)")
    K = np.diag([sx, sy, 1.0]) @ K
    if not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.all(np.isfinite(dist)):
        raise ValueError("intrinsics contain invalid values")
    if abs(K[0, 0] / K[1, 1] - 1.0) > MAX_FOCAL_ASPECT_DIFF:
        raise ValueError(f"fx and fy differ by more than {100 * MAX_FOCAL_ASPECT_DIFF:.0f}%")
    if (abs(K[0, 2] - width / 2) > PRINCIPAL_POINT_TOL_FRAC * width
            or abs(K[1, 2] - height / 2) > PRINCIPAL_POINT_TOL_FRAC * height):
        raise ValueError("principal point is implausibly far from the image centre")
    if abs(K[0, 1]) > 1e-3 * K[0, 0] or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("camera_matrix is not a zero-skew pinhole matrix")
    if "rms_px" in data:
        rms = float(np.asarray(data["rms_px"]))
        limit = MAX_CALIB_RMS_PX * max(cw, ch) / TUNED_FOR_LONG_SIDE_PX
        if not np.isfinite(rms) or rms > max(limit, 0.5):
            raise ValueError(f"calibration reprojection error {rms:.2f} px is too high")
        info["rms_px"] = rms
    trip = distortion_round_trip_px(K, dist, width, height)
    if trip > 1.0 * resolution_scale(width, height):
        raise ValueError(f"distortion coefficients cannot be inverted over the image (error {trip:.1f} px)")
    if "focal_rel_std" in data:
        rel = float(np.asarray(data["focal_rel_std"]))
        if not np.isfinite(rel) or not 0 <= rel < 0.5:
            raise ValueError("focal_rel_std is invalid")
    else:
        rel = CALIBRATED_FOCAL_REL_STD
        info["warnings"].append(f"intrinsics file states no focal_rel_std: {100 * rel:.0f}% assumed")
    info["provenance"] = dict(fx="from intrinsics file", fy="from intrinsics file", cx="from intrinsics file",
                              cy="from intrinsics file", distortion=dist_note)
    return K, dist, rel, info


def estimate_pose(world_xz, img_px, K, dist) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Camera pose from ground points (IPPE + LM refinement). Returns (R, t, rms_px) or None."""
    world_xz = np.asarray(world_xz, float)
    obj = np.c_[world_xz[:, 0], np.zeros(len(world_xz)), world_xz[:, 1]].astype(np.float64)
    img = np.asarray(img_px, float).reshape(-1, 1, 2)
    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj.reshape(-1, 1, 3), img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj.reshape(-1, 1, 3), img, K, dist, rvec.copy(), tvec.copy())
        except cv2.error:
            pass
        R, _ = cv2.Rodrigues(rvec)
        t = np.asarray(tvec, float).ravel()
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            continue
        height = float((_FLIP_Y @ (-R.T @ t))[1])
        if height <= 0 or np.any((obj @ R.T + t)[:, 2] <= 0):
            continue
        proj, _ = cv2.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
        if np.isfinite(rms) and (best is None or rms < best[2]):
            best = (R, t, rms)
    return best


def _focal_search(world_xz, img_px, width, height, f_lo, f_hi, coarse: int) -> Optional[Tuple[float, float]]:
    def cost(logf):
        f = math.exp(logf)
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        pose = estimate_pose(world_xz, img_px, K, np.zeros(5))
        return pose[2] if pose else 1e9
    grid = np.linspace(math.log(f_lo), math.log(f_hi), coarse)
    vals = [cost(g) for g in grid]
    i = int(np.argmin(vals))
    if vals[i] >= 1e9 or i in (0, coarse - 1):
        return None
    a, b = grid[i - 1], grid[i + 1]
    phi = (math.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = cost(c), cost(d)
    for _ in range(22):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = cost(d)
    x = (a + b) / 2
    return math.exp(x), cost(x)


def estimate_focal_from_ground(world_xz, img_px, width: int, height: int
                               ) -> Tuple[Optional[float], float, str]:
    """Focal length from >= 4 ground points under EXPLICIT assumptions (square pixels, principal point
    at the image centre, no lens distortion). Accepted only if a Monte-Carlo noise test shows that
    the data actually constrain it. Returns (f or None, relative std, explanation)."""
    world_xz, img_px = np.asarray(world_xz, float), np.asarray(img_px, float)
    if len(world_xz) < 4 or not has_nondegenerate_quad(world_xz):
        return None, float("inf"), ("focal length needs >= 4 non-collinear NON-STUMP ground landmarks "
                                    f"(got {len(world_xz)})")
    long_side = max(width, height)
    f_lo = long_side / (2 * math.tan(math.radians(FOCAL_HFOV_RANGE_DEG[1]) / 2))
    f_hi = long_side / (2 * math.tan(math.radians(FOCAL_HFOV_RANGE_DEG[0]) / 2))
    res = _focal_search(world_xz, img_px, width, height, f_lo, f_hi, 40)
    if res is None:
        return None, float("inf"), "no focal length inside the plausible field of view explains the landmarks"
    f, rms = res
    if rms > MAX_REPROJ_RMS_PX * resolution_scale(width, height):
        return None, float("inf"), f"landmarks are inconsistent with a pinhole camera (rms {rms:.1f} px)"
    noise = FOCAL_MC_NOISE_PX * resolution_scale(width, height)
    rng = np.random.default_rng(12345)
    samples, failed = [], 0
    for _ in range(FOCAL_MC_SAMPLES):
        pert = img_px + rng.normal(0, noise, img_px.shape)
        r = _focal_search(world_xz, pert, width, height, f_lo, f_hi, 18)
        if r is None:
            failed += 1
        else:
            samples.append(r[0])
    if failed > 0.1 * FOCAL_MC_SAMPLES or len(samples) < 5:
        return None, float("inf"), "focal length is not observable from this view (estimate unstable under noise)"
    lo, hi = np.percentile(samples, [16, 84])
    rel = float((hi - lo) / 2 / f)
    if rel > FOCAL_MAX_REL_STD:
        return None, rel, (f"focal length poorly constrained: +/-{100 * rel:.1f}% under "
                           f"{noise:.1f} px landmark noise (limit {100 * FOCAL_MAX_REL_STD:.0f}%)")
    return f, rel, f"estimated from ground landmarks (rms {rms:.2f} px, +/-{100 * rel:.1f}%)"


# ============================================================================
# Wicket detection (stump model)  ->  ground centres of the two wickets
# ============================================================================
@dataclass
class WicketBox:
    x1: float
    x2: float
    base: float
    height: float
    conf: float

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, self.base

    @property
    def width(self) -> float:
        return self.x2 - self.x1


@dataclass
class WicketDetection:
    near: Optional[WicketBox]
    far: Optional[WicketBox]
    frames_used: int
    frames_sampled: int
    spread_px: float = 0.0
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.near is not None and self.far is not None


def _stump_boxes(frame, model) -> List[Tuple[float, float, float, float, float]]:
    r = model.predict(frame, conf=STUMP_CONF, imgsz=STUMP_IMGSZ, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xyxy, conf = _np(r.boxes.xyxy), _np(r.boxes.conf)
    keep = _class_filter(model, _np(r.boxes.cls), STUMP_CLASS_KEYWORD)
    return [(*map(float, xyxy[i]), float(conf[i])) for i in range(len(conf)) if keep[i]]


def group_wicket_boxes(boxes) -> List[WicketBox]:
    """Merge individual-stump boxes that belong to the same wicket."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in itertools.combinations(range(n), 2):
        a, b = boxes[i], boxes[j]
        ha, hb = a[3] - a[1], b[3] - b[1]
        h = max(ha, hb)
        gap = max(a[0], b[0]) - min(a[2], b[2])
        if abs(a[3] - b[3]) < 0.25 * h and gap < 0.35 * h and h / max(min(ha, hb), 1e-6) < 1.35:
            parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(boxes[i])
    return [WicketBox(min(b[0] for b in g), max(b[2] for b in g), float(np.median([b[3] for b in g])),
                      float(np.median([b[3] - b[1] for b in g])), max(b[4] for b in g))
            for g in groups.values()]


def split_near_far(groups: List[WicketBox]) -> Optional[Tuple[WicketBox, WicketBox]]:
    """(near, far). The near wicket is both lower in the image and clearly larger.
    Returns None when no pair, or more than one comparably confident pair, satisfies this."""
    pairs = [(n, f) for n, f in itertools.permutations(groups, 2)
             if n.base > f.base and n.height >= WICKET_MIN_SIZE_RATIO * f.height]
    if not pairs:
        return None
    pairs.sort(key=lambda p: -(p[0].conf + p[1].conf))
    if len(pairs) > 1 and (pairs[0][0].conf + pairs[0][1].conf) - (pairs[1][0].conf + pairs[1][1].conf) < 0.15:
        return None
    return pairs[0]


def aggregate_wickets(samples: List[Tuple[WicketBox, WicketBox]], n_sampled: int,
                      scale: float = 1.0) -> WicketDetection:
    """Temporal consensus over per-frame (near, far) pairs."""
    if len(samples) < MIN_WICKET_FRAMES:
        return WicketDetection(None, None, len(samples), n_sampled,
                               reason=f"both wickets seen in only {len(samples)} sampled frames "
                                      f"(need {MIN_WICKET_FRAMES})")
    med = [np.median([[s[k].center[0], s[k].center[1], s[k].height] for s in samples], axis=0) for k in (0, 1)]
    inl = [s for s in samples
           if all(math.hypot(s[k].center[0] - med[k][0], s[k].center[1] - med[k][1])
                  <= max(WICKET_CENTER_TOL_FRAC * med[k][2], 4.0 * scale) for k in (0, 1))]
    if len(inl) < MIN_WICKET_FRAMES or len(inl) < WICKET_MIN_CONSISTENT_FRAC * len(samples):
        return WicketDetection(None, None, len(inl), n_sampled,
                               reason=f"wicket positions are inconsistent across frames ({len(inl)}/{len(samples)}"
                                      " agree): moving camera or wrong detections")

    def merge(k):
        v = lambda a: float(np.median([getattr(s[k], a) for s in inl]))
        return WicketBox(v("x1"), v("x2"), v("base"), v("height"), v("conf"))
    near, far = merge(0), merge(1)
    spread = float(np.sqrt(np.mean([np.sum((np.subtract(s[0].center, near.center)) ** 2) for s in inl])))
    return WicketDetection(near, far, len(inl), n_sampled, spread)


def detect_wickets(frames: Sequence[np.ndarray], stump_model) -> WicketDetection:
    if stump_model is None:
        return WicketDetection(None, None, 0, len(frames), reason="no stump model: wickets cannot be located")
    if not frames:
        return WicketDetection(None, None, 0, 0, reason="no frames available for wicket detection")
    h, w = frames[0].shape[:2]
    samples = []
    for fr in frames:
        pair = split_near_far(group_wicket_boxes(_stump_boxes(fr, stump_model)))
        if pair:
            samples.append(pair)
    return aggregate_wickets(samples, len(frames), resolution_scale(w, h))


# ============================================================================
# Additional ground landmarks (pitch edges x creases, pitch model, surveyed file)
# ============================================================================
Line = Tuple[float, float]           # (slope, intercept)


@dataclass
class LandmarkSet:
    source: str
    points: Dict[str, Tuple[float, float]] = field(default_factory=dict)   # name -> pixel
    world: Dict[str, Tuple[float, float]] = field(default_factory=dict)    # name -> (X, Z)
    edge_inliers: List[Tuple[float, float]] = field(default_factory=list)
    edge_rejected: List[Tuple[float, float]] = field(default_factory=list)
    lines: Dict[str, Line] = field(default_factory=dict)   # left/right: u=a*v+b ; crease: v=m*u+c
    notes: List[str] = field(default_factory=list)
    reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.reason and len(self.points) > 0


def ransac_line(t: np.ndarray, y: np.ndarray, thresh: float, iters: int = 300
                ) -> Optional[Tuple[Line, np.ndarray]]:
    """Fit y = a*t + b robustly. Returns ((a, b), inlier mask)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 2:
        return None
    rng = np.random.default_rng(7)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(t), 2, replace=False)
        if abs(t[i] - t[j]) < 1e-9:
            continue
        a = (y[j] - y[i]) / (t[j] - t[i])
        mask = np.abs(y - (a * t + y[i] - a * t[i])) <= thresh
        if best is None or mask.sum() > best.sum():
            best = mask
    if best is None or best.sum() < 2 or np.ptp(t[best]) <= 0:
        return None
    for _ in range(2):
        a, b = np.polyfit(t[best], y[best], 1)
        mask = np.abs(y - (a * t + b)) <= thresh
        if mask.sum() < 2 or np.ptp(t[mask]) <= 0:
            break
        best = mask
    a, b = np.polyfit(t[best], y[best], 1)
    return (float(a), float(b)), best


def intersect_side_and_crease(side: Line, crease: Line) -> Optional[Tuple[float, float]]:
    """side: u = a*v + b ; crease: v = m*u + c."""
    a, b = side
    m, c = crease
    den = 1.0 - m * a
    if abs(den) < 1e-9:
        return None
    v = (m * b + c) / den
    return a * v + b, v


def _fit_side_lines(left_pts, right_pts, near: WicketBox, far: WicketBox, scale: float,
                    out: LandmarkSet) -> bool:
    """RANSAC the two pitch side edges and check them against the independent wicket line."""
    thresh = max(3.0 * scale, 2.0)
    v_range = near.base - far.base
    for name, pts in (("left", left_pts), ("right", right_pts)):
        if len(pts) < EDGE_MIN_INLIERS:
            out.reason = f"{name} pitch edge: only {len(pts)} edge points"
            return False
        p = np.asarray(pts, float)
        fit = ransac_line(p[:, 1], p[:, 0], thresh)
        if fit is None:
            out.reason = f"{name} pitch edge: no line fit"
            return False
        line, mask = fit
        out.edge_inliers += [tuple(q) for q in p[mask]]
        out.edge_rejected += [tuple(q) for q in p[~mask]]
        if (mask.sum() < EDGE_MIN_INLIERS or mask.mean() < EDGE_MIN_INLIER_FRAC
                or np.ptp(p[mask, 1]) < 0.5 * v_range):
            out.reason = (f"{name} pitch edge is not a reliable straight line "
                          f"({int(mask.sum())}/{len(p)} inliers)")
            return False
        out.lines[name] = line
    (al, bl), (ar, br) = out.lines["left"], out.lines["right"]
    w_near = (ar * near.base + br) - (al * near.base + bl)
    w_far = (ar * far.base + br) - (al * far.base + bl)
    if not (w_far > 0 and w_near > 1.15 * w_far):
        out.reason = "pitch edges do not converge toward the far wicket"
        return False
    for w, box, y_name in ((w_near, near, "near"), (w_far, far, "far")):
        mid = ((al + ar) * box.base + bl + br) / 2
        if abs(mid - box.center[0]) > 0.15 * w:
            out.reason = f"{y_name} wicket is not centred between the detected pitch edges"
            return False
    # concurrency: both edges and the wicket line are parallel in the world
    vp_v = (br - bl) / (al - ar)
    vp = np.array([al * vp_v + bl, vp_v])
    n = np.array(near.center)
    a, b = vp - n, np.array(far.center) - n
    cosang = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
    if angle > VP_MAX_ANGLE_DEG:
        out.reason = (f"wicket line misses the pitch-edge vanishing point by {angle:.1f} deg: "
                      "the detected edges are not parallel to the pitch axis")
        return False
    implied = w_near / max(near.width, 1e-6) * WICKET_WIDTH_M
    lo, hi = PITCH_WIDTH_CHECK_RANGE_M
    out.notes.append(f"pitch width implied by near stump-set width: {implied:.2f} m (expected {PITCH_WIDTH_M} m)")
    if not lo <= implied <= hi:
        out.reason = (f"detected strip is about {implied:.2f} m wide (stump-width check), not a "
                      f"{PITCH_WIDTH_M} m pitch: edges rejected")
        return False
    return True


def find_edge_points_by_color(img: np.ndarray, near: WicketBox, far: WicketBox, scale: float
                              ) -> Tuple[list, list]:
    """Walk outward from the wicket line on many rows until the surface colour changes."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    H, W = img.shape[:2]
    (un, vn), (uf, vf) = near.center, far.center

    def center_u(v):
        return uf + (un - uf) * (v - vf) / (vn - vf)

    def stump_w(v):
        return far.width + (near.width - far.width) * (v - vf) / (vn - vf)
    samples = []
    for v in np.linspace(vf + 0.08 * (vn - vf), vn - 0.08 * (vn - vf), 60):
        for k in (-3.0, -1.8, 1.8, 3.0):
            u = int(round(center_u(v) + k * stump_w(v)))
            if 0 <= u < W and 0 <= int(v) < H:
                samples.append(lab[int(v), u])
    if len(samples) < 20:
        return [], []
    samples = np.array(samples)
    ref = np.median(samples, axis=0)
    spread = np.median(np.linalg.norm(samples - ref, axis=1))
    thresh = max(EDGE_COLOR_MIN_DISTANCE, 3.5 * spread)
    left, right = [], []
    for v in np.linspace(vf + 0.04 * (vn - vf), vn - 0.04 * (vn - vf), 90):
        row = int(round(v))
        if not 0 <= row < H:
            continue
        diff = np.linalg.norm(lab[row] - ref, axis=1)
        chroma = np.hypot(lab[row, :, 1], lab[row, :, 2])
        marking = (lab[row, :, 0] > ref[0] + 15) & (chroma < 15)   # white paint: walk through it
        outside = (diff > thresh) & ~marking
        run = int(max(4, 0.4 * stump_w(v)))
        for step, store in ((-1, left), (1, right)):
            u = int(round(center_u(v) + step * 1.5 * stump_w(v)))
            count = 0
            while 0 <= u < W:
                count = count + 1 if outside[u] else 0
                if count >= run:
                    store.append((float(u - step * (run - 1)) - 0.5 * step, float(row)))
                    break
                u += step
    return left, right


def find_crease_line(img: np.ndarray, wicket: WicketBox, left: Line, right: Line,
                     scale: float) -> Optional[Line]:
    """White line running across the pitch through the wicket base (the bowling crease).
    Returns v = m*u + c, or None. A line further than a small tolerance from the stump base
    (e.g. the popping crease) is NOT accepted."""
    H, W = img.shape[:2]
    uc, base = wicket.center
    uL, uR = left[0] * base + left[1], right[0] * base + right[1]
    width = uR - uL
    if width <= 10:
        return None
    tol = max(0.10 * wicket.height, 3.5 * scale)
    pad = int(tol + math.tan(math.radians(CREASE_MAX_ANGLE_DEG)) * width / 2) + 2
    y0, y1 = max(0, int(base) - pad), min(H, int(base) + pad)
    x0, x1 = max(0, int(uL - 0.05 * width)), min(W, int(uR + 0.05 * width))
    if y1 - y0 < 5 or x1 - x0 < 10:
        return None
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    k = max(5, int(0.12 * wicket.height) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    mask = (tophat > 25).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=max(15, int(0.08 * width)),
                           minLineLength=max(10, int(0.15 * width)), maxLineGap=max(4, int(0.04 * width)))
    if segs is None:
        return None
    good = []
    for sx1, sy1, sx2, sy2 in np.asarray(segs).reshape(-1, 4):
        if sx2 == sx1:
            continue
        m = (sy2 - sy1) / (sx2 - sx1)
        if abs(math.degrees(math.atan(m))) > CREASE_MAX_ANGLE_DEG:
            continue
        v_at_c = y0 + sy1 + m * (uc - x0 - sx1)
        if abs(v_at_c - base) <= tol:
            good.append((abs(v_at_c - base), m, v_at_c - m * uc, math.hypot(sx2 - sx1, sy2 - sy1)))
    if not good:
        return None
    longest = max(g[3] for g in good)
    _, m, c, _ = min((g for g in good if g[3] >= 0.4 * longest), key=lambda g: g[0])
    ys, xs = np.nonzero(mask)
    xs, ys = xs + x0, ys + y0
    # refit on the pixels of THIS line only: the band stays narrower than the gap to a parallel crease
    for band in (max(2.0, min(5.0 * scale, 0.6 * tol)), max(1.4, min(3.0 * scale, 0.4 * tol))):
        near_line = np.abs(ys - (m * xs + c)) <= band
        if near_line.sum() < 10:
            return None
        fit = ransac_line(xs[near_line], ys[near_line], max(1.0, 1.5 * scale))
        if fit is None:
            return None
        m, c = fit[0]
    near_line = np.abs(ys - (m * xs + c)) <= max(1.4, min(3.0 * scale, 0.4 * tol))
    covered = len(np.unique(xs[near_line])) / width
    if covered < 0.35 or abs(m * uc + c - base) > tol:
        return None
    return float(m), float(c)


def _corners_from_edges(img, left_pts, right_pts, wk: WicketDetection, scale: float,
                        out: LandmarkSet) -> LandmarkSet:
    if not _fit_side_lines(left_pts, right_pts, wk.near, wk.far, scale, out):
        return out
    for end, box in (("near", wk.near), ("far", wk.far)):
        crease = find_crease_line(img, box, out.lines["left"], out.lines["right"], scale)
        if crease is None:
            out.reason = (f"{end} bowling crease not found through the wicket base, so the {end} pitch "
                          "corners cannot be located (they are not assumed)")
            return out
        out.lines[f"{end}_crease"] = crease
        for side in ("left", "right"):
            p = intersect_side_and_crease(out.lines[side], crease)
            if p is None or not (-0.05 * img.shape[1] <= p[0] <= 1.05 * img.shape[1]
                                 and -0.05 * img.shape[0] <= p[1] <= 1.05 * img.shape[0]):
                out.reason = f"{end} {side} corner falls outside the image"
                return out
            name = f"{end}_{side}_corner"
            out.points[name] = p
            out.world[name] = WORLD_LANDMARKS[name]
    out.notes.append("assumption checked above: detected side edges are the lateral pitch boundaries")
    return out


def landmarks_from_color(img: np.ndarray, wk: WicketDetection) -> LandmarkSet:
    out = LandmarkSet("image_processing(colour edges + bowling creases)")
    scale = resolution_scale(img.shape[1], img.shape[0])
    (un, vn), (uf, vf) = wk.near.center, wk.far.center
    if abs(un - uf) > (vn - vf):
        out.reason = "colour-edge method requires a roughly end-on camera view"
        return out
    left, right = find_edge_points_by_color(img, wk.near, wk.far, scale)
    return _corners_from_edges(img, left, right, wk, scale, out)


def landmarks_from_pitch_model(img: np.ndarray, model, wk: WicketDetection) -> List[LandmarkSet]:
    """Use only outputs whose meaning is explicitly configured (keypoint names, class names, area class)."""
    results: List[LandmarkSet] = []
    try:
        r = model.predict(img, conf=PITCH_CONF, imgsz=PITCH_IMGSZ, verbose=False)[0]
    except Exception as exc:  # a broken model must not crash calibration
        return [LandmarkSet("pitch_model", reason=f"pitch model failed: {exc}")]
    names = getattr(model, "names", {}) or {}

    kp = getattr(r, "keypoints", None)
    if kp is not None and PITCH_KEYPOINT_NAMES and getattr(kp, "xy", None) is not None and len(kp.xy):
        out = LandmarkSet("pitch_model_keypoints")
        pts = _np(kp.xy)[0]
        for name, (u, v) in zip(PITCH_KEYPOINT_NAMES, pts):
            if name in WORLD_LANDMARKS and name not in WICKET_NAMES and (u > 0 or v > 0):
                out.points[name] = (float(u), float(v))
                out.world[name] = WORLD_LANDMARKS[name]
        if out.points:
            results.append(out)

    boxes = getattr(r, "boxes", None)
    if boxes is not None and len(boxes):
        out = LandmarkSet("pitch_model_classes")
        xyxy, conf, cls = _np(boxes.xyxy), _np(boxes.conf), _np(boxes.cls)
        for i in np.argsort(-conf):
            label = str(names[int(cls[i])]).lower() if names else ""
            name = PITCH_CLASS_LANDMARKS.get(label)
            if name in WORLD_LANDMARKS and name not in out.points:
                out.points[name] = (float(xyxy[i][0] + xyxy[i][2]) / 2, float(xyxy[i][1] + xyxy[i][3]) / 2)
                out.world[name] = WORLD_LANDMARKS[name]
        if out.points:
            results.append(out)

    masks = getattr(r, "masks", None)
    if masks is not None and getattr(masks, "xy", None) is not None and boxes is not None:
        cls, conf = _np(boxes.cls), _np(boxes.conf)
        ids = [i for i in range(len(cls))
               if PITCH_AREA_CLASS_KEYWORD in str(names[int(cls[i])]).lower()]
        if ids:
            i = max(ids, key=lambda k: conf[k])
            area = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(area, [np.asarray(masks.xy[i], np.int32)], 1)
            out = LandmarkSet("pitch_model_mask(edges + bowling creases)")
            left, right = [], []
            vf, vn = wk.far.base, wk.near.base
            for v in np.linspace(vf + 0.04 * (vn - vf), vn - 0.04 * (vn - vf), 90):
                if not 0 <= int(v) < area.shape[0]:
                    continue
                cols = np.nonzero(area[int(v)])[0]
                if len(cols) and cols[0] > 0:
                    left.append((float(cols[0]) - 0.5, float(int(v))))
                if len(cols) and cols[-1] < area.shape[1] - 1:
                    right.append((float(cols[-1]) + 0.5, float(int(v))))
            results.append(_corners_from_edges(img, left, right, wk,
                                               resolution_scale(img.shape[1], img.shape[0]), out))
    if not results:
        results.append(LandmarkSet("pitch_model", reason="pitch model produced no output with a configured meaning"))
    return results


def landmarks_from_file(path: str, width: int, height: int) -> LandmarkSet:
    """Surveyed ground points supplied explicitly by the user:
    {"image_size": [W, H], "points": {"near_left_corner": [u, v], ...},
     "extra": [{"name": "...", "pixel": [u, v], "world": [X, Z]}]}"""
    out = LandmarkSet("user_supplied_file")
    try:
        with open(path) as fh:
            data = json.load(fh)
        cw, ch = data["image_size"]
        sx, sy = width / cw, height / ch
        if abs(sx - sy) / max(sx, sy) > 0.01:
            raise ValueError("landmark file image_size has a different aspect ratio from the video")
        for name, px in data.get("points", {}).items():
            if name in WICKET_NAMES:
                out.notes.append(f"{name} in file ignored: wickets come from the stump detector")
                continue
            if name not in WORLD_LANDMARKS:
                raise ValueError(f"unknown landmark name '{name}'")
            out.points[name] = (float(px[0]) * sx, float(px[1]) * sy)
            out.world[name] = WORLD_LANDMARKS[name]
        for item in data.get("extra", []):
            out.points[item["name"]] = (float(item["pixel"][0]) * sx, float(item["pixel"][1]) * sy)
            out.world[item["name"]] = (float(item["world"][0]), float(item["world"][1]))
        if not out.points:
            raise ValueError("file contains no landmarks")
    except Exception as exc:
        out.reason = f"could not use landmark file: {exc}"
    return out


# ============================================================================
# Calibration
# ============================================================================
@dataclass
class Calibration:
    status: str = "invalid"                      # "valid" | "ground_only" | "invalid"
    image_size: Tuple[int, int] = (0, 0)
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    wickets: Optional[WicketDetection] = None
    landmarks: List[Dict[str, Any]] = field(default_factory=list)
    landmark_set: Optional[LandmarkSet] = None
    attempts: List[Dict[str, str]] = field(default_factory=list)
    homography: Optional[Homography] = None
    camera: Optional[CameraModel] = None
    checks: Dict[str, Any] = field(default_factory=dict)
    reprojection_rms_px: Optional[float] = None
    inlier_count: int = 0
    confidence: float = 0.0
    background: Optional[np.ndarray] = None

    @property
    def code(self) -> str:
        """VALID_CALIBRATION only when the geometry can support a 3-D speed."""
        return VALID_CALIBRATION if self.status == "valid" and self.camera is not None else INVALID_CALIBRATION

    @property
    def failure_reasons(self) -> List[str]:
        if self.code == VALID_CALIBRATION:
            return []
        return (self.reasons or [w for w in self.warnings if w.startswith("3-D unavailable")]
                or ["no validated camera model"])

    def to_dict(self) -> Dict[str, Any]:
        wk, cam = self.wickets, self.camera
        ls = self.landmark_set
        d: Dict[str, Any] = dict(
            status=self.code, level=self.status, failure_reasons=self.failure_reasons,
            ground_homography_valid=self.homography is not None,
            intrinsics_status=cam.intrinsics_status if cam else "unavailable",
            image_size=list(self.image_size), reasons=self.reasons,
            warnings=self.warnings, confidence=self.confidence, attempts=self.attempts,
            near_wicket_center_px=list(wk.near.center) if wk and wk.ok else None,
            far_wicket_center_px=list(wk.far.center) if wk and wk.ok else None,
            wicket_frames_used=wk.frames_used if wk else 0,
            wicket_spread_px=wk.spread_px if wk else None,
            longitudinal_line=None,
            landmark_source=ls.source if ls else None,
            landmark_notes=ls.notes if ls else [],
            pitch_corners_px={p["name"]: p["pixel"] for p in self.landmarks if "corner" in p["name"]},
            landmarks=self.landmarks, rejected_edge_points=len(ls.edge_rejected) if ls else 0,
            homography_world_to_image=self.homography.H_w2i if self.homography else None,
            homography_image_to_world=self.homography.H_i2w if self.homography else None,
            reprojection_rms_px=self.reprojection_rms_px, ransac_inliers=self.inlier_count,
            checks=self.checks, intrinsics=None, pose=None)
        if wk and wk.ok:
            n, f = np.array(wk.near.center), np.array(wk.far.center)
            a, b, c = np.cross([*n, 1.0], [*f, 1.0])
            k = math.hypot(a, b) + 1e-12
            d["longitudinal_line"] = dict(near_px=n, far_px=f, length_m=PITCH_LENGTH_M,
                                          line_abc=[a / k, b / k, c / k])
        if cam:
            d["intrinsics"] = dict(fx=cam.K[0, 0], fy=cam.K[1, 1], cx=cam.K[0, 2], cy=cam.K[1, 2],
                                   camera_matrix=cam.K, dist_coeffs=cam.dist, source=cam.source,
                                   status=cam.intrinsics_status, provenance=cam.provenance,
                                   focal_rel_std=cam.focal_rel_std)
            d["pose"] = dict(rotation_solver_to_camera=cam.R, translation=cam.t,
                             camera_center_world_m=cam.center,
                             solver_frame="X right, Y down, Z along pitch")
        return d


def recovered_dimensions(hom: Homography, landmarks: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Known pitch distances re-measured through the fitted homography (inlier landmarks only).
    These points took part in the fit, so this is a consistency check, not an independent one."""
    ground = {p["name"]: hom.image_to_ground(*p["pixel"]) for p in landmarks if p["inlier"]}
    pairs = dict(near_width=("near_left_corner", "near_right_corner", PITCH_WIDTH_M),
                 far_width=("far_left_corner", "far_right_corner", PITCH_WIDTH_M),
                 left_length=("near_left_corner", "far_left_corner", PITCH_LENGTH_M),
                 right_length=("near_right_corner", "far_right_corner", PITCH_LENGTH_M),
                 wicket_distance=("near_wicket", "far_wicket", PITCH_LENGTH_M))
    out = {}
    for key, (a, b, truth) in pairs.items():
        if ground.get(a) and ground.get(b):
            got = calculate_distance(ground[a], ground[b])
            out[key] = dict(measured_m=got, expected_m=truth, error_m=got - truth)
    return out


def calibrate_from_landmarks(width: int, height: int, wk: WicketDetection, lms: LandmarkSet,
                             intrinsics: Optional[Tuple[np.ndarray, np.ndarray, float]] = None) -> Calibration:
    """Homography + validation + camera model from detected wickets and additional ground landmarks."""
    cal = Calibration(image_size=(width, height), wickets=wk, landmark_set=lms)
    scale = resolution_scale(width, height)
    if not wk.ok:
        cal.reasons.append(wk.reason or "wickets not detected")
        return cal
    if not (wk.near.base > wk.far.base and wk.near.height > wk.far.height):
        cal.reasons.append("near/far wicket identification is inconsistent")
        return cal
    if calculate_distance(wk.near.center, wk.far.center) < 40 * scale:
        cal.reasons.append("longitudinal wicket line is too short to be reliable")
        return cal
    if not lms.ok:
        cal.reasons.append(lms.reason or "no additional ground landmarks: one longitudinal line cannot "
                                         "define a metric homography")
        return cal
    off_axis = [n for n, (x, _) in lms.world.items() if abs(x) > 0.25]
    if len(off_axis) < 2:
        cal.reasons.append("need at least 2 ground landmarks off the longitudinal wicket line "
                           f"(got {len(off_axis)})")
        return cal

    names = list(WICKET_NAMES) + list(lms.points)
    img = np.array([wk.near.center, wk.far.center] + [lms.points[n] for n in lms.points], float)
    world = np.array([WORLD_LANDMARKS["near_wicket"], WORLD_LANDMARKS["far_wicket"]]
                     + [lms.world[n] for n in lms.points], float)
    K = dist = None
    if intrinsics is not None:
        K, dist = intrinsics[0], intrinsics[1]
    try:
        hom, mask, err = solve_homography(img, world, RANSAC_REPROJ_PX * scale, K, dist)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        cal.reasons.append(f"homography failed: {exc}")
        return cal
    cal.landmarks = [dict(name=n, pixel=[float(img[i, 0]), float(img[i, 1])], world_xz=world[i].tolist(),
                          source="stump_model" if n in WICKET_NAMES else lms.source,
                          inlier=bool(mask[i]), reprojection_error_px=float(err[i]))
                     for i, n in enumerate(names)]
    cal.inlier_count = int(mask.sum())
    cal.reprojection_rms_px = float(np.sqrt(np.mean(err[mask] ** 2)))
    cond = hom.condition_number(world[mask], img[mask])
    finite = bool(np.all(np.isfinite(hom.H_w2i)) and np.all(np.isfinite(hom.H_i2w)))
    identity = hom.H_w2i @ hom.H_i2w
    inverse_error = float(np.max(np.abs(identity / identity[2, 2] - np.eye(3)))) if finite else float("inf")
    cal.checks.update(homography_condition=cond, n_points=len(names), n_correspondences=len(names),
                      inlier_ratio=cal.inlier_count / len(names), redundancy=cal.inlier_count - 4,
                      matrix_finite=finite, inverse_consistency_error=inverse_error,
                      recovered_dimensions=recovered_dimensions(hom, cal.landmarks))
    problems = []
    if not finite or inverse_error > 1e-6:
        problems.append("homography matrix is not finite / invertible to working precision")
    for key, dim in cal.checks["recovered_dimensions"].items():
        tol = PITCH_WIDTH_TOL_M if "width" in key else WICKET_DISTANCE_TOL_M
        if abs(dim["error_m"]) > tol:
            problems.append(f"recovered {key.replace('_', ' ')} is {dim['measured_m']:.2f} m "
                            f"(expected {dim['expected_m']} m)")
    if not np.isfinite(cond) or cond > MAX_HOMOGRAPHY_CONDITION:
        problems.append(f"homography is numerically unstable (condition {cond:.2g})")
    if cal.inlier_count < max(4, math.ceil(MIN_INLIER_FRAC * len(names))):
        problems.append(f"too few RANSAC inliers ({cal.inlier_count}/{len(names)})")
    if not (mask[0] and mask[1]):
        problems.append("a wicket centre is inconsistent with the pitch landmarks (RANSAC outlier)")
    if cal.reprojection_rms_px > MAX_REPROJ_RMS_PX * scale:
        problems.append(f"reprojection error {cal.reprojection_rms_px:.2f} px is too high")

    # 20.12 m check, independent of the wickets whenever the other landmarks allow it
    check_hom, independent = hom, False
    try:
        h2, m2, e2 = solve_homography(img[2:], world[2:], RANSAC_REPROJ_PX * scale, K, dist)
        check_hom, independent = h2, True
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        pass
    gn, gf = check_hom.image_to_ground(*img[0]), check_hom.image_to_ground(*img[1])
    if gn is None or gf is None:
        problems.append("a wicket centre maps to an invalid ground position")
    else:
        sep = calculate_distance(gn, gf)
        cal.checks.update(wicket_check_independent=independent, mapped_near_wicket_xz=list(gn),
                          mapped_far_wicket_xz=list(gf), mapped_wicket_distance_m=sep)
        if max(abs(gn[0]), abs(gf[0])) > WICKET_AXIS_X_TOL_M:
            problems.append(f"wicket centres map {max(abs(gn[0]), abs(gf[0])):.2f} m off the pitch axis")
        if abs(sep - PITCH_LENGTH_M) > WICKET_DISTANCE_TOL_M:
            problems.append(f"mapped wicket distance {sep:.2f} m differs from {PITCH_LENGTH_M} m")
        if not independent:
            cal.warnings.append("20.12 m check is not independent (wickets were needed to fit the homography)")
    # pitch width: the near stump set (0.2286 m) must come out the right size under these landmarks
    left = check_hom.image_to_ground(wk.near.x1, wk.near.base)
    right = check_hom.image_to_ground(wk.near.x2, wk.near.base)
    if left is None or right is None or calculate_distance(left, right) <= 0:
        problems.append("pitch width could not be checked at the near wicket")
    else:
        implied = PITCH_WIDTH_M * WICKET_WIDTH_M / calculate_distance(left, right)
        cal.checks["implied_pitch_width_m"] = implied
        if not PITCH_WIDTH_CHECK_RANGE_M[0] <= implied <= PITCH_WIDTH_CHECK_RANGE_M[1]:
            problems.append(f"landmarks imply a pitch about {implied:.2f} m wide (stump-set width check), "
                            f"not {PITCH_WIDTH_M} m")
    if cal.inlier_count <= 4:
        cal.warnings.append("only 4 inliers: reprojection error is uninformative (no redundancy)")
    if problems:
        cal.reasons += problems
        return cal
    cal.homography = hom
    cal.status = "ground_only"

    # ---- camera model --------------------------------------------------------
    img_in, world_in = img[mask], world[mask]
    camera = None
    if intrinsics is not None:
        pose = estimate_pose(world_in, img_in, K, dist)
        if pose is None:
            cal.warnings.append("3-D unavailable: camera pose could not be solved with the supplied intrinsics")
        else:
            info = intrinsics[3] if len(intrinsics) > 3 else {}
            camera = CameraModel(K, dist, pose[0], pose[1], "calibrated_file", intrinsics[2],
                                 dict(info.get("provenance", {})))
            cal.warnings += info.get("warnings", [])
            cal.checks["pose_reprojection_rms_px"] = pose[2]
    elif not ALLOW_ESTIMATED_INTRINSICS:
        cal.warnings.append("3-D unavailable: camera intrinsics are unavailable (no intrinsics file; estimation "
                            "is off). Calibrate with --calibrate-camera, or opt in with "
                            "--allow-estimated-intrinsics for a low-confidence result")
    else:
        # stump-derived points are deliberately excluded from the focal-length estimate
        sel = np.array([m and n not in WICKET_NAMES for n, m in zip(names, mask)])
        f, rel, why = estimate_focal_from_ground(world[sel], img[sel], width, height)
        cal.checks["focal_estimation"] = why
        if f is None:
            cal.warnings.append(f"3-D unavailable: {why}")
        else:
            K_est = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
            pose = estimate_pose(world_in, img_in, K_est, np.zeros(5))
            if pose is None:
                cal.warnings.append("3-D unavailable: camera pose could not be solved")
            else:
                camera = CameraModel(K_est, np.zeros(5), pose[0], pose[1], "estimated_from_ground_plane", rel,
                                     dict(fx="estimated from ground landmarks", fy="ASSUMED equal to fx",
                                          cx="ASSUMED image centre", cy="ASSUMED image centre",
                                          distortion="ASSUMED zero (not measured, not corrected)"))
                cal.checks["pose_reprojection_rms_px"] = pose[2]
                cal.warnings.append("camera intrinsics are ESTIMATED (principal point at centre, no lens "
                                    "distortion). Supply CAMERA_INTRINSICS_PATH for trustworthy 3-D.")
    if camera is not None:
        c = camera.center
        near_dist = float(np.linalg.norm(c))
        cal.checks.update(camera_height_m=float(c[1]), camera_to_near_wicket_m=near_dist)
        bad = []
        if cal.checks["pose_reprojection_rms_px"] > MAX_REPROJ_RMS_PX * scale:
            bad.append(f"pose reprojection error {cal.checks['pose_reprojection_rms_px']:.2f} px")
        if not CAMERA_HEIGHT_RANGE_M[0] <= c[1] <= CAMERA_HEIGHT_RANGE_M[1]:
            bad.append(f"camera height {c[1]:.2f} m is implausible")
        if not CAMERA_NEAR_DISTANCE_RANGE_M[0] <= near_dist <= CAMERA_NEAR_DISTANCE_RANGE_M[1]:
            bad.append(f"camera distance {near_dist:.1f} m is implausible")
        if c[2] >= PITCH_LENGTH_M / 2:
            bad.append("camera is not on the near-wicket half of the pitch")
        if bad:
            cal.warnings.append("3-D unavailable: " + "; ".join(bad))
        else:
            cal.camera, cal.status = camera, "valid"

    score = 1.0 - 0.5 * min(cal.reprojection_rms_px / (MAX_REPROJ_RMS_PX * scale), 1.0)
    score *= 1.0 if cal.inlier_count >= 6 else 0.85 if cal.inlier_count == 5 else 0.7
    score *= 1.0 if independent else 0.85
    if cal.camera is None:
        score *= 0.5
    elif cal.camera.source != "calibrated_file":
        score *= 0.7 * max(0.5, 1 - cal.camera.focal_rel_std / (2 * FOCAL_MAX_REL_STD))
    cal.confidence = float(score)
    return cal


# ============================================================================
# Crease-based calibration  (white bowling + popping creases, wicket bases, stump-set widths)
#
# For scenes where the pitch EDGES cannot be used (nets, mown strips without an edge, a person in
# the way, a lane that is not 3.05 m wide).  Nothing here assumes a pitch width, uses a stump
# height, or needs anything to be clicked.  Every constraint is a measured ground-plane quantity:
#
#   * bowling crease  : image line  <->  world line Z = 0           (white paint, through the stump bases)
#   * popping crease  : image line  <->  world line Z = 1.22 m      (white paint, 4 ft in front)
#   * far wicket base : image row   <->  world point (0, 20.12)     (stump detector)
#   * stump-set base widths (near + far): 0.2286 m on the ground    (stump detector, GROUND extent only)
#
# These are solved TOGETHER for the camera pose (and the focal length when no intrinsics are
# supplied) by robust least squares.  The ground homography is then derived from that pose, so it
# is consistent with the intrinsics by construction.  A single line never defines the geometry.
# ============================================================================
@dataclass
class CreaseLine:
    m: float                         # image line v = m*u + c (raw pixels)
    c: float
    pts: np.ndarray                  # (N, 2) ridge pixels that support the line
    rms: float                       # perpendicular rms of the supporting pixels (px)
    span: Tuple[float, float]        # u range covered
    coverage: float                  # fraction of columns inside the span that carry paint

    def v_at(self, u: float) -> float:
        return self.m * u + self.c

    @property
    def u_mid(self) -> float:
        return float(np.mean(self.pts[:, 0]))

    def refit(self, pts: np.ndarray) -> "CreaseLine":
        m, c = np.polyfit(pts[:, 0], pts[:, 1], 1)
        res = (pts[:, 1] - (m * pts[:, 0] + c)) / math.sqrt(1 + m * m)
        cols = np.unique(np.round(pts[:, 0]).astype(int))
        span = (float(cols.min()), float(cols.max()))
        return CreaseLine(float(m), float(c), pts, float(np.sqrt(np.mean(res ** 2))), span,
                          len(cols) / max(1.0, span[1] - span[0] + 1.0))


@dataclass
class CreaseDetection:
    bowling: Optional[CreaseLine] = None
    popping: List[CreaseLine] = field(default_factory=list)       # candidates, best first
    all_lines: List[CreaseLine] = field(default_factory=list)
    reason: str = ""
    ridge_threshold: float = 0.0
    band: Tuple[int, int] = (0, 0)


def paint_ridge_map(img: np.ndarray, row0: int, row1: int, sw: float) -> np.ndarray:
    """Ridge strength of thin BRIGHT, UNSATURATED lines (white paint). The minimum colour channel
    removes sand and grass (one channel is always low), and a long horizontal blur averages away
    speckle while keeping near-horizontal lines."""
    roi = img[row0:row1]
    minc = (roi.min(axis=2) if roi.ndim == 3 else roi).astype(np.float32)
    blur = int(np.clip(round(CREASE_BLUR_SET_FRAC * sw), 21, 81)) | 1
    sm = cv2.blur(minc, (blur, 1))
    long_side = max(img.shape[:2])
    offsets = sorted({int(np.clip(round(f * sw), 2, 40)) for f in (0.045, 0.065, 0.10)}
                     | {int(np.clip(round(f * long_side), 2, 40)) for f in (0.0025, 0.0037, 0.006)})
    n = sm.shape[0]
    ridge = np.zeros_like(sm)
    for d in offsets:
        if n > 2 * d + 4:
            r = np.zeros_like(sm)
            r[d:n - d] = sm[d:n - d] - 0.5 * (sm[:n - 2 * d] + sm[2 * d:])
            ridge = np.maximum(ridge, r)
    return ridge


def ransac_lines(pts: np.ndarray, thr: float, min_dx: float, max_slope: float, max_lines: int,
                 seed: int = 7) -> List[Tuple[float, float, np.ndarray]]:
    """Successive RANSAC fits of v = m*u + c to ridge pixels, strongest first."""
    rng = np.random.default_rng(seed)
    rem, found = pts, []
    for _ in range(max_lines):
        if len(rem) < 40:
            break
        sub = rem if len(rem) <= 8000 else rem[rng.choice(len(rem), 8000, replace=False)]
        best, best_n = None, 0
        for _ in range(1500):
            i, j = rng.integers(0, len(sub), 2)
            dx = sub[j, 0] - sub[i, 0]
            if abs(dx) < min_dx:
                continue
            m = (sub[j, 1] - sub[i, 1]) / dx
            if abs(m) > max_slope:
                continue
            c = sub[i, 1] - m * sub[i, 0]
            n = int(np.count_nonzero(np.abs(sub[:, 1] - (m * sub[:, 0] + c)) <= thr * math.sqrt(1 + m * m)))
            if n > best_n:
                best_n, best = n, (m, c)
        if best is None:
            break
        m, c = best
        near = np.zeros(len(rem), bool)
        for _ in range(4):
            near = np.abs(rem[:, 1] - (m * rem[:, 0] + c)) <= thr * math.sqrt(1 + m * m)
            if near.sum() < 10:
                break
            m, c = np.polyfit(rem[near, 0], rem[near, 1], 1)
        near = np.abs(rem[:, 1] - (m * rem[:, 0] + c)) <= thr * math.sqrt(1 + m * m)
        if near.sum() < 10:
            break
        found.append((float(m), float(c), rem[near].copy()))
        band = np.abs(rem[:, 1] - (m * rem[:, 0] + c)) <= (2.5 * thr + 3.0) * math.sqrt(1 + m * m)
        rem = rem[~band]
    return found


def detect_creases(img: np.ndarray, near: WicketBox, far: WicketBox, scale: float) -> CreaseDetection:
    """Find the bowling crease (through the near stump base) and candidate popping creases (parallel,
    further along the pitch). Uses no pitch edges and no pitch width."""
    out = CreaseDetection()
    H, W = img.shape[:2]
    sw = near.width
    if sw < 12 * scale:
        out.reason = f"near stump set is only {sw:.0f} px wide: too small to locate the creases"
        return out
    row0 = int(max(0, far.base + 4 * scale, near.base - 6.5 * sw))
    row1 = int(min(H, near.base + 1.2 * sw))
    out.band = (row0, row1)
    if row1 - row0 < 20:
        out.reason = "no image rows available around the near wicket for crease detection"
        return out
    ridge = paint_ridge_map(img, row0, row1, sw)
    thr_r = float(np.clip(CREASE_RIDGE_FRAC * np.percentile(ridge, 99.9), 14.0, 40.0))
    out.ridge_threshold = thr_r
    keep = np.zeros(ridge.shape, bool)
    keep[1:-1] = (ridge[1:-1] >= ridge[:-2]) & (ridge[1:-1] > ridge[2:]) & (ridge[1:-1] > thr_r)
    ys, xs = np.nonzero(keep)
    if len(xs) < 200:
        out.reason = "no white paint lines found near the near wicket"
        return out
    pts = np.c_[xs, ys + row0].astype(float)
    thr = max(2.0, 1.5 * scale)
    lines = []
    for m, c, inl in ransac_lines(pts, thr, 2.0 * sw, CREASE_MAX_SLOPE, 6):
        ln = CreaseLine(m, c, inl, 0.0, (0, 0), 0.0).refit(inl)
        if ln.span[1] - ln.span[0] >= CREASE_MIN_SPAN_SETS * sw and ln.coverage >= CREASE_MIN_COVERAGE:
            lines.append(ln)
    out.all_lines = lines
    uc = near.center[0]
    tol = max(0.25 * sw, 4 * scale)
    bowl = [ln for ln in lines if abs(ln.v_at(uc) - near.base) <= tol]
    if not bowl:
        out.reason = ("bowling crease not found: no long near-horizontal white line passes through the "
                      "base of the near wicket")
        return out
    out.bowling = max(bowl, key=lambda ln: len(ln.pts))
    cands = []
    for ln in lines:
        if ln is out.bowling:
            continue
        dv = out.bowling.v_at(uc) - ln.v_at(uc)                       # popping crease is further along the pitch
        if not 0.12 * sw <= dv <= 6.5 * sw:
            continue
        den = out.bowling.m - ln.m
        if abs(den) > 1e-9 and -W <= (ln.c - out.bowling.c) / den <= 2 * W:
            continue                                                  # lines cross inside the picture: not parallel
        cands.append(ln)
    out.popping = sorted(cands, key=lambda ln: -len(ln.pts))[:CREASE_MAX_CANDIDATES]
    if not out.popping:
        out.reason = ("bowling crease found, but no second white line parallel to it (the popping crease): "
                      "one line cannot define a metric homography")
    return out


# ---------------------------------------------------------------------------
# Pose (and focal length) from ground features
# ---------------------------------------------------------------------------
def levenberg_marquardt(fun: Callable[[np.ndarray], np.ndarray], p0: np.ndarray, max_iter: int = 60,
                        steps: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, np.ndarray]:
    """Small dense LM with a central-difference Jacobian. Returns (p, cost = sum r^2, J)."""
    p = np.asarray(p0, float).copy()
    steps = np.full(len(p), 1e-6) if steps is None else steps
    r = fun(p)
    cost = float(r @ r)
    lam = 1e-3

    def jac(q):
        cols = []
        for k in range(len(q)):
            d = np.zeros(len(q))
            d[k] = steps[k]
            cols.append((fun(q + d) - fun(q - d)) / (2 * steps[k]))
        return np.array(cols).T
    J = jac(p)
    for _ in range(max_iter):
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(12):
            try:
                dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            r2 = fun(p + dp)
            c2 = float(r2 @ r2)
            if np.isfinite(c2) and c2 < cost:
                small = np.linalg.norm(dp) < 1e-10 * (np.linalg.norm(p) + 1e-9) or cost - c2 < 1e-12 * cost
                p, r, cost, lam, improved = p + dp, r2, c2, max(lam / 3, 1e-10), True
                break
            lam *= 4
        if not improved:
            break
        J = jac(p)
        if small:
            break
    return p, cost, J


class GroundPoseProblem:
    """Camera pose (+ optional focal length) from ground features, in the solver frame
    (X right, Y down, Z along the pitch, origin at the near wicket base). Square pixels and the
    principal point at the image centre are ASSUMED when the focal length is estimated."""

    def __init__(self, feats: Dict[str, Any], cx: float, cy: float, f_fixed: Optional[float] = None):
        self.feats, self.cx, self.cy, self.f_fixed = feats, cx, cy, f_fixed
        self.n_params = 6 if f_fixed else 7

    def unpack(self, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        return p[:3], p[3:6], (self.f_fixed if self.f_fixed else math.exp(p[6]))

    def _project(self, p: np.ndarray, world: np.ndarray) -> np.ndarray:
        rvec, t, f = self.unpack(p)
        R, _ = cv2.Rodrigues(np.asarray(rvec, float))
        pc = world @ R.T + t
        z = np.where(pc[:, 2] > 0.05, pc[:, 2], np.nan)
        return np.c_[f * pc[:, 0] / z + self.cx, f * pc[:, 1] / z + self.cy]

    def terms(self, p: np.ndarray) -> List[Tuple[str, float, float, str]]:
        """(name, residual, sigma, unit) with unit 'px' or 'rad'."""
        F = self.feats
        A, Zf, zc = WICKET_WIDTH_M / 2, PITCH_LENGTH_M, POPPING_CREASE_Z_M
        out = []
        px = self._project(p, np.array([[-A, 0, 0], [A, 0, 0], [-A, 0, Zf], [A, 0, Zf], [0, 0, Zf]], float))
        meas = list(F["near_u"]) + list(F["far_u"])
        for k, name in enumerate(("near stump set left edge", "near stump set right edge",
                                  "far stump set left edge", "far stump set right edge")):
            out.append((name, px[k, 0] - meas[k], F["s_u"], "px"))
        out.append(("far wicket base row", px[4, 1] - F["far_v"], F["s_v"], "px"))
        for L in F["lines"]:
            (u0, v0), (u1, v1) = self._project(p, np.array([[-1, 0, L["z"]], [1, 0, L["z"]]], float))
            m_mod = (v1 - v0) / (u1 - u0) if np.isfinite(u1 - u0) and abs(u1 - u0) > 1e-9 else np.nan
            v_mod = v0 + m_mod * (L["u_mid"] - u0)
            out.append((f"{L['name']} offset", v_mod - (L["m"] * L["u_mid"] + L["c"]), L["s_off"], "px"))
            out.append((f"{L['name']} direction", math.atan(m_mod) - math.atan(L["m"]) if np.isfinite(m_mod)
                        else np.nan, L["s_ang"], "rad"))
        return out

    def weighted(self, p: np.ndarray) -> np.ndarray:
        r = np.array([v / s for _, v, s, _ in self.terms(p)], float)
        return np.where(np.isfinite(r), r, 1e4)

    def initial_guesses(self, long_side: float) -> List[np.ndarray]:
        F = self.feats
        far_u, far_v = float(np.mean(F["far_u"])), F["far_v"]
        fs = [self.f_fixed] if self.f_fixed else [long_side * k for k in (0.6, 0.9, 1.3, 2.0, 3.5)]
        out = []
        for f in fs:
            for d0 in (2.5, 5.0, 10.0, 20.0):
                for h in (1.2, 2.5, 5.0):
                    pitch = math.atan2(h, d0 + PITCH_LENGTH_M) - math.atan((far_v - self.cy) / f)
                    for yaw in (math.atan((far_u - self.cx) / f), -math.atan((far_u - self.cx) / f)):
                        cp, sp, cyw, syw = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
                        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])      # camera pitched down
                        Ry = np.array([[cyw, 0, syw], [0, 1, 0], [-syw, 0, cyw]])
                        R = Rx @ Ry
                        t = -R @ np.array([0.0, -h, -d0])
                        p = np.r_[cv2.Rodrigues(R)[0].ravel(), t]
                        out.append(p if self.f_fixed else np.r_[p, math.log(f)])
        return out

    def solve(self, long_side: float, starts: int = 14
              ) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        """Multi-start LM. Returns [(cost, params, jacobian)] sorted by cost."""
        guesses = self.initial_guesses(long_side)
        scored = sorted(guesses, key=lambda g: float(self.weighted(g) @ self.weighted(g)))[:starts]
        steps = np.r_[np.full(3, 1e-6), np.full(3, 1e-6), [1e-6] if not self.f_fixed else []]
        sols = []
        for g in scored:
            try:
                p, cost, J = levenberg_marquardt(self.weighted, g, 80, steps)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(cost):
                sols.append((cost, p, J))
        return sorted(sols, key=lambda s: s[0])


def camera_from_params(problem: GroundPoseProblem, p: np.ndarray):
    rvec, t, f = problem.unpack(p)
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    return R, np.asarray(t, float), f, _FLIP_Y @ (-R.T @ t)


def _line_feature(name: str, z: float, ln: CreaseLine, K, dist, scale: float) -> Dict[str, Any]:
    pts = ln.pts
    if K is not None and dist is not None and np.any(dist):
        pts = undistort_pixels(pts, K, dist)          # creases are straight only in the undistorted image
        ln = ln.refit(pts)
    n_cols = len(np.unique(np.round(pts[:, 0]).astype(int)))
    n_eff = max(4.0, n_cols / 25.0)
    length = max(ln.span[1] - ln.span[0], 1.0)
    s_slope = ln.rms * math.sqrt(12.0) / (length * math.sqrt(n_eff))
    s_ang = math.hypot(s_slope, CREASE_SLOPE_MODEL_SIGMA)
    s_off = max(CREASE_OFFSET_SIGMA_PX * scale, ln.rms / math.sqrt(n_eff))
    return dict(name=name, z=z, m=ln.m, c=ln.c, u_mid=ln.u_mid, s_off=s_off, s_ang=s_ang, rms=ln.rms,
                span=ln.span, coverage=ln.coverage)


def build_ground_features(det_bowl: CreaseLine, det_pop: CreaseLine, wk: WicketDetection, K, dist,
                          scale: float) -> Dict[str, Any]:
    def ideal_u(u, v):
        if K is not None and dist is not None and np.any(dist):
            return float(undistort_pixels([(u, v)], K, dist)[0, 0])
        return float(u)
    near, far = wk.near, wk.far
    far_pt = (far.center[0], far.base)
    if K is not None and dist is not None and np.any(dist):
        far_pt = tuple(undistort_pixels([far_pt], K, dist)[0])
    s = WICKET_EDGE_SIGMA_PX * scale
    return dict(
        near_u=(ideal_u(near.x1, near.base), ideal_u(near.x2, near.base)),
        far_u=(ideal_u(far.x1, far.base), ideal_u(far.x2, far.base)),
        far_v=float(far_pt[1]), s_u=s, s_v=s,
        lines=[_line_feature("bowling crease", 0.0, det_bowl, K, dist, scale),
               _line_feature("popping crease", POPPING_CREASE_Z_M, det_pop, K, dist, scale)])


def perturb_features(F: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    G = dict(F)
    G["near_u"] = tuple(u + rng.normal(0, F["s_u"]) for u in F["near_u"])
    G["far_u"] = tuple(u + rng.normal(0, F["s_u"]) for u in F["far_u"])
    G["far_v"] = F["far_v"] + rng.normal(0, F["s_v"])
    lines = []
    for L in F["lines"]:                      # offset noise at the line centre, direction noise about it
        m2 = math.tan(math.atan(L["m"]) + rng.normal(0, L["s_ang"]))
        v_mid = L["m"] * L["u_mid"] + L["c"] + rng.normal(0, L["s_off"])
        z = L["z"] + (rng.normal(0, CREASE_SPACING_SIGMA_M) if L["z"] > 0 else 0.0)   # painted spacing
        lines.append(dict(L, m=m2, c=v_mid - m2 * L["u_mid"], z=z))
    G["lines"] = lines
    return G


def pose_uncertainty(problem: GroundPoseProblem, p: np.ndarray, J: np.ndarray, n: int, seed: int = 11
                     ) -> Dict[str, float]:
    """Monte-Carlo spread of the solution when every measurement is perturbed by its own sigma."""
    rng = np.random.default_rng(seed)
    steps = np.full(len(p), 1e-6)
    fs, hs, ds, fails = [], [], [], 0
    for _ in range(n):
        q = GroundPoseProblem(perturb_features(problem.feats, rng), problem.cx, problem.cy, problem.f_fixed)
        try:
            pq, _, _ = levenberg_marquardt(q.weighted, p, 60, steps)
        except (ValueError, np.linalg.LinAlgError):
            fails += 1
            continue
        _, _, f, C = camera_from_params(q, pq)
        if not (np.isfinite(f) and np.all(np.isfinite(C))):
            fails += 1
            continue
        fs.append(f)
        hs.append(C[1])
        ds.append(-C[2])
    out = dict(samples=len(fs), failed=fails)
    if len(fs) >= 5:
        lo, hi = np.percentile(fs, [16, 84])
        f0 = problem.unpack(p)[2]
        out.update(focal_rel_std=float((hi - lo) / 2 / f0),
                   height_std_m=float(np.std(hs)), behind_wicket_std_m=float(np.std(ds)))
    try:                                   # linearised covariance, a second opinion on the focal length
        cov = np.linalg.inv(J.T @ J)
        if problem.f_fixed is None:
            out["focal_rel_std_linear"] = float(math.sqrt(max(cov[6, 6], 0.0)))
    except np.linalg.LinAlgError:
        pass
    return out


def calibrate_from_creases(img: np.ndarray, width: int, height: int, wk: WicketDetection,
                           intrinsics: Optional[Tuple[np.ndarray, np.ndarray, float]] = None) -> Calibration:
    """Ground homography + camera model from the white creases and the wicket bases (see section
    header). With intrinsics the focal length is FIXED; without them it is estimated, and the 3-D
    result is only released when ALLOW_ESTIMATED_INTRINSICS is on."""
    ls = LandmarkSet("white creases + wicket bases (pose solved from explicit ground constraints)")
    cal = Calibration(image_size=(width, height), wickets=wk, landmark_set=ls)
    scale = resolution_scale(width, height)
    if not wk.ok:
        cal.reasons.append(wk.reason or "wickets not detected")
        return cal
    if not (wk.near.base > wk.far.base and wk.near.height > wk.far.height):
        cal.reasons.append("near/far wicket identification is inconsistent")
        return cal
    if calculate_distance(wk.near.center, wk.far.center) < 40 * scale:
        cal.reasons.append("longitudinal wicket line is too short to be reliable")
        return cal
    det = detect_creases(img, wk.near, wk.far, scale)
    cal.checks["crease_detection"] = dict(
        ridge_threshold=det.ridge_threshold, band_rows=list(det.band),
        lines=[dict(m=ln.m, c=ln.c, rms_px=ln.rms, span_px=list(ln.span), coverage=ln.coverage,
                    v_at_near_wicket_px=ln.v_at(wk.near.center[0])) for ln in det.all_lines])
    if det.reason:
        cal.reasons.append(det.reason)
        ls.reason = det.reason
        return cal
    K = dist = None
    f_fixed = None
    if intrinsics is not None:
        K, dist = intrinsics[0], intrinsics[1]
        f_fixed = float((K[0, 0] + K[1, 1]) / 2.0)
    cx, cy = (K[0, 2], K[1, 2]) if K is not None else (width / 2.0, height / 2.0)

    # every candidate popping crease is solved; the data decide, and an ambiguous choice is refused
    solved = []
    for pop in det.popping:
        feats = build_ground_features(det.bowling, pop, wk, K, dist, scale)
        prob = GroundPoseProblem(feats, cx, cy, f_fixed)
        sols = prob.solve(max(width, height))
        if not sols:
            continue
        cost, p, J = sols[0]
        rivals = [s for s in sols[1:] if s[0] <= CREASE_COST_AMBIGUITY * cost + 1.0]
        ambiguous = False
        for s in rivals:
            _, _, f_a, C_a = camera_from_params(prob, p)
            _, _, f_b, C_b = camera_from_params(prob, s[1])
            if abs(f_b / f_a - 1) > 0.10 or abs(C_b[2] / C_a[2] - 1) > 0.10 or abs(C_b[1] / C_a[1] - 1) > 0.15:
                ambiguous = True
        solved.append((cost, pop, prob, p, J, ambiguous))
    if not solved:
        cal.reasons.append("the creases and wicket bases could not be fitted by any camera pose")
        return cal
    solved.sort(key=lambda s: s[0])
    cost, pop, prob, p, J, ambiguous = solved[0]
    if len(solved) > 1 and solved[1][0] <= CREASE_COST_AMBIGUITY * cost + 1.0:
        a, b = camera_from_params(prob, p), camera_from_params(solved[1][2], solved[1][3])
        if abs(b[3][2] / a[3][2] - 1) > 0.10:
            cal.reasons.append("two different white lines could be the popping crease and they imply different "
                               "camera positions: the choice is ambiguous")
            return cal
    if ambiguous:
        cal.reasons.append("the creases and wicket bases fit more than one camera pose equally well")
        return cal

    R, t, f, C = camera_from_params(prob, p)
    K_used = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]) if K is None else K
    dist_used = np.zeros(5) if dist is None else dist
    terms = prob.terms(p)
    z = [(n, v / s, v, s, u) for n, v, s, u in terms]
    px_vals = np.array([v for _, v, _, u in terms if u == "px"])
    cal.reprojection_rms_px = float(np.sqrt(np.mean(px_vals ** 2)))
    cal.inlier_count = int(sum(abs(zz[1]) <= 3.0 for zz in z))
    ls.lines["bowling_crease"] = (det.bowling.m, det.bowling.c)
    ls.lines["popping_crease"] = (pop.m, pop.c)
    ls.notes.append("stump-set base widths (0.2286 m) are used as GROUND lateral scale only; no stump height is used")
    ls.notes.append("no pitch width is assumed: the pitch edges are not used by this method")
    dof = len(terms) - prob.n_params
    chi2 = float(sum(zz[1] ** 2 for zz in z))
    unc = pose_uncertainty(prob, p, J, FOCAL_MC_SAMPLES)
    rel = max(unc.get("focal_rel_std", 0.0), unc.get("focal_rel_std_linear", 0.0)) if f_fixed is None else None
    cal.checks.update(
        method="crease_pose", n_constraints=len(terms), n_unknowns=prob.n_params, degrees_of_freedom=dof,
        chi2=chi2, residuals=[dict(name=n, value=v, sigma=s, unit=u, z=v / s) for n, v, s, u in terms],
        focal_px=float(f), focal_is_fixed=f_fixed is not None, camera_height_m=float(C[1]),
        camera_behind_near_wicket_m=float(-C[2]), camera_lateral_offset_m=float(C[0]),
        camera_to_near_wicket_m=float(np.linalg.norm(C)), uncertainty=unc,
        popping_crease_candidates=len(det.popping))

    problems: List[str] = []
    worst = max(z, key=lambda zz: abs(zz[1]))
    if abs(worst[1]) > 4.0:
        problems.append(f"{worst[0]} misfits by {abs(worst[1]):.1f} sigma: the landmarks are not consistent "
                        "with a single camera pose")
    if cal.reprojection_rms_px > MAX_REPROJ_RMS_PX * scale:
        problems.append(f"reprojection error {cal.reprojection_rms_px:.2f} px is too high")
    if not CAMERA_HEIGHT_RANGE_M[0] <= C[1] <= CAMERA_HEIGHT_RANGE_M[1]:
        problems.append(f"camera height {C[1]:.2f} m is implausible")
    d_near = float(np.linalg.norm(C))
    if not CAMERA_NEAR_DISTANCE_RANGE_M[0] <= d_near <= CAMERA_NEAR_DISTANCE_RANGE_M[1]:
        problems.append(f"camera distance {d_near:.1f} m is implausible")
    if C[2] > -0.2:
        problems.append("the camera is not behind the near wicket, so the creases cannot be the near-end creases")
    long_side = max(width, height)
    f_lo = long_side / (2 * math.tan(math.radians(FOCAL_HFOV_RANGE_DEG[1]) / 2))
    f_hi = long_side / (2 * math.tan(math.radians(FOCAL_HFOV_RANGE_DEG[0]) / 2))
    if f_fixed is None and not f_lo <= f <= f_hi:
        problems.append(f"estimated focal length {f:.0f} px is outside the plausible range")
    if unc.get("failed", 0) > 0.1 * FOCAL_MC_SAMPLES or unc.get("samples", 0) < 5:
        problems.append("the pose is unstable under measurement noise")
    if f_fixed is None and rel is not None and rel > FOCAL_MAX_REL_STD:
        problems.append(f"focal length poorly constrained: +/-{100 * rel:.1f}% (limit {100 * FOCAL_MAX_REL_STD:.0f}%)")
    if problems:
        cal.reasons += problems
        return cal

    # ---- ground homography from the pose (ground plane only) ------------------------------
    H = K_used @ np.column_stack([R[:, 0], R[:, 2], t])
    try:
        cal.homography = Homography(H, np.array([[0, 0], [0, PITCH_LENGTH_M], [-0.1, 0], [0.1, 0]], float),
                                    K_used, dist_used)
    except ValueError as exc:
        cal.reasons.append(f"homography from the pose is invalid: {exc}")
        return cal
    ub = det.bowling
    uc = wk.near.center[0]
    pts = {"near_wicket": (uc, ub.v_at(uc)), "far_wicket": (wk.far.center[0], wk.far.base),
           "near_stump_set_left": (wk.near.x1, ub.v_at(wk.near.x1)),
           "near_stump_set_right": (wk.near.x2, ub.v_at(wk.near.x2)),
           "far_stump_set_left": (wk.far.x1, wk.far.base), "far_stump_set_right": (wk.far.x2, wk.far.base)}
    wxz = {"near_wicket": (0.0, 0.0), "far_wicket": (0.0, PITCH_LENGTH_M),
           "near_stump_set_left": (-WICKET_WIDTH_M / 2, 0.0), "near_stump_set_right": (WICKET_WIDTH_M / 2, 0.0),
           "far_stump_set_left": (-WICKET_WIDTH_M / 2, PITCH_LENGTH_M),
           "far_stump_set_right": (WICKET_WIDTH_M / 2, PITCH_LENGTH_M)}
    axis = np.cross([*wk.near.center, 1.0], [*wk.far.center, 1.0])
    pl = np.cross([0.0, pop.c, 1.0], [1000.0, pop.m * 1000.0 + pop.c, 1.0])
    x = np.cross(axis, pl)
    if abs(x[2]) > 1e-12:
        pts["popping_crease_axis"], wxz["popping_crease_axis"] = (x[0] / x[2], x[1] / x[2]), (0.0, POPPING_CREASE_Z_M)
    cal.landmarks = []
    for name, px in pts.items():
        g = cal.homography.ground_to_image(*wxz[name])
        err = float(math.hypot(g[0] - px[0], g[1] - px[1])) if g else float("inf")
        cal.landmarks.append(dict(name=name, pixel=[float(px[0]), float(px[1])], world_xz=list(wxz[name]),
                                  source="stump_model" if "wicket" in name or "stump" in name else "crease_lines",
                                  inlier=bool(np.isfinite(err) and err <= 3 * WICKET_EDGE_SIGMA_PX * scale),
                                  reprojection_error_px=err))
    ls.points = {n: tuple(v) for n, v in pts.items() if n not in WICKET_NAMES}
    ls.world = {n: wxz[n] for n in ls.points}
    dims = {}
    for key, (a, b, truth) in dict(near_stump_set_width=("near_stump_set_left", "near_stump_set_right", WICKET_WIDTH_M),
                                   far_stump_set_width=("far_stump_set_left", "far_stump_set_right", WICKET_WIDTH_M),
                                   wicket_distance=("near_wicket", "far_wicket", PITCH_LENGTH_M)).items():
        ga = cal.homography.image_to_ground(*pts[a])
        gb = cal.homography.image_to_ground(*pts[b])
        if ga and gb:
            # a stump set is measured ACROSS the pitch (X only): its two edges sit on a line that is not
            # parallel to an image row, so their Z values differ by the camera's yaw
            got = abs(gb[0] - ga[0]) if "set_width" in key else calculate_distance(ga, gb)
            dims[key] = dict(measured_m=got, expected_m=truth, error_m=got - truth)
    cal.checks["recovered_dimensions"] = dims
    gn, gf = cal.homography.image_to_ground(*pts["near_wicket"]), cal.homography.image_to_ground(*pts["far_wicket"])
    if gn and gf:
        cal.checks.update(mapped_near_wicket_xz=list(gn), mapped_far_wicket_xz=list(gf),
                          mapped_wicket_distance_m=calculate_distance(gn, gf))
    cal.checks["wicket_check_independent"] = False
    cal.warnings.append("20.12 m wicket distance is a FIT constraint here (not an independent check)")
    cal.status = "ground_only"

    # ---- camera model -----------------------------------------------------------------------
    camera = None
    if f_fixed is not None:
        info = intrinsics[3] if len(intrinsics) > 3 else {}
        camera = CameraModel(K_used, dist_used, R, t, "calibrated_file", intrinsics[2], dict(info.get("provenance", {})))
        cal.warnings += info.get("warnings", [])
    else:
        cal.checks["estimated_focal_px"] = float(f)
        cal.checks["estimated_focal_rel_std"] = float(rel)
        if ALLOW_ESTIMATED_INTRINSICS:
            camera = CameraModel(K_used, dist_used, R, t, "estimated_from_ground_plane", float(rel),
                                 dict(fx="estimated from creases + wicket bases + stump-set base widths",
                                      fy="ASSUMED equal to fx", cx="ASSUMED image centre",
                                      cy="ASSUMED image centre",
                                      distortion="ASSUMED zero (not measured, not corrected)"))
            cal.warnings.append(f"camera intrinsics are ESTIMATED from the scene (f = {f:.0f} px, +/-{100 * rel:.1f}%, "
                                "principal point at the centre, no lens distortion). Supply CAMERA_INTRINSICS_PATH "
                                "for trustworthy 3-D.")
        else:
            cal.warnings.append(
                f"3-D unavailable: camera intrinsics are unavailable (no intrinsics file; estimation is off). The "
                f"scene itself implies f = {f:.0f} px (+/-{100 * rel:.1f}%), camera {C[1]:.2f} m high and "
                f"{-C[2]:.2f} m behind the near wicket. Use --allow-estimated-intrinsics to accept this "
                "estimate (low confidence), or calibrate the camera (--calibrate-camera) for a trustworthy result.")
    if camera is not None:
        cal.camera, cal.status = camera, "valid"
        cal.checks["pose_reprojection_rms_px"] = cal.reprojection_rms_px
    score = 1.0 - 0.5 * min(cal.reprojection_rms_px / (MAX_REPROJ_RMS_PX * scale), 1.0)
    score *= 0.85                                    # one fewer redundant constraint than a 4-corner fit
    if camera is None:
        score *= 0.5
    elif camera.source != "calibrated_file":
        score *= 0.7 * max(0.5, 1 - (rel or 0.0) / (2 * FOCAL_MAX_REL_STD))
    cal.confidence = float(score)
    return cal


def calibrate(frames: Sequence[np.ndarray], stump_model, pitch_model=None,
              intrinsics_path: Optional[str] = None, landmarks_path: Optional[str] = None) -> Calibration:
    """Full automatic line-based calibration. Providers are tried in order and the first one that
    passes every validation is used; nothing is substituted when all of them fail."""
    if not frames:
        return Calibration(reasons=["no frames could be read for calibration"])
    h, w = frames[0].shape[:2]
    step = max(1, len(frames) // CALIB_MEDIAN_FRAMES)
    background = np.median(np.stack(frames[::step][:CALIB_MEDIAN_FRAMES]), axis=0).astype(np.uint8)
    wk = detect_wickets(frames, stump_model)

    intrinsics, intr_error = None, None
    if intrinsics_path:
        try:
            intrinsics = load_intrinsics(intrinsics_path, w, h)
        except Exception as exc:
            intr_error = f"intrinsics file rejected: {exc}"
    if intr_error:   # the user asked for these intrinsics: do not silently replace them
        return Calibration(image_size=(w, h), wickets=wk, reasons=[intr_error], background=background)
    if not wk.ok:
        return Calibration(image_size=(w, h), wickets=wk, reasons=[wk.reason], background=background)

    def providers():
        """(source, thunk) in priority order. The first that passes every validation is used."""
        if landmarks_path:
            yield "user_supplied_file", lambda: calibrate_from_landmarks(
                w, h, wk, landmarks_from_file(landmarks_path, w, h), intrinsics)
            return                      # explicit file: no silent substitution
        if pitch_model is not None:
            for lms in landmarks_from_pitch_model(background, pitch_model, wk):
                yield lms.source, (lambda l=lms: calibrate_from_landmarks(w, h, wk, l, intrinsics))
        if ALLOW_CREASE_CALIBRATION:    # before the colour-edge method: it assumes a 3.05 m wide strip
            yield "white creases + wicket bases", lambda: calibrate_from_creases(background, w, h, wk, intrinsics)
        if ALLOW_COLOR_EDGE_CALIBRATION:
            yield "colour edges + bowling creases", lambda: calibrate_from_landmarks(
                w, h, wk, landmarks_from_color(background, wk), intrinsics)

    attempts, fallback = [], None
    for source, run in providers():
        try:
            cal = run()
        except Exception as exc:        # one broken provider must not stop the others
            cal = Calibration(image_size=(w, h), wickets=wk, reasons=[f"{source} failed: {exc}"])
        attempts.append(dict(source=cal.landmark_set.source if cal.landmark_set else source,
                             status=cal.status, reason="; ".join(cal.reasons or cal.warnings)))
        if cal.status == "valid":
            fallback = cal
            break
        if fallback is None or (fallback.status == "invalid" and cal.status != "invalid"):
            fallback = cal
    if fallback is None:
        fallback = Calibration(image_size=(w, h), wickets=wk,
                               reasons=["no landmark provider available: configure a pitch model or a "
                                        "landmark file, or enable the crease / colour-edge method"])
    if fallback.status == "invalid" and sum(1 for a in attempts if a["reason"]) > 1:
        fallback.reasons = [f"[{a['source']}] {a['reason']}" for a in attempts if a["reason"]]   # show every method
    fallback.attempts, fallback.background = attempts, background
    return fallback


def sample_calibration_frames(path: str, n_frames_hint: int) -> List[np.ndarray]:
    if n_frames_hint <= 0:
        n_frames_hint = CALIB_MAX_SAMPLES * 5
    step = max(1, n_frames_hint // CALIB_MAX_SAMPLES)
    return [fr for _, fr in read_frames(path, range(0, n_frames_hint, step))][:CALIB_MAX_SAMPLES]


def compute_search_roi(width: int, height: int, cal: Optional[Calibration]) -> Tuple[int, int, int, int]:
    """ROI covering the 3-D flight volume as seen by the validated camera; otherwise the manual ROI
    (a search window only: it has no influence on geometry)."""
    manual = (int(SEARCH_ROI[0] * width), int(SEARCH_ROI[1] * height),
              int(SEARCH_ROI[2] * width), int(SEARCH_ROI[3] * height))
    if SEARCH_ROI_MODE != "auto" or cal is None or cal.camera is None:
        return manual
    pts = np.array([(x, y, z) for x in np.linspace(-ROI_HALF_WIDTH_M, ROI_HALF_WIDTH_M, 9)
                    for y in np.linspace(0, ROI_MAX_HEIGHT_M, 7)
                    for z in np.linspace(ROI_NEAR_Z_M, ROI_FAR_Z_M, 25)])
    pts = pts[cal.camera.to_camera(pts)[:, 2] >= ROI_MIN_DEPTH_M]
    if len(pts) == 0:
        return manual
    px = cal.camera.project(pts)
    mx, my = ROI_MARGIN_FRAC * width, ROI_MARGIN_FRAC * height
    roi = (int(max(0, np.nanmin(px[:, 0]) - mx)), int(max(0, np.nanmin(px[:, 1]) - my)),
           int(min(width, np.nanmax(px[:, 0]) + mx)), int(min(height, np.nanmax(px[:, 1]) + my)))
    if roi[2] - roi[0] < min(200, width) or roi[3] - roi[1] < min(200, height):
        print("  auto ROI looks invalid -> using manual SEARCH_ROI")
        return manual
    return roi


def _calibration_images(source: str, max_video_frames: int = 120):
    """Grey images from a folder of photos, or evenly spaced frames of a calibration video."""
    if os.path.isfile(source):
        cap = cv2.VideoCapture(source)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        step = max(1, (n if n > 0 else max_video_frames) // max_video_frames)
        for i, fr in read_frames(source, range(0, max(n, 1), step)):
            yield f"frame {i}", cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        return
    for path in sorted(glob.glob(os.path.join(source, "*"))):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            yield path, gray


def calibrate_camera_from_chessboard(source: str, board=(9, 6), square_m: float = 0.025,
                                     out: str = "camera_intrinsics.json") -> str:
    """Independent intrinsic calibration (fx, fy, cx, cy, distortion) from a folder of chessboard photos
    or a chessboard video. Use the SAME lens, zoom, orientation and video mode as the match recording.
    Raises instead of writing a file when the data cannot constrain the camera."""
    objp = np.zeros((board[0] * board[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_m
    obj, img, size = [], [], None
    for name, gray in _calibration_images(source):
        if size is not None and gray.shape[::-1] != size:
            print("  skipping (different size):", name)
            continue
        ok, corners = cv2.findChessboardCorners(gray, board)
        if ok:
            size = gray.shape[::-1]
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj.append(objp)
            img.append(corners)
    if len(img) < MIN_CALIB_VIEWS:
        raise RuntimeError(f"found the chessboard in only {len(img)} images (need >= {MIN_CALIB_VIEWS} varied views)")

    def fit(o, i):
        return cv2.calibrateCameraExtended(o, i, size, None, None)
    rms, K, dist, rvecs, _, std, _, per_view = fit(obj, img)
    per_view = np.ravel(per_view)
    keep = per_view <= max(2.0 * np.median(per_view), 0.3)
    if MIN_CALIB_VIEWS <= keep.sum() < len(img):       # drop badly detected views once, then refit
        obj = [o for o, k in zip(obj, keep) if k]
        img = [i for i, k in zip(img, keep) if k]
        rms, K, dist, rvecs, _, std, _, per_view = fit(obj, img)
    cells = {(min(int(4 * p[0] / size[0]), 3), min(int(4 * p[1] / size[1]), 3))
             for c in img for p in c.reshape(-1, 2)}
    coverage = len(cells) / 16.0
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rvecs])
    tilt = float(np.degrees(np.arccos(np.clip(normals @ normals.T, -1, 1))).max())
    std = np.ravel(std)
    rel = float(max(std[0] / K[0, 0], std[1] / K[1, 1]))
    problems = []
    if not np.isfinite(rms) or rms > max(MAX_CALIB_RMS_PX * max(size) / TUNED_FOR_LONG_SIDE_PX, 0.5):
        problems.append(f"reprojection error {rms:.2f} px is too high")
    if coverage < MIN_CALIB_COVERAGE:
        problems.append(f"corners cover only {100 * coverage:.0f}% of the image (move the board to the edges)")
    if tilt < MIN_CALIB_TILT_DEG:
        problems.append(f"board tilt varies by only {tilt:.0f} deg (tilt the board more)")
    if not np.isfinite(rel) or rel > FOCAL_MAX_REL_STD / 4:
        problems.append(f"focal length uncertainty +/-{100 * rel:.1f}% is too large")
    if distortion_round_trip_px(K, dist, *size) > max(size) / TUNED_FOR_LONG_SIDE_PX:
        problems.append("fitted distortion cannot be inverted over the whole image (cover the edges)")
    if problems:
        raise RuntimeError("camera calibration rejected: " + "; ".join(problems))
    with open(out, "w") as fh:
        json.dump(dict(camera_matrix=K.tolist(), dist_coeffs=dist.ravel().tolist(), image_size=list(size),
                       rms_px=float(rms), n_images=len(img), focal_rel_std=max(rel, FOCAL_REL_STD_FLOOR),
                       std_fx_fy_cx_cy_px=std[:4].tolist(), coverage=coverage, tilt_range_deg=tilt,
                       model="pinhole + Brown distortion", square_m=square_m, board=list(board)), fh, indent=2)
    print(f"Saved {out} (rms {rms:.3f} px from {len(img)} views, focal +/-{100 * max(rel, FOCAL_REL_STD_FLOOR):.2f}%)")
    return out




# ============================================================================
# BALL DETECTION  (native resolution, multi-scale)
# ============================================================================
SCALE_HITS: Dict[float, int] = {}


def detect_ball_candidates(frame, model, roi_px, scales=None, conf=None, top_k=None) -> List[Candidate]:
    scales = DETECT_SCALES if scales is None else scales
    conf = DETECT_CONF if conf is None else conf
    top_k = CANDIDATES_PER_FRAME if top_k is None else top_k
    x0, y0, x1, y1 = roi_px
    crop = frame[y0:y1, x0:x1]
    h, w = frame.shape[:2]
    found: List[Candidate] = []
    for s in scales:
        img = crop if abs(s - 1.0) < 1e-6 else cv2.resize(
            crop, None, fx=s, fy=s,
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        imgsz = int(min(MAX_IMGSZ, math.ceil(max(img.shape[:2]) / 32.0) * 32))
        r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        confs, xyxy = _np(r.boxes.conf), _np(r.boxes.xyxy)
        SCALE_HITS[s] = SCALE_HITS.get(s, 0) + len(confs)
        for i in range(len(confs)):
            ax1, ay1, ax2, ay2 = (float(a) for a in xyxy[i])
            bw, bh = (ax2 - ax1) / s, (ay2 - ay1) / s
            u, v = (ax1 + ax2) / 2 / s + x0, (ay1 + ay2) / 2 / s + y0
            if not (np.isfinite([u, v, bw, bh]).all() and bw > 0 and bh > 0):
                continue
            m = 1.5
            truncated = (u - bw / 2 <= x0 + m or v - bh / 2 <= y0 + m or
                         u + bw / 2 >= min(x1, w) - m or v + bh / 2 >= min(y1, h) - m)
            found.append((Candidate(u, v, float(confs[i]), min(bw, bh), max(bw, bh), bool(truncated),
                                    bw, bh), s))
    return fuse_detections(found, top_k)


def fuse_detections(found: List[Tuple[Candidate, float]], top_k: int) -> List[Candidate]:
    """Duplicate suppression. The centre comes from the most confident hit. The box SIZE comes from the
    hit made at the highest image resolution (downscaled crops lose the ball edge and bias the size);
    the disagreement between inference scales is kept as an uncertainty (`size_spread`)."""
    found = sorted(found, key=lambda p: -p[0].conf)
    groups: List[Tuple[Candidate, Dict[float, Candidate]]] = []
    for c, s in found:
        for best, per_scale in groups:
            if math.hypot(c.u - best.u, c.v - best.v) <= max(4.0, 0.8 * max(c.diameter, best.diameter)):
                same_object = 0.67 <= (c.width * c.height) / max(best.width * best.height, 1e-9) <= 1.5
                if same_object and not c.truncated:
                    per_scale.setdefault(s, c)
                break
        else:
            if len(groups) < top_k:
                groups.append((c, {s: c}))
    out = []
    for best, per_scale in groups:
        if len(per_scale) < 2 or best.truncated:
            out.append(best)
            continue
        mean = np.array([(c.width + c.height) / 2 for c in per_scale.values()])
        weight = np.array([c.conf for c in per_scale.values()])
        spread = float(np.sqrt(weight @ (mean - weight @ mean / weight.sum()) ** 2 / weight.sum()))
        sharp = per_scale[max(per_scale, key=lambda s: (min(s, 1.0), -abs(s - 1.0)))]   # native preferred
        out.append(Candidate(best.u, best.v, best.conf, min(sharp.width, sharp.height),
                             max(sharp.width, sharp.height), False, sharp.width, sharp.height, spread))
    return out


def run_detection(path: str, ball_model, roi_px) -> Tuple[Candidates, int, np.ndarray]:
    """Single pass over the video. Returns (candidates, n_frames, OpenCV timestamps in seconds)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    cands: Candidates = {}
    stamps: List[float] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
        lst = detect_ball_candidates(frame, ball_model, roi_px)
        if lst:
            cands[idx] = lst
        idx += 1
        if idx % 50 == 0:
            print(f"  processed {idx} frames")
    cap.release()
    return cands, idx, np.asarray(stamps)


def calibrate_ball_size(samples: Sequence[Tuple[str, float]], ball_model, intrinsics_path: str,
                        out: str = "ball_size.json") -> str:
    """Measure how the detector's box relates to the true ball size. `samples` = (video or image of a
    real ball, distance in metres along the viewing direction). Keep the ball near the image centre.
    With two or more clearly different distances a pixel padding is fitted as well as the scale."""
    rows = []                                        # (true diameter px, measured diameter px, distance)
    for path, distance in samples:
        image = cv2.imread(path)
        if image is not None:
            frames = [image]
        else:
            cap = cv2.VideoCapture(path)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            frames = (fr for _, fr in read_frames(path, range(0, max(n, 1), max(1, n // 100))))
        for fr in frames:
            h, w = fr.shape[:2]
            K, dist, *_ = load_intrinsics(intrinsics_path, w, h)
            camera = CameraModel(K, dist, np.eye(3), np.zeros(3), "calibrated_file")
            found = detect_ball_candidates(fr, ball_model, (0, 0, w, h))
            if not found or found[0].truncated:
                continue
            est = apparent_diameter(found[0], camera)
            # remove whatever correction is currently configured: measure the raw box estimator
            raw = (est.diameter_px + BALL_BOX_PADDING_PX) / DIAMETER_CORRECTION
            rows.append((camera.focal * BALL_DIAMETER_M / distance, raw, distance))
    if len(rows) < BALL_SIZE_MIN_SAMPLES:
        raise RuntimeError(f"only {len(rows)} ball detections (need >= {BALL_SIZE_MIN_SAMPLES})")
    true, raw, dist_m = np.array(rows).T
    ratio = true / raw
    keep = np.abs(ratio - np.median(ratio)) <= 3 * 1.4826 * np.median(np.abs(ratio - np.median(ratio))) + 1e-9
    true, raw, dist_m, ratio = true[keep], raw[keep], dist_m[keep], ratio[keep]
    correction, padding, model = float(np.median(ratio)), 0.0, "scale"
    groups = {d: np.median(raw[dist_m == d]) for d in np.unique(dist_m)}
    if len(groups) >= 2 and max(groups.values()) > 1.5 * min(groups.values()):
        A = np.c_[raw, -np.ones(len(raw))]
        correction, padding = (float(x) for x in np.linalg.lstsq(A, true, rcond=None)[0])
        model = "scale + padding"
    residual = (correction * raw - padding - true) / true
    spread = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    rel = max(spread / math.sqrt(len(raw) / 10.0), BALL_SIZE_REL_STD_FLOOR)   # frames are correlated
    bias = max(abs(float(np.median(residual[dist_m == d]))) for d in groups)
    if not (0.5 <= correction <= 1.5) or bias > 0.05:
        raise RuntimeError(f"ball-size calibration rejected: correction {correction:.2f}, worst per-distance "
                           f"error {100 * bias:.1f}% (check the surveyed distances and detections)")
    with open(out, "w") as fh:
        json.dump(dict(diameter_correction=correction, ball_box_padding_px=padding, rel_std=max(rel, bias),
                       model=model, n=int(len(raw)), distances_m=sorted(float(d) for d in groups),
                       detector_scales=list(DETECT_SCALES)), fh, indent=2)
    print(f"Saved {out}: correction {correction:.4f}, padding {padding:.2f} px, +/-{100 * max(rel, bias):.1f}%")
    return out


def apply_ball_size_calibration(path: str) -> None:
    """Load a file written by --calibrate-ball-size and mark the box scale as measured."""
    global DIAMETER_CORRECTION, BALL_BOX_PADDING_PX, DIAMETER_CORRECTION_CALIBRATED
    global DIAMETER_SYSTEMATIC_REL_CALIBRATED
    with open(path) as fh:
        data = json.load(fh)
    corr, pad, rel = (float(data[k]) for k in ("diameter_correction", "ball_box_padding_px", "rel_std"))
    if not (np.isfinite([corr, pad, rel]).all() and 0.5 <= corr <= 1.5 and 0 < rel < 0.2):
        raise ValueError("ball-size calibration file contains implausible values")
    DIAMETER_CORRECTION, BALL_BOX_PADDING_PX = corr, pad
    DIAMETER_SYSTEMATIC_REL_CALIBRATED, DIAMETER_CORRECTION_CALIBRATED = rel, True


# ============================================================================
# BOWLER / RELEASE FRAME
# ============================================================================
Box = Tuple[float, float, float, float, float]     # x1, y1, x2, y2, conf


def detect_persons(frame, model) -> List[Box]:
    r = model.predict(frame, conf=BOWLER_CONF, imgsz=BOWLER_IMGSZ, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xyxy, conf = _np(r.boxes.xyxy), _np(r.boxes.conf)
    keep = _class_filter(model, _np(r.boxes.cls), BOWLER_CLASS_KEYWORD)
    return [(*map(float, xyxy[i]), float(conf[i])) for i in range(len(conf)) if keep[i]]


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def select_main_person(per_frame: Dict[int, List[Box]]) -> Dict[int, Box]:
    """Link boxes over time and return the ONE person with the largest accumulated area.
    Frames where that person is missing stay empty: nobody else is substituted."""
    tracks: List[Dict[int, Box]] = []
    for f in sorted(per_frame):
        free = list(range(len(per_frame[f])))
        pairs = []
        for ti, tr in enumerate(tracks):
            last = max(tr)
            if f - last > 5:
                continue
            for bi in free:
                o = _iou(tr[last], per_frame[f][bi])
                if o > 0.25:
                    pairs.append((o, ti, bi))
        used_t, used_b = set(), set()
        for _, ti, bi in sorted(pairs, reverse=True):
            if ti not in used_t and bi not in used_b:
                tracks[ti][f] = per_frame[f][bi]
                used_t.add(ti)
                used_b.add(bi)
        tracks += [{f: per_frame[f][bi]} for bi in free if bi not in used_b]
    if not tracks:
        return {}
    return max(tracks, key=lambda t: sum((b[2] - b[0]) * (b[3] - b[1]) for b in t.values()))


@dataclass
class ReleaseInfo:
    frame: int
    method: str
    box: Optional[Box]
    confidence: float


def release_window(first_ball: int, fps: float) -> range:
    return range(max(0, first_ball - int(RELEASE_LOOKBACK_S * fps)), first_ball + RELEASE_LOOKAHEAD_FRAMES + 1)


def find_release_frame(bowler: Dict[int, Box], first_ball: int, fps: float) -> ReleaseInfo:
    """Release = the main bowler's box top at its highest point around the first ball detection.
    Uses no information from the speed calculation."""
    if RELEASE_FRAME is not None:
        return ReleaseInfo(int(RELEASE_FRAME), "manual", bowler.get(int(RELEASE_FRAME)), 0.9)
    if not bowler:
        return ReleaseInfo(first_ball, "first ball detection (no bowler data)", None, 0.3)
    frames = [f for f in release_window(first_ball, fps) if f in bowler]
    if len(frames) < 3:
        return ReleaseInfo(first_ball, "first ball detection (too few bowler boxes)", bowler.get(first_ball), 0.3)
    top = np.array([bowler[f][1] for f in frames], float)
    sm = top.copy()
    for i in range(1, len(top) - 1):
        sm[i] = np.median(top[i - 1:i + 2])
    tol = 0.003 * (max(bowler[f][3] for f in frames) - min(bowler[f][1] for f in frames) + 1.0)
    # among the frames on the smoothed peak, take the highest raw box (earliest on ties)
    k = min((j for j in range(len(sm)) if sm[j] <= sm.min() + tol), key=lambda j: (top[j], j))
    release = frames[k]
    mean_conf = float(np.mean([bowler[f][4] for f in frames]))
    interior = 0 < k < len(frames) - 1
    offset = abs(release - first_ball) / max(fps, 1.0)
    conf = (0.5 + 0.4 * mean_conf if interior else 0.4) * (1.0 if offset <= 0.15 else 0.6)
    if not interior:
        # the highest point is at the edge of the window: it was not located, so it says nothing about
        # the release. The ball is already visible and moving at `first_ball`; do not claim more.
        return ReleaseInfo(first_ball, "first ball detection (bowler's highest point not located: "
                                       "peak at window edge)", bowler.get(first_ball), 0.3)
    return ReleaseInfo(release, "main bowler box top at highest point", bowler[release], float(min(conf, 0.9)))


# ============================================================================
# KALMAN CORE
# ============================================================================
class KalmanNumericalError(ValueError):
    """Non-finite values, a singular innovation covariance or an indefinite state covariance."""


def check_covariance(P: np.ndarray) -> np.ndarray:
    """Symmetrised covariance; raises if not finite or not positive semi-definite (within round-off)."""
    if not np.all(np.isfinite(P)):
        raise KalmanNumericalError("covariance is not finite")
    P = (P + P.T) / 2
    w, V = np.linalg.eigh(P)
    if w[0] < -1e-8 * max(w[-1], 1.0):
        raise KalmanNumericalError(f"covariance is not positive semi-definite (eigenvalue {w[0]:.3g})")
    if w[0] < 0:
        P = (V * np.maximum(w, 0.0)) @ V.T
        P = (P + P.T) / 2
    return P


def kalman_predict(x, P, F, Q, u=None):
    x2 = F @ x if u is None else F @ x + u
    P2 = F @ P @ F.T + Q
    if not np.all(np.isfinite(x2)):
        raise KalmanNumericalError("predicted state is not finite")
    return x2, check_covariance(P2)


def kalman_innovation(x, P, z, H, R) -> Tuple[np.ndarray, np.ndarray, float]:
    y = z - H @ x
    S = H @ P @ H.T + R
    S = (S + S.T) / 2
    if not (np.all(np.isfinite(S)) and np.all(np.isfinite(y))):
        return y, S, float("inf")
    try:
        np.linalg.cholesky(S)                       # S must be positive definite
        d2 = float(y @ np.linalg.solve(S, y))
    except np.linalg.LinAlgError:
        return y, S, float("inf")
    return y, S, d2 if np.isfinite(d2) and d2 >= 0 else float("inf")


def kalman_update(x, P, z, H, R) -> Tuple[np.ndarray, np.ndarray]:
    """Joseph-form update (keeps the covariance symmetric positive semi-definite)."""
    S = H @ P @ H.T + R
    try:
        K = np.linalg.solve(S.T, (P @ H.T).T).T
    except np.linalg.LinAlgError as exc:
        raise KalmanNumericalError(f"singular innovation covariance: {exc}") from exc
    x2 = x + K @ (z - H @ x)
    A = np.eye(len(x)) - K @ H
    P2 = A @ P @ A.T + K @ R @ K.T
    if not np.all(np.isfinite(x2)):
        raise KalmanNumericalError("updated state is not finite")
    return x2, check_covariance(P2)


def white_accel_Q(dt: float, psd: Sequence[float]) -> np.ndarray:
    """Process noise for [positions..., velocities...] under continuous white acceleration."""
    n = len(psd)
    Q = np.zeros((2 * n, 2 * n))
    for i, q in enumerate(psd):
        Q[i, i] = q * dt ** 3 / 3
        Q[i, n + i] = Q[n + i, i] = q * dt ** 2 / 2
        Q[n + i, n + i] = q * dt
    return Q


# ============================================================================
# 2-D KALMAN FILTER  (image space)
# ============================================================================
H_2D = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


class KalmanFilter2D:
    """Constant-velocity filter, state [u, v, vu, vv], variable time step."""

    def __init__(self, cand: Candidate, t: float, scale: float):
        self.scale = scale
        R = self.measurement_noise(cand)
        self.x = np.array([cand.u, cand.v, 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], (KF2D_INIT_VEL_SIGMA * scale) ** 2,
                          (KF2D_INIT_VEL_SIGMA * scale) ** 2])
        self.t = float(t)
        self.last_meas = (cand.u, cand.v, float(t))
        self.hits = 1

    def measurement_noise(self, c: Candidate) -> np.ndarray:
        """Per-detection centre noise: confidence, ball size, elongation along each axis (blur /
        occlusion) and truncation by the search window."""
        if not np.isfinite([c.u, c.v, c.conf, c.diameter]).all():
            raise KalmanNumericalError("non-finite detection")
        conf = min(max(c.conf, 0.05), 1.0)
        sigma = KF2D_BASE_SIGMA_PX * self.scale / math.sqrt(conf) + KF2D_SIGMA_PER_DIAMETER * c.diameter
        w, h = c.sides
        su, sv = (sigma + max(side - c.diameter, 0.0) / 4.0 for side in (w, h))
        k = 4.0 if c.truncated else 1.0
        return np.diag([su ** 2, sv ** 2]) * k

    @staticmethod
    def transition(dt: float) -> np.ndarray:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F

    def predict(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Predicted state/covariance at time t (does not modify the filter)."""
        dt = float(t) - self.t
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("2-D Kalman cannot predict backwards in time")
        psd = KF2D_ACCEL_PSD * self.scale ** 2
        return kalman_predict(self.x, self.P, self.transition(dt), white_accel_Q(dt, (psd, psd)))

    def gate(self, cand: Candidate, t: float) -> Dict[str, Any]:
        """Mahalanobis + physical gating of a detection against the prediction at time t."""
        x, P = self.predict(t)
        R = self.measurement_noise(cand)
        z = np.array([cand.u, cand.v])
        y, S, d2 = kalman_innovation(x, P, z, H_2D, R)
        u0, v0, t0 = self.last_meas
        dt_meas = max(t - t0, 1e-6)
        jump = math.hypot(cand.u - u0, cand.v - v0)
        slack = 3.0 * math.sqrt(max(R[0, 0], R[1, 1]))
        limit = NEW_TRACK_MAX_PIXEL_SPEED if self.hits < 2 else KF2D_MAX_PIXEL_SPEED
        res = dict(ok=False, d2=d2, y=y, S=S, x_pred=x, P_pred=P, R=R, bounce=False, why="")
        if jump > limit * self.scale * dt_meas + slack:
            res["why"] = "physically impossible jump"
            return res
        if d2 <= KF2D_GATE_CHI2:
            res["ok"] = True
            return res
        # bounce hypothesis: a downward-moving ball (vv > 0) abruptly gets an upward impulse
        if self.hits >= 3 and x[3] > 0 and y[1] < 0:
            J = np.array([0.0, t - self.t, 0.0, 1.0]) * 2.0 * x[3]
            P_b = P + np.outer(J, J)
            y_b, S_b, d2_b = kalman_innovation(x, P_b, z, H_2D, R)
            if d2_b <= KF2D_GATE_CHI2 / 2:
                res.update(ok=True, d2=d2_b, y=y_b, S=S_b, P_pred=P_b, bounce=True)
                return res
        res["why"] = f"outside Mahalanobis gate (d2={d2:.1f})"
        return res

    def update(self, cand: Candidate, t: float, gate: Optional[Dict[str, Any]] = None) -> None:
        g = gate or self.gate(cand, t)
        self.x, self.P = kalman_update(g["x_pred"], g["P_pred"], np.array([cand.u, cand.v]), H_2D, g["R"])
        self.t = float(t)
        self.last_meas = (cand.u, cand.v, float(t))
        self.hits += 1


def association_cost(g: Dict[str, Any], cand: Candidate) -> float:
    sign, logdet = np.linalg.slogdet(g["S"])
    return g["d2"] + (logdet if sign > 0 else 50.0) - 2.0 * math.log(max(cand.conf, 1e-3))


# ============================================================================
# FALSE-BALL REMOVAL  (static spots -> Kalman tracks -> best track -> outliers)
# ============================================================================
Track = List[Tuple[int, Candidate]]


def remove_static_candidates(cands: Candidates, times: np.ndarray, scale: float = 1.0) -> Candidates:
    """A static false ball occupies one spot in many frames spread over a LONG time. The time-span
    condition protects a real ball that moves only a few pixels per frame (far end, high fps)."""
    n_frames = len(times)
    duration = float(times[-1] - times[0]) if n_frames > 1 else 0.0
    min_span = min(STATIC_MIN_SPAN_S, 0.5 * duration)
    cell = max(STATIC_RADIUS_PX * scale * 2, 1.0)
    buckets: Dict[Tuple[int, int], set] = defaultdict(set)
    for f, lst in cands.items():
        for c in lst:
            buckets[(int(c.u // cell), int(c.v // cell))].add(f)
    need = max(STATIC_MIN_FRAMES, int(0.04 * n_frames))
    out: Candidates = {}
    removed = 0
    for f, lst in cands.items():
        keep = []
        for c in lst:
            kx, ky = int(c.u // cell), int(c.v // cell)
            frames: set = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    frames |= buckets.get((kx + dx, ky + dy), set())
            if len(frames) >= need and times[max(frames)] - times[min(frames)] >= min_span:
                removed += 1
            else:
                keep.append(c)
        if keep:
            out[f] = keep
    print(f"  static false balls removed: {removed}")
    return out


def build_tracks(cands: Candidates, times: np.ndarray, scale: float) -> List[Track]:
    """Multi-object tracking: each tentative track carries its own 2-D Kalman filter."""
    finished: List[Track] = []
    active: List[Tuple[KalmanFilter2D, Track]] = []
    n = len(times)
    median_dt = float(np.median(np.diff(times))) if n > 1 else 1 / 30
    for f in range(n):
        t = float(times[f])
        still = []
        for kf, tr in active:
            if t - kf.t > max(MAX_TRACK_GAP_S, 2.2 * median_dt):
                finished.append(tr)
            else:
                still.append((kf, tr))
        active = still
        here = cands.get(f, [])
        pairs = []
        for ti, (kf, tr) in enumerate(active):
            if kf.hits < 2 and t - kf.t > 2.5 * median_dt:
                continue
            for ci, c in enumerate(here):
                g = kf.gate(c, t)
                if g["ok"]:
                    pairs.append((kf.hits < 3, association_cost(g, c), ti, ci, g))
        used_t, used_c = set(), set()
        for _, _, ti, ci, g in sorted(pairs, key=lambda p: p[:4]):
            if ti in used_t or ci in used_c:
                continue
            kf, tr = active[ti]
            kf.update(here[ci], t, g)
            tr.append((f, here[ci]))
            used_t.add(ti)
            used_c.add(ci)
        for ci, c in enumerate(here):
            if ci not in used_c:
                active.append((KalmanFilter2D(c, t, scale), [(f, c)]))
    return finished + [tr for _, tr in active]


def segmented_residuals(t, u, v) -> Tuple[np.ndarray, Optional[int]]:
    """Residual (px) of each point from a smooth path that may have ONE kink (the bounce).
    Used for outlier rejection and track scoring only, never for positions or speed."""
    t, u, v = (np.asarray(a, float) for a in (t, u, v))
    n = len(t)
    t = t - t.mean()

    def resid(idx, deg):
        deg = min(deg, len(idx) - 2) if len(idx) > 2 else len(idx) - 1
        ru = u[idx] - np.polyval(np.polyfit(t[idx], u[idx], deg), t[idx])
        rv = v[idx] - np.polyval(np.polyfit(t[idx], v[idx], deg), t[idx])
        return np.hypot(ru, rv)
    all_idx = np.arange(n)
    single = resid(all_idx, 3 if n >= 9 else 2)
    best, best_k = single, None
    for k in range(4, n - 3):
        a, b = all_idx[:k], all_idx[k:]
        two = np.concatenate([resid(a, 2 if len(a) >= 6 else 1), resid(b, 2 if len(b) >= 6 else 1)])
        if np.sum(two ** 2) < min(0.4 * np.sum(single ** 2), np.sum(best ** 2)):
            best, best_k = two, k
    return best, best_k


def score_track(tr: Track, times, scale: float, min_pts=None, min_travel=None) -> float:
    n = len(tr)
    if n < (MIN_TRACK_POINTS if min_pts is None else min_pts):
        return 0.0
    u = np.array([c.u for _, c in tr])
    v = np.array([c.v for _, c in tr])
    travel = MIN_TRACK_TRAVEL_PX * scale if min_travel is None else min_travel
    if math.hypot(np.ptp(u), np.ptp(v)) < travel:
        return 0.0
    if n >= 4:
        r, _ = segmented_residuals([times[f] for f, _ in tr], u, v)
        rmse = float(np.sqrt(np.mean(r ** 2)))
    else:
        rmse = 0.0
    return n * float(np.mean([c.conf for _, c in tr])) / (1.0 + rmse / (3.0 * scale))


def clean_track(tr: Track, times, scale: float) -> Tuple[Track, Track]:
    """Remove outliers (bounce-aware). Returns (kept, removed)."""
    pts = sorted(tr, key=lambda p: p[0])
    removed: Track = []
    while len(pts) > 5:
        r, _ = segmented_residuals([times[f] for f, _ in pts], [c.u for _, c in pts], [c.v for _, c in pts])
        i = int(np.argmax(r))
        if r[i] <= OUTLIER_PX * scale:
            break
        removed.append(pts.pop(i))
    if len(pts) >= 3:
        _, k = segmented_residuals([times[f] for f, _ in pts], [c.u for _, c in pts], [c.v for _, c in pts])
        segments = [pts] if k is None else [pts[:k], pts[k:]]
        kept: Track = []
        for seg in segments:
            start = np.array([seg[0][1].u, seg[0][1].v])
            d = np.array([seg[-1][1].u, seg[-1][1].v]) - start
            d /= (np.linalg.norm(d) + 1e-9)
            best_s = 0.0
            for p in seg:
                s = float((np.array([p[1].u, p[1].v]) - start) @ d)
                if s >= best_s - BACKWARD_PX * scale:
                    kept.append(p)
                    best_s = max(best_s, s)
                else:
                    removed.append(p)
        pts = kept
    return pts, removed


def trim_leading_outliers(tr: Track, times) -> Tuple[Track, Track]:
    """Drop leading points (hand / shoe / false hit) whose image velocity is incompatible with the
    flight that follows: far too fast, or pointing the opposite way."""
    pts, dropped = list(tr), []
    while len(pts) > MIN_PRE_BOUNCE_POINTS + 2:
        def vel(i):
            (fa, a), (fb, b) = pts[i], pts[i + 1]
            dt = max(times[fb] - times[fa], 1e-6)
            return np.array([(b.u - a.u) / dt, (b.v - a.v) / dt])
        first = vel(0)
        following = np.array([vel(i) for i in range(1, min(5, len(pts) - 1))])
        med = np.median(following, axis=0)
        s1, s2 = np.linalg.norm(first), np.median(np.linalg.norm(following, axis=1))
        frame_dt = max(times[pts[1][0]] - times[pts[0][0]], 1e-6)
        fast = s1 > LEAD_JUMP_FACTOR * max(s2, 1.0 / frame_dt)
        cos = float(first @ med / (s1 * np.linalg.norm(med) + 1e-9))
        reverse = cos < -0.2 and s1 * frame_dt > 2.0
        if not (fast or reverse):
            break
        dropped.append(pts.pop(0))
    if dropped:
        print(f"  trimmed {len(dropped)} leading false point(s) from the track start")
    return pts, dropped


@dataclass
class TrackSelection:
    track: Track
    excluded: Dict[Tuple[int, Candidate], str]
    n_tracks: int
    low_confidence: bool = False
    others: List[Track] = field(default_factory=list)     # possible earlier / later pieces of the flight


def select_ball_track(cands: Candidates, times: np.ndarray, scale: float) -> Optional[TrackSelection]:
    """`cands` must already have static false detections removed."""
    tracks = build_tracks(cands, times, scale)
    scored = sorted(((score_track(t, times, scale), i) for i, t in enumerate(tracks)), reverse=True)
    low = False
    if not scored or scored[0][0] <= 0:
        print(f"  no track passed (need >= {MIN_TRACK_POINTS} points and >= "
              f"{MIN_TRACK_TRAVEL_PX * scale:.0f} px travel). Longest tracks found:")
        for t in sorted(tracks, key=len, reverse=True)[:5]:
            trav = math.hypot(t[-1][1].u - t[0][1].u, t[-1][1].v - t[0][1].v)
            print(f"    {len(t):3d} pts | frames {t[0][0]}-{t[-1][0]} | travel {trav:.0f} px")
        scored = sorted(((score_track(t, times, scale, 4, 30.0 * scale), i) for i, t in enumerate(tracks)),
                        reverse=True)
        if not scored or scored[0][0] <= 0:
            return None
        low = True
        print("  WARNING: relaxed thresholds (>= 4 points, >= 30 px) - LOW CONFIDENCE")
    raw_best = tracks[scored[0][1]]
    best, removed = clean_track(raw_best, times, scale)
    best, lead = trim_leading_outliers(best, times)
    excluded = {p: "path outlier" for p in removed}
    excluded.update({p: "leading false point" for p in lead})
    print(f"  tracks found: {len(tracks)} | best track: {len(raw_best)} pts -> {len(best)} after "
          f"outlier removal | frames {best[0][0]}-{best[-1][0]}")
    others = [t for k, t in enumerate(tracks) if k != scored[0][1] and len(t) >= REINIT_MIN_POINTS
              and score_track(t, times, scale, REINIT_MIN_POINTS, 20.0 * scale) > 0]
    return TrackSelection(best, excluded, len(tracks), low, others)


# ---------------------------------------------------------------------------
@dataclass
class Record2D:
    frame: int
    t: float
    status: str                                  # "accepted" | "predicted" | "rejected"
    raw: Optional[Candidate] = None              # accepted detection only
    rejected: List[Tuple[Candidate, str]] = field(default_factory=list)
    predicted: Optional[Tuple[float, float]] = None
    filtered: Optional[Tuple[float, float]] = None
    velocity: Optional[Tuple[float, float]] = None      # None until two measurements define it
    innovation: Optional[Tuple[float, float]] = None
    nis: Optional[float] = None
    covariance: Optional[np.ndarray] = None
    measurement_noise_px: Optional[float] = None
    bounce_reset: bool = False
    source: str = ""                             # "track" | "recovered"
    missed: int = 0                              # consecutive frames without an accepted measurement
    segment: int = 0                             # increases every time the filter is re-initialised

    @property
    def measured(self) -> bool:
        return self.status == "accepted"


def _end_velocity(tr: Track, times, at_end: bool) -> np.ndarray:
    part = tr[-4:] if at_end else tr[:4]
    t = np.array([times[f] for f, _ in part])
    return np.array([np.polyfit(t, [getattr(c, k) for _, c in part], 1)[0] for k in ("u", "v")])


def _continues(a: Track, b: Track, times) -> bool:
    """May track `b` be the same flight as the earlier track `a`, seen again after a loss?"""
    gap = times[b[0][0]] - times[a[-1][0]]
    if not 0 < gap <= REINIT_MAX_GAP_S:
        return False
    link = np.array([b[0][1].u - a[-1][1].u, b[0][1].v - a[-1][1].v]) / gap
    speed = np.linalg.norm(link)
    for v in (_end_velocity(a, times, True), _end_velocity(b, times, False)):
        n = np.linalg.norm(v)
        if n <= 0 or speed <= 0 or float(link @ v) / (n * speed) < REINIT_MIN_COS:
            return False
        if not 1 / REINIT_MAX_SPEED_RATIO <= speed / n <= REINIT_MAX_SPEED_RATIO:
            return False
    return True


def link_segments(selection: TrackSelection, times, scale: float) -> List[Track]:
    """The selected track plus earlier / later tracks that continue it after an unobserved interval."""
    chain = [selection.track]
    pool = []
    for tr in selection.others:
        tr = [p for p in clean_track(tr, times, scale)[0] if p not in selection.excluded]
        if len(tr) >= REINIT_MIN_POINTS:
            pool.append(tr)
    for later in (True, False):
        while True:
            end = chain[-1] if later else chain[0]
            options = [t for t in pool if (_continues(end, t, times) if later else _continues(t, end, times))]
            if not options:
                break
            nearest = (min(options, key=lambda t: t[0][0]) if later else max(options, key=lambda t: t[-1][0]))
            pool.remove(nearest)
            chain = chain + [nearest] if later else [nearest] + chain
    return chain


def _run_segment(own: Dict[int, Candidate], start: int, stop: int, selection: TrackSelection,
                 cands: Candidates, times: np.ndarray, scale: float, segment: int) -> List[Record2D]:
    """One filter from initialisation until it is lost or reaches frame `stop` (exclusive)."""
    banned = set(selection.excluded)
    kf = KalmanFilter2D(own[start], times[start], scale)
    R0 = kf.measurement_noise(own[start])
    z0 = (own[start].u, own[start].v)
    records = [Record2D(start, float(times[start]), "accepted", own[start], [], z0, z0, None, (0.0, 0.0), 0.0,
                        kf.P.copy(), math.sqrt(np.trace(R0) / 2), False, "track", 0, segment)]
    median_dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    max_gap = max(MAX_PREDICT_GAP_S, 2.2 * median_dt)
    missed = 0
    for f in range(start + 1, stop):
        t = float(times[f])
        if t - kf.last_meas[2] > max_gap + 1e-9:
            break
        if not np.isfinite(t) or t <= records[-1].t:      # duplicate or backward timestamp: unusable
            records[-1].rejected += [(c, "non-increasing timestamp") for c in cands.get(f, [])]
            continue
        try:
            x_pred, P_pred = kf.predict(t)
        except KalmanNumericalError:
            break
        if kf.hits >= 3 and math.sqrt(P_pred[0, 0] + P_pred[1, 1]) > KF2D_MAX_POS_SIGMA_PX * scale:
            break
        rec = Record2D(f, t, "predicted", predicted=(float(x_pred[0]), float(x_pred[1])), segment=segment)
        chosen, gate = None, None
        mine = own.get(f)
        if mine is not None:
            try:
                g = kf.gate(mine, t)
                if g["ok"]:
                    chosen, gate, rec.source = mine, g, "track"
                else:
                    rec.rejected.append((mine, g["why"]))
            except KalmanNumericalError as exc:
                rec.rejected.append((mine, f"numerical failure: {exc}"))
        if chosen is None:
            options = []
            for c in cands.get(f, []):
                if c == mine:
                    continue
                if (f, c) in banned:
                    rec.rejected.append((c, selection.excluded[(f, c)]))
                    continue
                try:
                    g = kf.gate(c, t)
                except KalmanNumericalError as exc:
                    rec.rejected.append((c, f"numerical failure: {exc}"))
                    continue
                # off-track detections must pass the strict gate (no bounce re-initialisation)
                if g["ok"] and not g["bounce"] and g["d2"] <= KF2D_GATE_CHI2 / 2 and kf.hits >= 3:
                    options.append((association_cost(g, c), len(options), c, g))
                else:
                    rec.rejected.append((c, g["why"] or "not consistent with the track"))
            if options:
                _, _, chosen, gate = min(options, key=lambda o: o[:2])
                rec.source = "recovered"
        if chosen is not None:
            try:
                kf.update(chosen, t, gate)
            except KalmanNumericalError as exc:
                rec.rejected.append((chosen, f"numerical failure: {exc}"))
                chosen = None
        if chosen is not None:
            missed = 0
            rec.status, rec.raw = "accepted", chosen
            rec.innovation = (float(gate["y"][0]), float(gate["y"][1]))
            rec.nis = float(gate["d2"])
            rec.bounce_reset = gate["bounce"]
            rec.measurement_noise_px = math.sqrt(np.trace(gate["R"]) / 2)
            rec.filtered = (float(kf.x[0]), float(kf.x[1]))
            rec.velocity = (float(kf.x[2]), float(kf.x[3]))
            rec.covariance = kf.P.copy()
        else:
            missed += 1
            if rec.rejected:
                rec.status = "rejected"
            rec.filtered = rec.predicted
            rec.velocity = (float(x_pred[2]), float(x_pred[3])) if kf.hits >= 2 else None
            rec.covariance = P_pred
        rec.missed = missed
        records.append(rec)
    return records


def run_kalman_2d(selection: TrackSelection, cands: Candidates, times: np.ndarray,
                  scale: float) -> List[Record2D]:
    """Frame-by-frame predict / associate / update along the flight. Gaps are bridged by prediction for
    a limited time; predictions are never measurements. After a loss the filter is re-initialised on a
    later (or earlier) continuation of the flight, as a new segment."""
    chain = link_segments(selection, times, scale)
    records: List[Record2D] = []
    for k, track in enumerate(chain):
        own = {f: c for f, c in track}
        stop = chain[k + 1][0][0] if k + 1 < len(chain) else len(times)
        part = _run_segment(own, track[0][0], stop, selection, cands, times, scale, k)
        records += part
    return records


# ============================================================================
# 3-D RECONSTRUCTION  (camera ray + depth from apparent ball size)
# ============================================================================
@dataclass
class Measurement3D:
    frame: int
    t: float
    valid: bool
    reason: str = ""
    center_px: Optional[Tuple[float, float]] = None    # filtered 2-D centre used for the ray
    raw_diameter_px: Optional[float] = None
    corrected_diameter_px: Optional[float] = None
    depth_m: Optional[float] = None
    position: Optional[np.ndarray] = None
    sigma_center_px: float = 0.0
    quality_factor: float = 1.0
    depth_sigma_m: Optional[float] = None              # random (box-size noise)
    depth_sigma_systematic_m: Optional[float] = None   # box scale + focal length
    depth_quality: str = "rejected"                    # "good" | "uncertain" | "rejected"
    aspect: float = 1.0
    sys_rel: float = 0.0
    camera_xyz: Optional[np.ndarray] = None            # camera frame: x right, y down, z forward
    depth_sigma_guess: float = 0.0


def _diameter_sigma(d: float, quality_factor: float) -> float:
    return math.hypot(DIAMETER_SIGMA_PX, DIAMETER_SIGMA_REL * d) * quality_factor


@dataclass
class DiameterEstimate:
    diameter_px: float              # equivalent on-axis, distortion-free diameter (corrected for the detector)
    aspect: float
    side_blend: float               # 0 = mean of width and height ... 1 = smaller side only
    unexplained_elongation: bool    # elongated across the direction of motion (occlusion / wrong box)


def apparent_diameter(c: Candidate, camera: CameraModel,
                      velocity: Optional[Tuple[float, float]] = None) -> DiameterEstimate:
    """Robust ball diameter from the box.
    * Both sides are averaged when they agree within the expected noise (taking the smaller of two
      noisy numbers is biased low, which reads the ball as too far and too fast).
    * A clearly elongated box moves towards its smaller side (motion blur stretches the other one).
    * Lens distortion is removed from the box edges, and the off-axis stretching of a sphere's image
      is divided out, so the result obeys depth = focal * 0.0715 / diameter."""
    w, h = c.sides
    u, v = c.u, c.v
    edges = undistort_pixels([(u - w / 2, v), (u + w / 2, v), (u, v - h / 2), (u, v + h / 2), (u, v)],
                             camera.K, camera.dist)
    wi = float(np.linalg.norm(edges[1] - edges[0])) * camera.focal / camera.K[0, 0]
    hi = float(np.linalg.norm(edges[3] - edges[2])) * camera.focal / camera.K[1, 1]
    # a sphere seen at angle theta from the optical axis is stretched by 1/cos(theta) radially
    xn = (edges[4][0] - camera.K[0, 2]) / camera.K[0, 0]
    yn = (edges[4][1] - camera.K[1, 2]) / camera.K[1, 1]
    stretch2, phi = 1.0 + xn * xn + yn * yn, math.atan2(yn, xn)
    gw = math.sqrt(stretch2 * math.cos(phi) ** 2 + math.sin(phi) ** 2)
    gh = math.sqrt(stretch2 * math.sin(phi) ** 2 + math.cos(phi) ** 2)
    wi, hi = wi / gw, hi / gh
    mean = (wi + hi) / 2
    sigma = math.hypot(DIAMETER_SIGMA_PX, DIAMETER_SIGMA_REL * mean)
    lo, high = ASPECT_BLEND_SIGMAS
    blend = float(np.clip((abs(wi - hi) / sigma - lo) / (high - lo), 0.0, 1.0))
    raw = (1 - blend) * mean + blend * min(wi, hi)
    unexplained = False
    if blend > 0 and velocity is not None and math.hypot(*velocity) > 0:
        unexplained = (wi > hi) != (abs(velocity[0]) > abs(velocity[1]))
    aspect = max(w, h) / max(min(w, h), 1e-9)
    return DiameterEstimate(raw * DIAMETER_CORRECTION - BALL_BOX_PADDING_PX, float(aspect), blend, unexplained)


def flag_size_jumps(meas: Dict[int, Measurement3D]) -> float:
    """Compare every apparent size with its neighbours (1/diameter, which is proportional to depth, is
    locally linear in time; robust Theil-Sen line, the point itself left out). Abrupt changes are
    rejected. The scatter of the rest estimates the real diameter noise of this video: when it is
    larger than the model assumes, every measurement's uncertainty is inflated by that factor."""
    ms = sorted((m for m in meas.values() if m.valid), key=lambda m: m.t)
    ratios, jumps = [], []
    for i, m in enumerate(ms):
        near = [o for o in ms[max(0, i - 5):i] + ms[i + 1:i + 6] if abs(o.t - m.t) <= 0.15]
        if len(near) < 4:
            continue
        t = np.array([o.t for o in near])
        y = np.array([1.0 / o.corrected_diameter_px for o in near])
        slopes = [(y[b] - y[a]) / (t[b] - t[a]) for a, b in itertools.combinations(range(len(t)), 2)
                  if t[b] != t[a]]
        slope = float(np.median(slopes)) if slopes else 0.0
        expected_inv = float(np.median(y - slope * (t - m.t)))
        if expected_inv <= 0:
            continue
        expected = 1.0 / expected_inv
        diff = m.corrected_diameter_px - expected
        sigma = _diameter_sigma(expected, m.quality_factor) * math.sqrt(1.0 + 1.5 / len(near))
        ratios.append(abs(diff) / sigma)
        if abs(diff) > SIZE_JUMP_SIGMAS * sigma and abs(diff) > SIZE_JUMP_MIN_REL * expected:
            jumps.append((m, diff, expected))
    for m, diff, expected in jumps:
        m.valid, m.depth_quality = False, "rejected"
        m.reason = (f"abrupt apparent-size change: {m.corrected_diameter_px:.1f} px where neighbouring "
                    f"frames give {expected:.1f} px")
    inflation = 1.0
    if len(ratios) >= 8:
        inflation = float(np.clip(1.4826 * np.median(ratios), 1.0, SIZE_NOISE_MAX_INFLATION))
    if inflation > 1.0:
        for m in ms:
            m.quality_factor *= inflation
            if m.valid:
                _set_depth_uncertainty(m, m.sys_rel)
    return inflation


def _set_depth_uncertainty(m: Measurement3D, sys_rel: float) -> None:
    rel = _diameter_sigma(m.corrected_diameter_px, m.quality_factor) / m.corrected_diameter_px
    m.sys_rel = sys_rel
    m.depth_sigma_m = float(m.depth_m * rel)
    m.depth_sigma_systematic_m = float(m.depth_m * sys_rel)
    m.depth_quality = "good" if rel <= GOOD_DIAMETER_REL_SIGMA else "uncertain"


def depth_systematic_rel(camera: CameraModel) -> float:
    """Relative depth error common to ALL frames: detector box scale and focal length."""
    diam = DIAMETER_SYSTEMATIC_REL_CALIBRATED if DIAMETER_CORRECTION_CALIBRATED else DIAMETER_SYSTEMATIC_REL
    return math.hypot(diam, camera.focal_rel_std)


def measurement_covariance(meas: Measurement3D, camera: CameraModel, depth_ref: float) -> np.ndarray:
    """Full 3x3 world covariance. Depth noise acts along the viewing ray, so X, Y, Z are correlated.
    `depth_ref` is the EXPECTED depth (not this noisy measurement) to avoid favouring near readings."""
    xn, yn = camera.normalized(*meas.center_px)
    d_exp = camera.focal * BALL_DIAMETER_M / depth_ref
    sigma_depth = depth_ref * _diameter_sigma(d_exp, meas.quality_factor) / d_exp
    J = np.array([[xn, depth_ref, 0.0], [yn, 0.0, depth_ref], [1.0, 0.0, 0.0]])
    S = np.diag([sigma_depth ** 2, (meas.sigma_center_px / camera.K[0, 0]) ** 2,
                 (meas.sigma_center_px / camera.K[1, 1]) ** 2])
    M = _FLIP_Y @ camera.R.T
    cov = M @ J @ S @ J.T @ M.T
    return (cov + cov.T) / 2 + np.eye(3) * 1e-6


def reconstruct_measurement(rec: Record2D, camera: CameraModel) -> Measurement3D:
    """One accepted 2-D record -> one 3-D measurement (or an explicit reason why there is none).
    pixel -> ray (intrinsics, distortion removed) -> camera-space point at the size-based depth ->
    world point (validated pose). The RAW detection centre is used: the 2-D filter only decides which
    detection is the ball. Feeding its time-correlated output to the 3-D filter would count the same
    information twice and report too small an uncertainty."""
    out = Measurement3D(rec.frame, rec.t, False)
    if not rec.measured or rec.raw is None:
        out.reason = "no accepted 2-D detection"
        return out
    c = rec.raw
    u, v = c.u, c.v
    est = apparent_diameter(c, camera, rec.velocity)
    d = est.diameter_px
    out.center_px, out.corrected_diameter_px, out.aspect = (u, v), d, est.aspect
    out.raw_diameter_px = float(sum(c.sides) / 2)
    out.sigma_center_px = float(rec.measurement_noise_px)
    expected_noise = math.hypot(DIAMETER_SIGMA_PX, DIAMETER_SIGMA_REL * max(d, 0.0))
    out.quality_factor = ((1.0 + (1.0 - min(max(c.conf, 0.0), 1.0))) * (1.0 + est.side_blend)
                          * (1.5 if est.unexplained_elongation else 1.0)
                          * min(max(1.0, c.size_spread / expected_noise), 2.0))
    if c.conf < max(MIN_CONF, MIN_DEPTH_CONF):
        out.reason = "detection confidence too low for depth estimation"
    elif est.aspect > MAX_BALL_ASPECT:
        out.reason = f"unrealistic box aspect ratio {est.aspect:.2f}: diameter unreliable"
    elif c.truncated:
        out.reason = "ball box touches the search-ROI border: diameter unreliable"
    elif not np.isfinite(d) or d < MIN_BALL_DIAMETER_PX:
        out.reason = f"ball too small for depth estimation ({d:.1f} px)"
    elif _diameter_sigma(d, out.quality_factor) / d > MAX_DIAMETER_REL_SIGMA:
        out.reason = "diameter uncertainty too large: depth unreliable"
    if out.reason:
        return out
    depth = camera.focal * BALL_DIAMETER_M / d
    if not MIN_DEPTH_M <= depth <= MAX_DEPTH_M:
        out.reason = f"implausible depth {depth:.1f} m"
        return out
    xn, yn = camera.normalized(u, v)
    out.camera_xyz = depth * np.array([xn, yn, 1.0])
    pos = camera.camera_to_world(out.camera_xyz)
    if not np.all(np.isfinite(pos)):
        out.reason = "non-finite reconstruction"
        return out
    sig_y = math.sqrt(measurement_covariance(out, camera, depth)[1, 1])
    out.depth_sigma_guess = depth * _diameter_sigma(d, out.quality_factor) / d
    if pos[1] < -GROUND_PENETRATION_TOL_M - 3 * sig_y:
        out.reason = f"reconstructed {-pos[1]:.1f} m below the pitch"
    elif abs(pos[0]) > MAX_LATERAL_M:
        out.reason = f"reconstructed {abs(pos[0]):.1f} m to the side of the pitch"
    elif pos[1] > MAX_HEIGHT_M + 3 * sig_y:
        out.reason = f"reconstructed {pos[1]:.1f} m above the pitch"
    elif not Z_BOUNDS_M[0] - 3 * out.depth_sigma_guess <= pos[2] <= Z_BOUNDS_M[1] + 3 * out.depth_sigma_guess:
        out.reason = f"reconstructed at Z = {pos[2]:.1f} m, outside the pitch"
    else:
        out.valid, out.depth_m, out.position = True, float(depth), pos
        _set_depth_uncertainty(out, depth_systematic_rel(camera))
    return out


CHI2_3_99, CHI2_3_MEDIAN = 11.34, 2.366


def validate_reconstruction(measurements: Sequence[Measurement3D], camera: CameraModel) -> Dict[str, Any]:
    """Gate between reconstruction and filtering, independent of the Kalman filters: do the RAW 3-D
    points describe one physically possible flight within their own uncertainties? A robust quadratic
    per axis (which allows gravity, drag and swing) is fitted with the full covariances."""
    seen = [m for m in measurements if m.center_px is not None]
    good = [m for m in seen if m.valid]
    out: Dict[str, Any] = dict(passed=False, reason="", n_detections=len(seen), n_valid=len(good),
                               valid_fraction=len(good) / max(len(seen), 1), inlier_fraction=None,
                               reduced_chi2=None, residual_rms_m=None)
    if len(good) < MIN_PRE_BOUNCE_POINTS:
        out["reason"] = f"only {len(good)} usable 3-D points (need {MIN_PRE_BOUNCE_POINTS})"
        return out
    if out["valid_fraction"] < RECON_MIN_VALID_FRACTION:
        why = defaultdict(int)
        for m in seen:
            if not m.valid:
                why[m.reason.split(":")[0]] += 1
        out["reason"] = (f"only {100 * out['valid_fraction']:.0f}% of detections give a usable depth (mostly: "
                         f"{max(why, key=why.get)})")
        return out
    t = np.array([m.t for m in good])
    t = t - t.mean()
    depths = np.array([m.depth_m for m in good])
    P = np.array([m.position for m in good])
    white = []
    for i, m in enumerate(good):
        ref = float(np.median(depths[max(0, i - 3):i + 4]))
        white.append(np.linalg.inv(np.linalg.cholesky(measurement_covariance(m, camera, ref))))
    basis = np.c_[np.ones_like(t), t, t ** 2]
    weight = np.ones(len(good))
    for _ in range(8):
        A = np.vstack([w * (W @ np.kron(np.eye(3), b[None, :])) for w, W, b in zip(np.sqrt(weight), white, basis)])
        y = np.concatenate([w * (W @ p) for w, W, p in zip(np.sqrt(weight), white, P)])
        coef = np.linalg.lstsq(A, y, rcond=None)[0].reshape(3, 3)
        res = P - basis @ coef.T
        d2 = np.array([float(np.sum((W @ r) ** 2)) for W, r in zip(white, res)])
        weight = np.minimum(1.0, 6.25 / np.maximum(d2, 1e-9))
    inlier = d2 <= CHI2_3_99
    out.update(inlier_fraction=float(inlier.mean()), reduced_chi2=float(np.median(d2) / CHI2_3_MEDIAN),
               residual_rms_m=float(np.sqrt(np.mean(np.sum(res[inlier] ** 2, axis=1)))) if inlier.any() else None)
    if out["inlier_fraction"] < RECON_MIN_INLIER_FRACTION:
        out["reason"] = f"only {100 * out['inlier_fraction']:.0f}% of 3-D points fit one flight path"
    elif out["reduced_chi2"] > RECON_MAX_REDUCED_CHI2:
        out["reason"] = f"3-D scatter far exceeds the stated uncertainty (reduced chi2 {out['reduced_chi2']:.1f})"
    else:
        out["passed"] = True
    return out


def ground_ray_point(camera: CameraModel, u: float, v: float, height: float
                     ) -> Optional[Tuple[np.ndarray, float]]:
    """(world point, camera depth) where the ray of a pixel crosses the plane Y = height."""
    origin = camera.center
    direction = camera.point_at_depth(u, v, 1.0) - origin
    if direction[1] >= -1e-6:
        return None
    s = (height - origin[1]) / direction[1]
    return (origin + s * direction, float(s)) if s > 0 else None


def check_ground_contact(rec2d: List[Record2D], rec3d: List[Record3D], bounce: Optional[BounceResult],
                         cal: Calibration, camera: CameraModel) -> Dict[str, Any]:
    """Independent check of the size-based depth. At the bounce the ball is known to be on the ground,
    so its camera ray fixes the depth WITHOUT using the ball size. The size-based 3-D track is carried
    to that instant and compared. It is only a check: nothing is rescaled from it."""
    out: Dict[str, Any] = dict(status="unavailable", reason="no confirmed bounce")
    est = [r for r in rec3d if r.measured and r.smoothed is not None]
    if bounce is None or bounce.status != "detected" or bounce.t is None or len(est) < 3:
        return out
    acc = [r for r in rec2d if r.measured]
    before = [r for r in acc if r.t < bounce.t - BOUNCE_GUARD_S][-7:]
    after = [r for r in acc if r.t > bounce.t + BOUNCE_GUARD_S][:6]
    if len(before) < 4 or len(after) < 3:
        out["reason"] = "too few detections around the bounce to locate the contact pixel"
        return out
    scale = resolution_scale(*cal.image_size) if cal.image_size[0] else 1.0
    t0 = bounce.t
    dt = float(np.median(np.diff([r.t for r in acc])))

    def fit(rows, key, deg):
        t = np.array([r.t for r in rows]) - t0
        y = np.array([getattr(r.raw, key) for r in rows])
        c = np.polyfit(t, y, deg)
        sig = max(BOUNCE_NOISE_FLOOR_PX * scale / 2,
                  math.sqrt(float(np.sum((y - np.polyval(c, t)) ** 2)) / max(len(t) - deg - 1, 1)))
        return c, t, sig
    pre_v, t_pre, sig_v = fit(before, "v", 2)
    post_v, _, _ = fit(after, "v", 2 if len(after) >= 5 else 1)
    window = max(2.0 * dt, 0.03)
    grid = np.linspace(-window, window, 801)
    diff = np.polyval(pre_v, grid) - np.polyval(post_v, grid)
    cross = [grid[i] for i in range(len(grid) - 1) if diff[i] == 0 or diff[i] * diff[i + 1] < 0]
    tc, sig_t = (min(cross, key=abs), 0.25 * dt) if cross else (0.0, dt)
    vc = float(np.polyval(pre_v, tc))
    pre_u, _, _ = fit(before, "u", 1)
    uc = float(np.polyval(pre_u, tc))
    A = np.vander(t_pre, 3)
    a = np.array([tc * tc, tc, 1.0])
    rate = float(np.polyval(np.polyder(pre_v), tc))
    sig_pix = math.sqrt(sig_v ** 2 * float(a @ np.linalg.pinv(A.T @ A) @ a) + (rate * sig_t) ** 2
                        + (cal.reprojection_rms_px or 0.0) ** 2)
    hit = ground_ray_point(camera, uc, vc, BALL_DIAMETER_M / 2)
    lo, hi = (ground_ray_point(camera, uc, vc + s * sig_pix, BALL_DIAMETER_M / 2) for s in (-1, 1))
    if hit is None or lo is None or hi is None:
        out["reason"] = "the contact pixel does not intersect the ground"
        return out
    last = est[-1]
    state, cov = KalmanFilter3D.propagate(last.smoothed, last.smoothed_cov, t0 + tc - last.t)
    z_size = float(camera.to_camera(state[:3])[0, 2])
    axis = camera.world_to_camera_rotation[2]
    # the filter's covariance rests on the assumed box noise; rescale it to the depth scatter that
    # this video actually shows (never below GROUND_CONTACT_MIN_SCATTER of the model)
    normed = [abs(float(axis @ (r.raw - r.smoothed[:3]))) / math.sqrt(float(axis @ r.R @ axis)) for r in est]
    scatter = float(np.clip(1.4826 * np.median(normed), GROUND_CONTACT_MIN_SCATTER, SIZE_NOISE_MAX_INFLATION))
    sig_size = scatter * math.sqrt(max(float(axis @ cov[:3, :3] @ axis), 0.0))
    z_ground, sig_ground = hit[1], abs(hi[1] - lo[1]) / 2
    ratio = z_size / z_ground
    sigma = ratio * math.hypot(sig_size / z_size, sig_ground / z_ground)
    out.update(reason="", contact_time_s=t0 + tc, contact_pixel=(uc, vc), ground_point_xyz_m=hit[0],
               depth_from_ground_m=z_ground, depth_from_size_m=z_size, ratio=ratio, ratio_sigma=sigma,
               depth_scatter_vs_model=scatter,
               tolerance=max(GROUND_CONTACT_MIN_TOL, 3 * sigma))
    if sigma > GROUND_CONTACT_MAX_SIGMA:
        out.update(status="inconclusive", reason=f"comparison too noisy (+/-{100 * sigma:.1f}%)")
    elif abs(ratio - 1) > out["tolerance"]:
        out.update(status="inconsistent",
                   reason=f"ball-size depth is {100 * (ratio - 1):+.1f}% from the ground-contact depth: check "
                          "the ball-size calibration, intrinsics and pitch landmarks")
    else:
        out.update(status="consistent")
    return out


# ============================================================================
# 3-D KALMAN FILTER  (gravity) + RTS SMOOTHER
# ============================================================================
H_3D = np.hstack([np.eye(3), np.zeros((3, 3))])


class KalmanFilter3D:
    """State [X, Y, Z, Vx, Vy, Vz]; Y is height (up), so gravity acts as -g on Y."""

    def __init__(self, position: np.ndarray, R: np.ndarray, t: float, drag: Optional[float] = None):
        self.drag = DRAG_COEFF_PER_M if drag is None else float(drag)
        self.x = np.r_[np.asarray(position, float), 0.0, 0.0, 0.0]
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = R
        self.P[3:, 3:] = np.eye(3) * KF3D_INIT_VEL_SIGMA ** 2
        self.t = float(t)

    @staticmethod
    def transition(dt: float, v_ref: Optional[np.ndarray] = None, drag: Optional[float] = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """x' = F x + u for acceleration a(v) = gravity - k |v| v, linearised about the velocity `v_ref`
        (exact at v = v_ref; pure gravity when v_ref is None or k = 0)."""
        drag = DRAG_COEFF_PER_M if drag is None else drag
        v = np.zeros(3) if v_ref is None else np.asarray(v_ref, float)
        speed = float(np.linalg.norm(v))
        if speed > MAX_BALL_SPEED_MS:                       # never linearise about an impossible speed
            v, speed = v * (MAX_BALL_SPEED_MS / speed), MAX_BALL_SPEED_MS
        accel = np.array([0.0, -GRAVITY_MS2, 0.0]) - drag * speed * v
        jac = -drag * (speed * np.eye(3) + np.outer(v, v) / speed) if speed > 0 else np.zeros((3, 3))
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3) + 0.5 * dt ** 2 * jac
        F[3:, 3:] = np.eye(3) + dt * jac
        base = np.r_[0.0, 0.0, 0.0, v]
        exact = np.r_[v * dt + 0.5 * accel * dt ** 2, v + accel * dt]
        return F, exact - F @ base

    @staticmethod
    def propagate(x: np.ndarray, P: np.ndarray, dt: float, drag: Optional[float] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
        """State and covariance carried over dt (either sign) with the motion model."""
        F, u = KalmanFilter3D.transition(dt, x[3:], drag)
        return kalman_predict(x, P, F, white_accel_Q(abs(dt), KF3D_ACCEL_PSD), u)

    def predict(self, t: float, v_ref: Optional[np.ndarray] = None) -> np.ndarray:
        """Advance the filter to time t. Returns the transition matrix used."""
        dt = float(t) - self.t
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("3-D Kalman needs strictly increasing time")
        F, u = self.transition(dt, self.x[3:] if v_ref is None else v_ref, self.drag)
        self.x, self.P = kalman_predict(self.x, self.P, F, white_accel_Q(dt, KF3D_ACCEL_PSD), u)
        self.t = float(t)
        return F

    def innovation(self, z, R):
        return kalman_innovation(self.x, self.P, z, H_3D, R)

    def update(self, z, R) -> None:
        self.x, self.P = kalman_update(self.x, self.P, np.asarray(z, float), H_3D, R)


@dataclass
class Record3D:
    frame: int
    t: float
    status: str                               # "measured" | "predicted" | "rejected" | "invalid"
    reason: str = ""
    raw: Optional[np.ndarray] = None
    R: Optional[np.ndarray] = None
    predicted: Optional[np.ndarray] = None    # prior state (6,)
    predicted_cov: Optional[np.ndarray] = None
    filtered: Optional[np.ndarray] = None     # posterior state (6,)
    filtered_cov: Optional[np.ndarray] = None
    smoothed: Optional[np.ndarray] = None
    smoothed_cov: Optional[np.ndarray] = None
    nis: Optional[float] = None
    F: Optional[np.ndarray] = None            # transition from the previous record
    gain: Optional[np.ndarray] = None         # RTS smoother gain towards the next record
    segment: int = 0                          # increases every time the filter is re-initialised
    missed: int = 0                           # consecutive frames without an accepted measurement
    velocity_initialized: bool = False        # at least 3 accepted measurements so far

    @property
    def measured(self) -> bool:
        return self.status == "measured"

    def state(self, source: str) -> Optional[np.ndarray]:
        return self.smoothed if source == "smoothed" else self.filtered

    def cov(self, source: str) -> Optional[np.ndarray]:
        return self.smoothed_cov if source == "smoothed" else self.filtered_cov

    @property
    def confidence(self) -> float:
        P = self.smoothed_cov if self.smoothed_cov is not None else self.filtered_cov
        if P is None or not self.measured:
            return 0.0
        return float(1.0 / (1.0 + math.sqrt(max(np.trace(P[:3, :3]), 0.0))))


def _filter_pass(frames: List[Tuple[int, float, Measurement3D]], covs: Dict[int, np.ndarray],
                 start: int, max_gap: float, outliers: frozenset = frozenset(),
                 drag: Optional[float] = None, v_ref: Optional[Dict[int, np.ndarray]] = None
                 ) -> Tuple[List[Record3D], int, float]:
    f0, t0, m0 = frames[start]
    kf = KalmanFilter3D(m0.position, covs[f0], t0, drag)
    first = Record3D(f0, t0, "measured", raw=m0.position, R=covs[f0], filtered=kf.x.copy(),
                     filtered_cov=kf.P.copy(), predicted=kf.x.copy(), predicted_cov=kf.P.copy(), nis=0.0)
    records = [first]
    n_acc, nis_sum = 1, 0.0
    last_t, last_pos, last_R = t0, m0.position, covs[f0]
    v_ref = v_ref or {}
    missed = 0
    for f, t, m in frames[start + 1:]:
        if t - last_t > max_gap + 1e-9:
            break
        if not np.isfinite(t) or t <= kf.t:                      # unusable timestamp
            continue
        try:
            F = kf.predict(t, v_ref.get(records[-1].frame))
        except KalmanNumericalError:
            break
        if n_acc >= 3 and math.sqrt(max(np.trace(kf.P[:3, :3]), 0)) > KF3D_MAX_POS_SIGMA_M:
            break
        rec = Record3D(f, t, "predicted", predicted=kf.x.copy(), predicted_cov=kf.P.copy(), F=F)
        if not m.valid:
            if m.center_px is not None:
                rec.status, rec.reason = "invalid", m.reason
        else:
            R = covs[f]
            rec.raw, rec.R = m.position, R
            _, _, d2 = kf.innovation(m.position, R)
            rec.nis = d2
            spread = 4.0 * math.sqrt(max(np.linalg.eigvalsh(R + last_R)[-1], 0.0))
            if f in outliers:
                rec.status, rec.reason = "rejected", "inconsistent with the smoothed trajectory"
            elif np.linalg.norm(m.position - last_pos) > MAX_BALL_SPEED_MS * (t - last_t) + spread:
                rec.status, rec.reason = "rejected", "physically impossible displacement"
            elif d2 > KF3D_GATE_CHI2:
                rec.status, rec.reason = "rejected", f"outside Mahalanobis gate (d2={d2:.1f})"
            else:
                try:
                    kf.update(m.position, R)
                except KalmanNumericalError as exc:
                    rec.status, rec.reason = "rejected", f"numerical failure: {exc}"
                else:
                    rec.status = "measured"
                    n_acc += 1
                    nis_sum += d2
                    last_t, last_pos, last_R = t, m.position, R
        missed = 0 if rec.status == "measured" else missed + 1
        rec.missed, rec.velocity_initialized = missed, n_acc >= 3
        rec.filtered, rec.filtered_cov = kf.x.copy(), kf.P.copy()
        records.append(rec)
    return records, n_acc, nis_sum / max(n_acc - 1, 1)


def rts_smooth(records: List[Record3D]) -> None:
    """Fixed-interval (Rauch-Tung-Striebel) smoother up to the last accepted measurement. It is the
    same Kalman model run with ALL measurements, so it adds no lag and no second smoothing stage."""
    last = max(i for i, r in enumerate(records) if r.measured)
    for i, r in enumerate(records):
        if i >= last:
            r.smoothed, r.smoothed_cov = r.filtered.copy(), r.filtered_cov.copy()
    for i in range(last - 1, -1, -1):
        r, nxt = records[i], records[i + 1]
        try:
            G = np.linalg.solve(nxt.predicted_cov.T, (r.filtered_cov @ nxt.F.T).T).T
        except np.linalg.LinAlgError:
            G = r.filtered_cov @ nxt.F.T @ np.linalg.pinv(nxt.predicted_cov)
        r.gain = G
        r.smoothed = r.filtered + G @ (nxt.smoothed - nxt.predicted)
        P = r.filtered_cov + G @ (nxt.smoothed_cov - nxt.predicted_cov) @ G.T
        r.smoothed_cov = (P + P.T) / 2


def smoothed_cross_covariance(records: List[Record3D], i: int, j: int) -> np.ndarray:
    """Cov(x_i, x_j | all data) for i < j."""
    C = records[j].smoothed_cov.copy()
    for k in range(j - 1, i - 1, -1):
        C = records[k].gain @ C
    return C


def smoothed_residual_distance(r: Record3D) -> float:
    """Mahalanobis^2 of an ACCEPTED measurement against the smoothed path (covariance R - H P_s H')."""
    res = r.raw - r.smoothed[:3]
    C = r.R - r.smoothed_cov[:3, :3]
    w, V = np.linalg.eigh((C + C.T) / 2)
    w = np.maximum(w, 0.05 * np.linalg.eigvalsh(r.R)[0])
    return float(np.sum((V.T @ res) ** 2 / w))


def diameter_residual_sigmas(m: Measurement3D, camera: CameraModel, position: np.ndarray) -> float:
    """How many sigmas the observed ball size is from the size expected at `position`. The pixel
    noise is closest to Gaussian here, so this catches wrong boxes that a depth gate lets through."""
    depth = max(float(camera.to_camera(position)[0, 2]), MIN_DEPTH_M)
    expected = camera.focal * BALL_DIAMETER_M / depth
    return abs(m.corrected_diameter_px - expected) / _diameter_sigma(expected, m.quality_factor)


def _smooth_segment(frames: List[Tuple[int, float, Measurement3D]], camera: CameraModel, max_gap: float,
                    drag: Optional[float]) -> List[Record3D]:
    """Filter + smoother for the first continuous piece of `frames`. Pass 1 weights each point by the
    locally typical depth and linearises drag at the filter's own velocity; pass 2 uses the pass-1
    smoothed depth and velocity. The forward gate is weak while the velocity is still unknown, so each
    pass also removes (one at a time) accepted points that disagree with the smoothed path."""
    by_meas = {f: m for f, _, m in frames}
    valid_idx = [i for i, (_, _, m) in enumerate(frames) if m.valid]
    # only the points of this continuous piece may vote on starting points and typical depth
    end = 1
    while end < len(valid_idx) and frames[valid_idx[end]][1] - frames[valid_idx[end - 1]][1] <= max_gap + 1e-9:
        end += 1
    valid_idx = valid_idx[:end]
    if len(valid_idx) < 2:
        return []
    depths = np.array([frames[i][2].depth_m for i in valid_idx])
    depth_ref = {frames[i][0]: float(np.median(depths[max(0, k - 3):k + 4])) for k, i in enumerate(valid_idx)}
    records: List[Record3D] = []
    v_ref: Dict[int, np.ndarray] = {}
    for _ in range(3):
        covs = defaultdict(lambda: np.eye(3) * 1e4)
        covs.update({frames[i][0]: measurement_covariance(frames[i][2], camera, depth_ref[frames[i][0]])
                     for i in valid_idx})
        for f, _, m in frames:                    # later points reached by the filter after a short gap
            if m.valid and f not in covs:
                covs[f] = measurement_covariance(m, camera, depth_ref.get(f, m.depth_m))
        outliers: set = set()
        while True:
            runs = []
            starts = [i for i in valid_idx if frames[i][0] not in outliers][:KF3D_INIT_TRIES]
            for k, start in enumerate(starts):
                recs, n_acc, nis = _filter_pass(frames, covs, start, max_gap, frozenset(outliers), drag, v_ref)
                runs.append((-n_acc, nis > 6.0, k, recs))
            records = min(runs, key=lambda r: r[:3])[3]
            rts_smooth(records)
            scored = [(max(smoothed_residual_distance(r) / KF3D_GATE_CHI2,
                           (diameter_residual_sigmas(by_meas[r.frame], camera, r.smoothed[:3])
                            / DIAMETER_GATE_SIGMA) ** 2), r.frame) for r in records if r.measured]
            if len(scored) <= 4 or len(outliers) >= 0.3 * len(valid_idx):
                break
            worst, frame = max(scored)
            if worst <= 1.0:
                break
            outliers.add(frame)
        for r in records:
            if r.smoothed is not None:
                v_ref[r.frame] = r.smoothed[3:].copy()
                z = float(camera.to_camera(r.smoothed[:3])[0, 2])
                depth_ref[r.frame] = float(np.clip(z, MIN_DEPTH_M, MAX_DEPTH_M))
    return records


def run_kalman_3d(measurements: List[Measurement3D], camera: CameraModel,
                  drag: Optional[float] = None) -> List[Record3D]:
    """`measurements` must be in time order (one per 2-D record, valid or not). When the track is lost
    (long gap or too uncertain) the filter is re-initialised on the following measurements as a new
    `segment`; nothing is carried or interpolated across the unobserved interval."""
    frames = [(m.frame, m.t, m) for m in measurements]
    if sum(m.valid for m in measurements) < 2:
        return []
    ts = np.array([t for _, t, _ in frames])
    steps = np.diff(ts)
    steps = steps[steps > 0]
    med_dt = float(np.median(steps)) if len(steps) else 1 / 30
    max_gap = max(MAX_PREDICT_GAP_S, 2.2 * med_dt)
    out: List[Record3D] = []
    rest, segment = frames, 0
    while sum(m.valid for _, _, m in rest) >= 2:
        first_valid = next(i for i, (_, _, m) in enumerate(rest) if m.valid)
        records = _smooth_segment(rest, camera, max_gap, drag)
        if not records or sum(r.measured for r in records) < 2:
            f, t, m = rest[first_valid]
            out.append(Record3D(f, t, "rejected", "isolated measurement: no 3-D track could be started",
                                raw=m.position, segment=segment))
            rest = rest[first_valid + 1:]
            continue
        for r in records:
            r.segment = segment
        done = {r.frame for r in records}
        out += [Record3D(f, t, "rejected", "excluded at filter initialisation", raw=m.position, segment=segment)
                for f, t, m in rest if m.valid and f not in done and t < records[0].t]
        out += records
        rest = [x for x in rest if x[1] > records[-1].t]
        segment += 1
    if segment and sum(m.valid for _, _, m in rest) == 1:
        f, t, m = next(x for x in rest if x[2].valid)
        out.append(Record3D(f, t, "rejected", "after the 3-D track was lost", raw=m.position, segment=segment))
    return sorted(out, key=lambda r: r.t)


# ============================================================================
# BOUNCE DETECTION
# ============================================================================
@dataclass
class BounceResult:
    status: str = "not_detected"            # "detected" | "uncertain" | "not_detected"
    frame: Optional[int] = None             # first frame at / after ground contact
    t: Optional[float] = None
    kink_px_s: Optional[float] = None
    z_score: Optional[float] = None
    height_m: Optional[float] = None
    height_sigma_m: Optional[float] = None
    evidence: str = ""


def _lsq(A: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    return c, float(np.sum((y - A @ c) ** 2))


def _weighted_polyfit(t, y, sig, deg) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted least squares with known sigmas -> (coefficients [c0..], covariance)."""
    A = np.vander(np.asarray(t, float), deg + 1, increasing=True) / np.asarray(sig)[:, None]
    cov = np.linalg.pinv(A.T @ A)
    return cov @ A.T @ (np.asarray(y) / np.asarray(sig)), cov


def detect_bounce(records: List[Record2D], meas: Dict[int, Measurement3D], camera: Optional[CameraModel],
                  scale: float) -> BounceResult:
    """First bounce of the track. Each continuously observed segment is searched on its own: a velocity
    step fitted across an unobserved interval would be meaningless."""
    res = BounceResult()
    for segment in sorted({r.segment for r in records}):
        res = _first_bounce([r for r in records if r.segment == segment], meas, camera, scale)
        if res.t is not None:
            break
    return res


def _first_bounce(records: List[Record2D], meas: Dict[int, Measurement3D], camera: Optional[CameraModel],
                  scale: float) -> BounceResult:
    """A later, stronger kink (bat, pad, second bounce) must not hide an earlier one, so the part
    before each detection is searched again."""
    res = _strongest_bounce(records, meas, camera, scale)
    while res.t is not None:
        earlier = [r for r in records if r.t < res.t - BOUNCE_GUARD_S]
        sub = _strongest_bounce(earlier, meas, camera, scale)
        if sub.status != "detected" or sub.t is None or sub.t >= res.t:
            break
        res = sub
    if res.t is not None:
        res.frame = next((r.frame for r in records if r.t >= res.t - 1e-9), records[-1].frame)
    return res


def _strongest_bounce(records: List[Record2D], meas: Dict[int, Measurement3D], camera: Optional[CameraModel],
                      scale: float) -> BounceResult:
    """A bounce is an abrupt upward change of vertical velocity: in the image, v(t) follows a smooth
    quadratic plus a negative slope step. It must beat a smooth cubic and be statistically significant;
    the reconstructed height then has to be compatible with ground contact."""
    acc = [r for r in records if r.measured]
    res = BounceResult()
    if len(acc) >= 6:
        t = np.array([r.t for r in acc])
        v = np.array([r.raw.v for r in acc])
        tau = t - t.mean()
        n = len(t)
        # low-confidence / blurred detections (larger measurement noise) count for less
        noise = np.array([r.measurement_noise_px or 1.0 for r in acc])
        w = np.clip(np.median(noise) / noise, 0.25, 1.0)
        # perspective makes v(t) curve more strongly near the camera: a cubic base places the step
        # accurately when there are enough points
        order = 4 if n >= 10 else 3
        base = np.vander(tau, order, increasing=True)
        _, rss_smooth = _lsq(np.vander(tau, 4, increasing=True) * w[:, None], v * w)
        best = None
        for i in range(2, n - 1):
            for frac in np.arange(8) / 8:
                tb = tau[i] + frac * (tau[i + 1] - tau[i])
                A = np.c_[base, np.maximum(0.0, tau - tb)]
                if (tau > tb).sum() < 1 or np.linalg.matrix_rank(A) < order + 1:
                    continue
                c, rss = _lsq(A * w[:, None], v * w)
                if c[-1] < 0 and (best is None or rss < best[0]):
                    best = (rss, tb, c, A)
        if best is not None:
            rss, tb, c, A = best
            sigma = max(BOUNCE_NOISE_FLOOR_PX * scale, math.sqrt(rss / max(n - order - 1, 1)))
            Aw = A * w[:, None]
            z = float(-c[-1] / (sigma * math.sqrt(np.linalg.pinv(Aw.T @ Aw)[order, order])))
            strong = -c[-1] >= BOUNCE_MIN_KINK_PX_S * scale and rss < 0.8 * rss_smooth
            if strong and z >= BOUNCE_Z_SCORE_WEAK:
                t_b = float(tb + t.mean())
                n_after = int((t >= t_b).sum())
                n_before = n - n_after
                res = BounceResult("uncertain", t=t_b, kink_px_s=float(c[-1]), z_score=z,
                                   evidence="image vertical-velocity step")
                if z >= BOUNCE_Z_SCORE and n_after >= BOUNCE_MIN_POINTS_AFTER and n_before >= 3:
                    res.status = "detected"
                else:
                    res.evidence += f" (weak: z={z:.1f}, {n_after} point(s) after)"

        if res.t is None:
            # bounce right at the end of the track: too few later points for a step fit, so test
            # whether the last one or two points jump upward from the path before them
            for k in (2, 1):
                if n - k < 6:
                    continue
                A = np.vander(tau[:-k], 4 if n - k >= 8 else 3, increasing=True)
                c, rss = _lsq(A, v[:-k])
                sigma = max(BOUNCE_NOISE_FLOOR_PX * scale, math.sqrt(rss / max(len(A) - A.shape[1], 1)))
                B = np.vander(tau[-k:], A.shape[1], increasing=True)
                lever = np.einsum("ij,jk,ik->i", B, np.linalg.pinv(A.T @ A), B)
                z = -(v[-k:] - B @ c) / (sigma * np.sqrt(1.0 + lever))
                if np.all(z >= BOUNCE_Z_SCORE_WEAK) and z.max() >= BOUNCE_Z_SCORE:
                    res = BounceResult("uncertain", t=float((t[-k - 1] + t[-k]) / 2), z_score=float(z.max()),
                                       evidence=f"last {k} point(s) jump upward from the preceding path")
                    break

    pts = [meas[r.frame] for r in acc if r.frame in meas and meas[r.frame].valid]
    if camera is not None and len(pts) >= 4:
        sig = [math.sqrt(measurement_covariance(m, camera, m.depth_m)[1, 1]) for m in pts]
        if res.t is not None:
            before = [(m, s) for m, s in zip(pts, sig) if m.t <= res.t][-6:]
            if len(before) >= 3:
                tt = [m.t - res.t for m, _ in before]
                yy = [m.position[1] + 0.5 * GRAVITY_MS2 * (m.t - res.t) ** 2 for m, _ in before]
                c, cov = _weighted_polyfit(tt, yy, [s for _, s in before], 1)
                res.height_m, res.height_sigma_m = float(c[0]), float(math.sqrt(max(cov[0, 0], 0)))
                if res.height_m > BALL_DIAMETER_M / 2 + max(BOUNCE_MAX_HEIGHT_M, 2 * res.height_sigma_m):
                    res.status = "uncertain"
                    res.evidence += f"; reconstructed height {res.height_m:.1f} m does not support ground contact"
                else:
                    res.evidence += f"; 3-D height at contact {res.height_m:.2f} +/- {res.height_sigma_m:.2f} m"
        else:
            # no image evidence: does a free-flight fit run into the ground inside the observed span?
            t0 = pts[0].t
            tt = np.array([m.t - t0 for m in pts])
            yy = [m.position[1] + 0.5 * GRAVITY_MS2 * (m.t - t0) ** 2 for m in pts]
            c, cov = _weighted_polyfit(tt, yy, sig, 1)
            for k, x in enumerate(tt):
                a = np.array([1.0, x])
                height = float(a @ c - 0.5 * GRAVITY_MS2 * x ** 2)
                err = float(math.sqrt(max(a @ cov @ a, 0)))
                if height < -(GROUND_PENETRATION_TOL_M + 2 * err):
                    res = BounceResult("uncertain", t=float(pts[k].t), height_m=height, height_sigma_m=err,
                                       evidence="3-D free-flight fit reaches below ground without image evidence")
                    break
    elif camera is None and res.status != "not_detected":
        res.evidence += "; no 3-D confirmation available"
    return res


def pre_bounce_records(records: List[Record2D], bounce: BounceResult) -> List[Record2D]:
    """Strictly before ground contact, minus a guard for the timing error of the estimate.
    An uncertain bounce is cut too (conservative)."""
    if bounce.t is None:
        return list(records)
    return [r for r in records if r.t < bounce.t - BOUNCE_GUARD_S]


@dataclass
class FlightResult:
    speed: SpeedResult
    bounce: BounceResult
    meas: Dict[int, Measurement3D] = field(default_factory=dict)
    rec3d: List[Record3D] = field(default_factory=list)
    pre: List[Record2D] = field(default_factory=list)
    post: List[Measurement3D] = field(default_factory=list)
    reconstruction: Optional[Dict[str, Any]] = None
    ground_contact: Optional[Dict[str, Any]] = None
    size_inflation: float = 1.0
    bounce_xyz: Optional[np.ndarray] = None


def analyze_flight(rec2d: List[Record2D], cal: Calibration, release: ReleaseInfo, times: np.ndarray,
                   timing_source: str, low_conf_track: bool = False,
                   image_size: Optional[Tuple[int, int]] = None, scale: float = 1.0) -> FlightResult:
    """From the 2-D track to the checked speed:
    size-based depth -> bounce -> reconstruction validation -> 3-D filter -> C1/C2 -> checks."""
    flight = [r for r in rec2d if r.frame >= release.frame]
    steps = np.diff(np.asarray(times, float))
    steps = steps[steps > 0]
    interval = float(np.median(steps)) if len(steps) else None
    camera = cal.camera
    if camera is None or not flight:
        bounce = detect_bounce(flight, {}, None, scale)
        speed = SpeedResult(False, "no tracked ball points at or after the release frame" if camera is not None
                            else "3-D speed unavailable: calibration " + cal.status + " - "
                            + "; ".join(cal.reasons or cal.warnings))
        out = FlightResult(speed, bounce)
    else:
        meas = {r.frame: reconstruct_measurement(r, camera) for r in flight}
        inflation = flag_size_jumps(meas)
        bounce = detect_bounce(flight, meas, camera, scale)
        pre = pre_bounce_records(flight, bounce)
        out = FlightResult(SpeedResult(False), bounce, meas, [], pre,
                           [meas[r.frame] for r in flight[len(pre):]], size_inflation=inflation)
        contact = meas.get(bounce.frame) if bounce.frame is not None else None
        if contact is not None and contact.valid:
            out.bounce_xyz = contact.position
        segment = [meas[r.frame] for r in pre]
        out.reconstruction = recon = validate_reconstruction(segment, camera)
        out.rec3d = run_kalman_3d(segment, camera) if recon["passed"] else []
        if not recon["passed"]:
            out.speed = SpeedResult(False, "3-D reconstruction failed validation: " + recon["reason"])
        elif not out.rec3d:
            out.speed = SpeedResult(False, "fewer than 2 valid 3-D measurements before the bounce")
        else:
            pixels = {r.frame: r.filtered for r in pre}
            pick = measure_ball_speed if SPEED_METHOD == "window" else measure_first_to_last
            out.speed = pick(out.rec3d, release.frame, float(times[release.frame]), pixels=pixels)
            out.ground_contact = check_ground_contact(flight, out.rec3d, bounce, cal, camera)
    drag_range = None
    if out.speed.c2 is not None:
        drag_range = drag_sensitivity([out.meas[r.frame] for r in out.pre], camera, out.speed)
    out.speed = validate_speed(out.speed, out.rec3d, rec2d, cal, out.bounce, release, timing_source,
                               low_conf_track, recon=out.reconstruction, gc=out.ground_contact,
                               image_size=image_size, frame_interval=interval, drag_range=drag_range)
    return out


def build_observation_ledger(raw: Candidates, cands: Candidates, selection: Optional[TrackSelection],
                             rec2d: List[Record2D], release_frame: Optional[int],
                             bounce: Optional[BounceResult], meas: Dict[int, Measurement3D],
                             rec3d: List[Record3D]) -> List[Dict[str, Any]]:
    """One entry per raw detection: was it used for the 3-D track, and if not, at which stage and why."""
    by2 = {r.frame: r for r in rec2d}
    by3 = {r.frame: r for r in rec3d}
    ledger = []
    for f in sorted(raw):
        for c in raw[f]:
            rec = by2.get(f)

            def entry(stage, used, reason):
                ledger.append(dict(frame=f, u=c.u, v=c.v, confidence=c.conf, stage=stage, used=used,
                                   reason=reason))
            if c not in cands.get(f, []):
                entry("static_removal", False, "static false detection (same spot over a long time)")
            elif selection is None:
                entry("tracking", False, "no ball flight found")
            elif rec is not None and rec.raw == c:
                m, q = meas.get(f), by3.get(f)
                if release_frame is not None and f < release_frame:
                    entry("release", False, "before the release frame")
                elif bounce is not None and bounce.t is not None and rec.t >= bounce.t - BOUNCE_GUARD_S:
                    entry("bounce", False, "at or after the bounce")
                elif m is None:
                    entry("reconstruction", False, "3-D reconstruction unavailable (calibration)")
                elif not m.valid:
                    entry("reconstruction", False, m.reason)
                elif q is None:
                    entry("kalman_3d", False, "3-D filter not run (reconstruction validation failed)")
                elif not q.measured:
                    entry("kalman_3d", False, q.reason or q.status)
                else:
                    entry("kalman_3d", True, "accepted")
            elif rec is not None and any(c == other for other, _ in rec.rejected):
                entry("kalman_2d", False, next(why for other, why in rec.rejected if other == c))
            elif (f, c) in selection.excluded:
                entry("track_cleaning", False, selection.excluded[(f, c)])
            elif rec is not None:
                entry("kalman_2d", False, "not associated: the track used another detection in this frame")
            else:
                entry("tracking", False, "outside the tracked flight")
    return ledger


def track_losses(rec2d: List[Record2D]) -> List[Dict[str, Any]]:
    """Intervals after which the 2-D filter had to be re-initialised."""
    out = []
    for k in sorted({r.segment for r in rec2d})[:-1]:
        last = [r for r in rec2d if r.segment == k and r.measured][-1]
        nxt = next(r for r in rec2d if r.segment == k + 1)
        out.append(dict(lost_after_frame=last.frame, reinitialised_at_frame=nxt.frame,
                        unobserved_s=nxt.t - last.t))
    return out


# ============================================================================
# C1 / C2 SPEED
# ============================================================================
@dataclass
class Capture:
    frame: int
    t: float
    px: Optional[Tuple[float, float]]
    world: Tuple[float, ...]
    sigma_xyz_m: Optional[Tuple[float, ...]] = None      # 1-sigma of the position estimate


@dataclass
class SpeedResult:
    ok: bool
    reason: str = ""
    c1: Optional[Capture] = None
    c2: Optional[Capture] = None
    used_fallback: bool = False
    distance_m: float = 0.0
    dt_s: float = 0.0
    speed_ms: float = 0.0                 # computed value; trustworthy only when ok is True
    speed_kmh: float = 0.0
    method: str = ""
    random_sigma_kmh: Optional[float] = None
    systematic_sigma_kmh: Optional[float] = None
    checks: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    confidence_level: str = "none"
    confidence_components: Dict[str, float] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    uncertainty: Dict[str, Any] = field(default_factory=dict)    # 1-sigma speed contributions, km/h


def compute_speed(c1: Capture, c2: Capture) -> Tuple[float, float, float, float]:
    d = calculate_distance(c1.world, c2.world)
    dt = c2.t - c1.t
    if dt <= 0 or not np.isfinite(dt):
        raise ValueError("C2 must come after C1 in time.")
    if not np.isfinite(d):
        raise ValueError("non-finite C1/C2 position")
    v = d / dt
    return d, dt, v, v * 3.6


def measure_ball_speed(records: List[Record3D], release_frame: int, release_time: float,
                       source: Optional[str] = None,
                       pixels: Optional[Dict[int, Tuple[float, float]]] = None) -> SpeedResult:
    """Select C1 and C2 among ACCEPTED 3-D measurements only and compute the speed between their
    Kalman estimates (`source` = "smoothed" or "filtered")."""
    source = source or SPEED_ESTIMATE_SOURCE
    pixels = pixels or {}

    def capture(r):
        cov = r.cov(source)
        sigma = None if cov is None else tuple(float(a) for a in np.sqrt(np.maximum(np.diag(cov)[:3], 0)))
        return Capture(r.frame, r.t, pixels.get(r.frame), tuple(float(a) for a in r.state(source)[:3]), sigma)
    usable = [r for r in records if r.measured and r.frame >= release_frame
              and r.state(source) is not None and np.all(np.isfinite(r.state(source)))]
    lost_note = ""
    if usable:
        later = [r for r in usable if r.segment != usable[0].segment]
        usable = [r for r in usable if r.segment == usable[0].segment]
        if later:
            lost_note = (f"; the 3-D track was lost after frame {usable[-1].frame} and re-initialised at frame "
                         f"{later[0].frame}: C2 is not taken across an unobserved interval")
    if not usable or usable[0].t - release_time > MAX_SEARCH_SECONDS:
        return SpeedResult(False, "C1 not found: no accepted 3-D measurement after release")
    c1 = capture(usable[0])
    steps = np.diff([r.t for r in records])
    steps = steps[steps > 0]
    max_gap = max(MAX_GAP_FRAMES_S, 2.2 * float(np.median(steps)) if len(steps) else 0.0)
    prev = c1
    in_window = beyond = last_valid = None
    for r in usable[1:]:
        if r.t - c1.t > MAX_SEARCH_SECONDS:
            break
        cur = capture(r)
        step = cur.t - prev.t
        if step > max_gap + 1e-9:
            break
        if step <= 0 or calculate_distance(prev.world, cur.world) / step > MAX_BALL_SPEED_MS:
            continue
        last_valid = cur
        d = calculate_distance(c1.world, cur.world)
        if WINDOW_MIN_M <= d <= WINDOW_MAX_M:
            in_window = cur
            break
        if d > WINDOW_MAX_M:
            beyond = cur
            break
        prev = cur

    if in_window is not None:
        c2, fallback, method = in_window, False, f"window_{WINDOW_MIN_M:g}_{WINDOW_MAX_M:g}m"
    elif ALLOW_C2_FALLBACK and beyond is not None:
        c2, fallback, method = beyond, True, f"after_{WINDOW_MAX_M:g}m"
    elif (ALLOW_C2_FALLBACK and last_valid is not None
          and last_valid.frame - c1.frame >= MIN_FALLBACK_FRAMES
          and calculate_distance(c1.world, last_valid.world) >= MIN_FALLBACK_DIST_M):
        c2, fallback, method = last_valid, True, "first_to_last"
    else:
        return SpeedResult(False, f"C2 not found: no accepted measurement {WINDOW_MIN_M:g}-{WINDOW_MAX_M:g} m "
                                  "from C1" + (" and no permitted fallback" if ALLOW_C2_FALLBACK
                                               else " (fallback disabled)") + lost_note, c1=c1)
    d, dt, v, kmh = compute_speed(c1, c2)
    return SpeedResult(True, "", c1, c2, fallback, d, dt, v, kmh, method)


def measure_first_to_last(records: List[Record3D], release_frame: int, release_time: float,
                          source: Optional[str] = None,
                          pixels: Optional[Dict[int, Tuple[float, float]]] = None) -> SpeedResult:
    """SECOND speed: from the first accepted 3-D measurement (C1, same as the main speed) to the LAST
    accepted 3-D measurement before the bounce. Only measured points are used as end points (never a
    predicted one). It is an AVERAGE over the whole pre-bounce flight, so it is lower than the C1-C2
    speed by the drag and gravity that act over the longer path; it has the same checks as the main speed."""
    source = source or SPEED_ESTIMATE_SOURCE
    pixels = pixels or {}

    def capture(r):
        cov = r.cov(source)
        sigma = None if cov is None else tuple(float(a) for a in np.sqrt(np.maximum(np.diag(cov)[:3], 0)))
        return Capture(r.frame, r.t, pixels.get(r.frame), tuple(float(a) for a in r.state(source)[:3]), sigma)
    usable = [r for r in records if r.measured and r.frame >= release_frame
              and r.state(source) is not None and np.all(np.isfinite(r.state(source)))]
    if usable:
        usable = [r for r in usable if r.segment == usable[0].segment]
    if not usable or usable[0].t - release_time > MAX_SEARCH_SECONDS:
        return SpeedResult(False, "C1 not found: no accepted 3-D measurement after release")
    if len(usable) < 2:
        return SpeedResult(False, "last measured point not found: only one accepted 3-D measurement",
                           c1=capture(usable[0]))
    c1, c2 = capture(usable[0]), capture(usable[-1])
    d, dt, v, kmh = compute_speed(c1, c2)
    return SpeedResult(True, "", c1, c2, False, d, dt, v, kmh, "first_to_last_pre_bounce")


def frame_speeds(records: List[Record3D], source: Optional[str] = None) -> List[Dict[str, Any]]:
    """Speed of the ball at every frame of the 3-D track.
    * speed_kmh / sigma: magnitude of the Kalman velocity state (and its 1-sigma from the velocity
      covariance). A MODEL quantity, smoothed in time; at 'predicted' frames it is the model, not a measurement.
    * longitudinal_kmh: the component along the pitch (Z).
    * raw_step_kmh: distance between the RAW reconstructed positions of two consecutive MEASURED frames over
      their time step. Unfiltered, so very noisy (ball-size depth noise); a diagnostic only.
    None of these replaces the C1-C2 / first-to-last speeds."""
    source = source or SPEED_ESTIMATE_SOURCE
    out, prev = [], None
    for r in records:
        st, P = r.state(source), r.cov(source)
        row = dict(frame=r.frame, time_s=r.t, status=r.status, speed_kmh=None, speed_sigma_kmh=None,
                   longitudinal_kmh=None, raw_step_kmh=None)
        if st is not None and np.all(np.isfinite(st[3:6])):
            v = np.asarray(st[3:6], float)
            sp = float(np.linalg.norm(v))
            row["speed_kmh"], row["longitudinal_kmh"] = 3.6 * sp, 3.6 * abs(float(v[2]))
            if P is not None and sp > 1e-6:
                u = v / sp
                row["speed_sigma_kmh"] = 3.6 * math.sqrt(max(float(u @ P[3:6, 3:6] @ u), 0.0))
        if r.measured and r.raw is not None:
            if prev is not None and r.t > prev.t:
                row["raw_step_kmh"] = 3.6 * float(np.linalg.norm(np.asarray(r.raw[:3]) - np.asarray(prev.raw[:3]))
                                                  / (r.t - prev.t))
            prev = r
        out.append(row)
    return out


def polynomial_fit_diagnostic(records: List[Record3D], t1: float, t2: float) -> Optional[Dict[str, Any]]:
    """Independent comparison only (the former primary method): robust X, Z lines and Y parabola
    through the RAW reconstructed positions."""
    pts = [r for r in records if r.measured]
    if len(pts) < 4:
        return None
    t = np.array([r.t for r in pts]) - t1
    raw = np.array([r.raw for r in pts])
    coefs = []
    for axis, deg in ((0, 1), (1, 2 if len(pts) >= 6 else 1), (2, 1)):
        v = raw[:, axis]
        c = np.polyfit(t, v, deg)
        for _ in range(3):
            res = v - np.polyval(c, t)
            keep = np.abs(res) <= 2.5 * (1.4826 * np.median(np.abs(res)) + 1e-9)
            if keep.sum() < deg + 2:
                break
            c = np.polyfit(t[keep], v[keep], deg)
        coefs.append(c)

    def at(x):
        return np.array([np.polyval(c, x) for c in coefs])
    p1, p2 = at(0.0), at(t2 - t1)
    return dict(c1_xyz=p1, c2_xyz=p2, speed_kmh=float(np.linalg.norm(p2 - p1) / (t2 - t1) * 3.6),
                positions={r.frame: at(r.t - t1) for r in pts})


def estimate_vertical_acceleration(records: List[Record3D]) -> Optional[Tuple[float, float]]:
    """(a_y, sigma) fitted to RAW heights, independently of the filter's gravity assumption."""
    pts = [r for r in records if r.measured]
    if len(pts) < 5:
        return None
    t = np.array([r.t for r in pts]) - pts[0].t
    c, cov = _weighted_polyfit(t, [r.raw[1] for r in pts],
                               [math.sqrt(r.R[1, 1]) for r in pts], 2)
    return float(2 * c[2]), float(2 * math.sqrt(max(cov[2, 2], 0)))


def rolling_shutter_interval(res: SpeedResult, image_size: Optional[Tuple[int, int]],
                             frame_interval: Optional[float]) -> Tuple[float, float, str]:
    """(correction to add to C2-C1 time, 1-sigma of the remaining timing error, note), in seconds."""
    if image_size is None or not frame_interval or res.c1 is None or res.c2 is None \
            or res.c1.px is None or res.c2.px is None:
        return 0.0, 0.0, "not evaluated (pixel positions or frame size unavailable)"
    shift = [(res.c2.px[k] - res.c1.px[k]) / image_size[k] for k in (0, 1)]     # fractions of the frame
    if ROLLING_SHUTTER_READOUT_S is None:
        # readout time uniform between 0 and one frame interval, any axis: RMS error of ignoring it
        worst = max(abs(shift[0]), abs(shift[1]))
        return 0.0, worst * frame_interval / math.sqrt(3.0), "readout time unknown: not corrected"
    axis = ROLLING_SHUTTER_AXIS
    if axis not in ("+u", "-u", "+v", "-v"):
        raise ValueError("ROLLING_SHUTTER_AXIS must be +u, -u, +v or -v")
    corr = (1 if axis[0] == "+" else -1) * shift["uv".index(axis[1])] * float(ROLLING_SHUTTER_READOUT_S)
    return corr, 0.1 * abs(corr), f"corrected for {1000 * ROLLING_SHUTTER_READOUT_S:.1f} ms readout ({axis})"


def drag_sensitivity(segment: Sequence[Measurement3D], camera: CameraModel, res: SpeedResult,
                     source: Optional[str] = None) -> Optional[Dict[str, float]]:
    """Speed between the same two frames when the assumed drag coefficient is lowered / raised by its
    uncertainty (the filter is re-run both times)."""
    source = source or SPEED_ESTIMATE_SOURCE
    if res.c1 is None or res.c2 is None or res.dt_s <= 0:
        return None
    out = {}
    for name, factor in (("low_drag_kmh", 1 - DRAG_REL_UNCERTAINTY), ("high_drag_kmh", 1 + DRAG_REL_UNCERTAINTY)):
        by = {r.frame: r for r in run_kalman_3d(list(segment), camera, drag=DRAG_COEFF_PER_M * factor)}
        a, b = by.get(res.c1.frame), by.get(res.c2.frame)
        if a is None or b is None or a.state(source) is None or b.state(source) is None:
            return None
        out[name] = float(np.linalg.norm(b.state(source)[:3] - a.state(source)[:3]) / (b.t - a.t) * 3.6)
    return out


def validate_speed(res: SpeedResult, records: List[Record3D], rec2d: List[Record2D],
                   cal: Calibration, bounce: BounceResult, release: ReleaseInfo,
                   timing_source: str, low_conf_track: bool, source: Optional[str] = None,
                   recon: Optional[Dict[str, Any]] = None, gc: Optional[Dict[str, Any]] = None,
                   image_size: Optional[Tuple[int, int]] = None, frame_interval: Optional[float] = None,
                   drag_range: Optional[Dict[str, float]] = None) -> SpeedResult:
    """Run every acceptance check, then attach uncertainty and confidence. Nothing is clamped."""
    source = source or SPEED_ESTIMATE_SOURCE

    def check(name, passed, detail, required=True):
        res.checks.append(dict(name=name, passed=bool(passed), required=required, detail=detail))
    check("calibration_valid", cal.status == "valid", f"status={cal.status}")
    check("real_timestamps", timing_source != "assumed",
          "no usable per-frame timestamps and no FPS_OVERRIDE: the time between frames is unknown"
          if timing_source == "assumed" else timing_source)
    if recon is not None:
        check("reconstruction_validated", recon["passed"], recon["reason"] or
              f"inliers {100 * recon['inlier_fraction']:.0f}%, reduced chi2 {recon['reduced_chi2']:.2f}")
    if gc is not None:
        conclusive = gc["status"] in ("consistent", "inconsistent")
        check("ground_contact_depth", gc["status"] != "inconsistent",
              gc["reason"] or f"{gc['status']}: size / ground depth = {gc['ratio']:.3f} +/- {gc['ratio_sigma']:.3f}",
              required=conclusive)
    if res.c1 is None or res.c2 is None:
        check("c1_c2_found", False, res.reason)
        res.ok = False
        return res
    check("c1_c2_found", True, res.method)
    rs_corr, rs_sigma_s, rs_note = rolling_shutter_interval(res, image_size, frame_interval)
    if rs_corr:
        res.diagnostics["timestamp_interval_s"] = res.dt_s
        res.dt_s += rs_corr
        if res.dt_s > 0:
            res.speed_ms = res.distance_m / res.dt_s
            res.speed_kmh = res.speed_ms * 3.6
    i = next(k for k, r in enumerate(records) if r.frame == res.c1.frame)
    j = next(k for k, r in enumerate(records) if r.frame == res.c2.frame)
    r1, r2, segment = records[i], records[j], records[i:j + 1]
    check("positive_elapsed_time", res.dt_s > 0 and res.c2.frame > res.c1.frame,
          f"dt={res.dt_s:.4f}s frames {res.c1.frame}->{res.c2.frame}")
    check("timestamps_increasing", all(b.t > a.t for a, b in zip(segment, segment[1:])), timing_source)
    check("endpoints_are_measurements", r1.measured and r2.measured, f"{r1.status}/{r2.status}")
    check("separation", res.distance_m >= MIN_FALLBACK_DIST_M, f"{res.distance_m:.2f} m")
    check("plausible_speed", MIN_PLAUSIBLE_KMH <= res.speed_kmh <= MAX_PLAUSIBLE_KMH,
          f"{res.speed_kmh:.1f} km/h (allowed {MIN_PLAUSIBLE_KMH}-{MAX_PLAUSIBLE_KMH})")
    vmax = max(float(np.linalg.norm(r.state(source)[3:])) for r in segment)
    check("plausible_instantaneous_speed", vmax <= MAX_BALL_SPEED_MS, f"max {vmax:.1f} m/s")
    dz = abs(res.c2.world[2] - res.c1.world[2]) / max(res.distance_m, 1e-9)
    check("mostly_longitudinal", dz >= MIN_LONGITUDINAL_FRACTION, f"|dZ|/distance = {dz:.2f}")
    low = min(float(r.state(source)[1]) for r in segment)
    check("above_ground", low >= -GROUND_PENETRATION_TOL_M, f"lowest height {low:.2f} m")
    measured = [r for r in records if r.measured]
    check("pre_bounce_segment", len(measured) >= MIN_PRE_BOUNCE_POINTS,
          f"{len(measured)} accepted pre-bounce measurements (need {MIN_PRE_BOUNCE_POINTS})")
    check("no_post_bounce_data", bounce.t is None or res.c2.t < bounce.t, f"bounce {bounce.status}")
    frac = sum(r.measured for r in segment) / len(segment)
    check("measurement_density", frac >= MIN_ACCEPTED_FRACTION, f"{100 * frac:.0f}% of C1-C2 frames measured")
    acc_t = [r.t for r in segment if r.measured]
    gap = max(np.diff(acc_t)) if len(acc_t) > 1 else float("inf")
    med_dt = float(np.median(np.diff([r.t for r in segment]))) if len(segment) > 1 else 0
    check("prediction_gap", gap <= max(MAX_GAP_FRAMES_S, 2.2 * med_dt) + 1e-9, f"longest gap {gap:.3f}s")
    usable = [r for r in records if r.raw is not None]
    rej = sum(r.status == "rejected" for r in usable) / max(len(usable), 1)
    check("rejected_fraction", rej <= MAX_REJECTED_FRACTION, f"{100 * rej:.0f}% of 3-D measurements rejected")

    va = estimate_vertical_acceleration(records)
    if va is None or va[1] > VERT_ACCEL_TOL_MS2 * 1.5:
        check("vertical_acceleration", True, "inconclusive (data too noisy or too few points)"
              if va is None else f"inconclusive: {va[0]:.1f} +/- {va[1]:.1f} m/s^2", required=False)
    else:
        tol = max(VERT_ACCEL_TOL_MS2, 3 * va[1])
        check("vertical_acceleration", abs(va[0] + GRAVITY_MS2) <= tol,
              f"{va[0]:.1f} +/- {va[1]:.1f} m/s^2 (expected {-GRAVITY_MS2:.2f}; a large error suggests wrong "
              "fps, calibration or ball sizes)")

    # --- uncertainty -------------------------------------------------------
    P1, P2 = r1.cov(source)[:3, :3], r2.cov(source)[:3, :3]
    cov = P1 + P2
    if source == "smoothed":
        C = smoothed_cross_covariance(records, i, j)[:3, :3]
        cov = cov - C - C.T
    unit = np.subtract(res.c2.world, res.c1.world) / max(res.distance_m, 1e-9)
    dt = max(res.dt_s, 1e-9)
    endpoint = float(math.sqrt(max(unit @ cov @ unit, 0.0)) / dt * 3.6)
    jitter = float(res.speed_kmh * math.sqrt(2.0) * TIMESTAMP_SIGMA_S / dt)
    diam_rel = DIAMETER_SYSTEMATIC_REL_CALIBRATED if DIAMETER_CORRECTION_CALIBRATED else DIAMETER_SYSTEMATIC_REL
    focal_rel = cal.camera.focal_rel_std if cal.camera else 1.0
    drag = 0.0 if drag_range is None else abs(drag_range["high_drag_kmh"] - drag_range["low_drag_kmh"]) / 2
    parts = dict(endpoint_position_kmh=endpoint, timestamp_jitter_kmh=jitter,
                 ball_size_scale_kmh=float(res.speed_kmh * diam_rel),
                 focal_length_kmh=float(res.speed_kmh * focal_rel),
                 rolling_shutter_kmh=float(res.speed_kmh * rs_sigma_s / dt), drag_model_kmh=float(drag))
    res.random_sigma_kmh = math.hypot(endpoint, jitter)
    res.systematic_sigma_kmh = float(math.sqrt(sum(parts[k] ** 2 for k in (
        "ball_size_scale_kmh", "focal_length_kmh", "rolling_shutter_kmh", "drag_model_kmh"))))
    res.uncertainty = dict(parts, random_total_kmh=res.random_sigma_kmh,
                           systematic_total_kmh=res.systematic_sigma_kmh,
                           total_kmh=math.hypot(res.random_sigma_kmh, res.systematic_sigma_kmh),
                           rolling_shutter_note=rs_note, drag_range=drag_range,
                           note="model-based 1-sigma estimates; not validated against a reference. Errors from "
                                "camera pose and pitch landmarks are not included.")
    check("measurement_uncertainty", res.random_sigma_kmh <= MAX_SPEED_SIGMA_KMH,
          f"random 1-sigma {res.random_sigma_kmh:.1f} km/h (limit {MAX_SPEED_SIGMA_KMH})")

    # --- diagnostics -------------------------------------------------------
    other = "filtered" if source == "smoothed" else "smoothed"
    o1, o2 = r1.state(other)[:3], r2.state(other)[:3]
    res.diagnostics[f"{other}_speed_kmh"] = float(np.linalg.norm(o2 - o1) / res.dt_s * 3.6)
    res.diagnostics["raw_endpoint_speed_kmh"] = float(np.linalg.norm(r2.raw - r1.raw) / res.dt_s * 3.6)
    poly = polynomial_fit_diagnostic(records, res.c1.t, res.c2.t)
    if poly:
        diff = poly["speed_kmh"] - res.speed_kmh
        res.diagnostics["polynomial_fit_speed_kmh"] = poly["speed_kmh"]
        res.diagnostics["polynomial_minus_kalman_kmh"] = diff
        offs = [float(np.linalg.norm(poly["positions"][r.frame] - r.state(source)[:3])) for r in measured]
        res.diagnostics["polynomial_vs_kalman_rms_m"] = float(np.sqrt(np.mean(np.square(offs))))
        raw_offs = [float(np.linalg.norm(r.raw - r.state(source)[:3])) for r in measured]
        res.diagnostics["raw_vs_kalman_rms_m"] = float(np.sqrt(np.mean(np.square(raw_offs))))
        res.diagnostics["polynomial_positions_xyz_m"] = [dict(frame=f, xyz_m=p)
                                                         for f, p in poly["positions"].items()]
        if abs(diff) > max(0.15 * res.speed_kmh, 2 * res.random_sigma_kmh):
            res.warnings.append(f"polynomial diagnostic differs from the Kalman speed by {diff:+.1f} km/h")
    if cal.homography and res.c1.px and res.c2.px:
        g1, g2 = cal.homography.image_to_ground(*res.c1.px), cal.homography.image_to_ground(*res.c2.px)
        if g1 and g2:
            res.diagnostics["ground_plane_speed_kmh_NOT_VALID_FOR_AIRBORNE_BALL"] = \
                calculate_distance(g1, g2) / res.dt_s * 3.6

    # --- confidence --------------------------------------------------------
    acc2 = [r for r in rec2d if r.measured]
    nis2 = float(np.mean([r.nis for r in acc2[1:]])) if len(acc2) > 1 else KF2D_GATE_CHI2
    nis3 = float(np.mean([r.nis for r in measured[1:]])) if len(measured) > 1 else KF3D_GATE_CHI2
    total_sigma = math.hypot(res.random_sigma_kmh, res.systematic_sigma_kmh)

    def clip(x):
        return float(min(1.0, max(0.05, x)))
    comp = dict(
        calibration=clip(cal.confidence),
        detection_confidence=clip(0.3 + float(np.mean([r.raw.conf for r in acc2])) if acc2 else 0),
        innovation_2d=clip(1.0 - max(0.0, nis2 - 2.0) / 8.0),
        uncertainty_3d=clip(1.0 - total_sigma / 30.0),
        innovation_3d=clip(1.0 - max(0.0, nis3 - 3.0) / 9.0),
        accepted_measurements=clip(len(measured) / 12.0),
        continuity=clip(frac),
        c1_c2_distance=0.5 if res.used_fallback else 1.0,
        timestamps=dict(ffprobe=1.0, opencv=0.8, override=0.75, assumed=0.4)[timing_source],
        bounce=dict(detected=1.0, not_detected=0.75, uncertain=0.4)[bounce.status],
        release=clip(release.confidence + 0.1))
    res.confidence_components = comp
    res.confidence = float(np.exp(np.mean(np.log(list(comp.values())))))
    caps = []
    if not DIAMETER_CORRECTION_CALIBRATED:
        caps.append("ball box size (DIAMETER_CORRECTION) is not calibrated")
    if cal.camera is None or cal.camera.source != "calibrated_file":
        caps.append("camera intrinsics are not independently calibrated")
    if res.used_fallback:
        caps.append(f"C2 used fallback '{res.method}', outside the requested window")
    if low_conf_track:
        caps.append("ball track passed only the relaxed thresholds")
    if bounce.status == "uncertain":
        caps.append("bounce is uncertain")
    if timing_source == "override":
        caps.append("frame times come from FPS_OVERRIDE (assumed constant interval), not from the file")
    if not release.method.startswith(("main bowler", "manual")):
        caps.append("release frame is not confirmed from the bowler: C1 is only the first tracked ball")
    level = "high" if res.confidence >= 0.75 else "medium" if res.confidence >= 0.55 else "low"
    if caps:
        level = "low"
        res.confidence = min(res.confidence, 0.5)
        res.warnings += [f"confidence capped: {c}" for c in caps]
    res.confidence_level = level
    failed = [c for c in res.checks if c["required"] and not c["passed"]]
    res.ok = not failed
    res.reason = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
    if not res.ok:
        res.confidence, res.confidence_level = 0.0, "none"
    return res


# ============================================================================
# DEBUG IMAGES
# ============================================================================
GREEN, RED, ORANGE = (0, 220, 0), (0, 0, 255), (0, 140, 255)
CYAN, MAGENTA, YELLOW, WHITE = (255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 255)


def _font(img, size: float) -> Tuple[float, int]:
    s = max(0.4, 0.75 * size * max(img.shape[:2]) / 1920.0)
    return s, max(1, int(round(1.6 * s)))


def _text(img, text: str, org, color=WHITE, size: float = 1.0) -> None:
    """Text on a dark backing box (stays legible on any background and any OpenCV version)."""
    s, th = _font(img, size)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, th)
    x, y = int(org[0]), int(org[1])
    x0, y0 = max(x - 3, 0), max(y - h - 3, 0)
    x1, y1 = min(x + w + 3, img.shape[1]), min(y + base + 2, img.shape[0])
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.3).astype(img.dtype)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, th, cv2.LINE_AA)


def _panel(img, lines: Sequence[Tuple[str, Tuple[int, int, int]]], size: float = 1.0) -> None:
    s, th = _font(img, size)

    def measure(t):
        return cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, th)[0]
    step = int(measure("Ag")[1] * 1.9) + 4
    limit = int(img.shape[1] * 0.92)
    y = step
    for text, color in lines:
        row = ""
        for word in text.split():
            trial = f"{row} {word}".strip()
            if row and measure(trial)[0] > limit:
                _text(img, row, (10, y), color, size)
                y += step
                row = word
            else:
                row = trial
        _text(img, row, (10, y), color, size)
        y += step


def _blank(width: int, height: int) -> np.ndarray:
    return np.full((max(height, 360), max(width, 640), 3), 40, np.uint8)


def _pt(p) -> Tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def _diamond(img, p, color, r):
    cv2.drawMarker(img, _pt(p), color, cv2.MARKER_DIAMOND, r * 2 + 2, 2)


def _save(path: str, img: np.ndarray) -> str:
    if not cv2.imwrite(path, img):
        raise IOError(f"could not write {path}")
    print("  saved", path)
    return path


def save_ball_track_debug(frame, meta: VideoMeta, roi, raw: Candidates, records: List[Record2D],
                          excluded, release: Optional[ReleaseInfo], out: str) -> str:
    img = frame.copy() if frame is not None else _blank(meta.width, meta.height)
    r = max(3, int(6 * resolution_scale(meta.width, meta.height)))
    cv2.rectangle(img, (roi[0], roi[1]), (roi[2], roi[3]), YELLOW, 2)
    for lst in raw.values():
        for c in lst:
            cv2.circle(img, _pt((c.u, c.v)), r, RED, 1)
    for rec in records:
        for c, _ in rec.rejected:
            cv2.drawMarker(img, _pt((c.u, c.v)), ORANGE, cv2.MARKER_TILTED_CROSS, 2 * r + 4, 2)
    for (_, c) in excluded:
        cv2.drawMarker(img, _pt((c.u, c.v)), ORANGE, cv2.MARKER_TILTED_CROSS, 2 * r + 4, 2)
    path = [_pt(rec.filtered) for rec in records]
    for a, b in zip(path, path[1:]):
        cv2.line(img, a, b, CYAN, 2, cv2.LINE_AA)
    for rec in records:
        if rec.measured:
            cv2.circle(img, _pt((rec.raw.u, rec.raw.v)), max(2, r - 2), GREEN, -1)
        else:
            _diamond(img, rec.filtered, MAGENTA, r)
    lines = [("yellow box: search ROI", YELLOW), ("red circle: raw detection", RED),
             ("green dot: accepted 2-D detection", GREEN), ("orange X: rejected", ORANGE),
             ("cyan: Kalman filtered path", CYAN), ("magenta diamond: predicted only", MAGENTA)]
    if release:
        lines.append((f"release frame {release.frame} ({release.method}, conf {release.confidence:.2f})", WHITE))
    if not records:
        lines.append(("NO BALL TRACK FOUND", RED))
    _panel(img, lines)
    return _save(out, img)


def save_2d_kalman_debug(frame, meta: VideoMeta, records: List[Record2D], excluded, out: str) -> str:
    if not records:
        img = _blank(meta.width, meta.height)
        _panel(img, [("2-D Kalman: no ball track available", RED)])
        return _save(out, img)
    base = frame.copy() if frame is not None else _blank(meta.width, meta.height)
    pts = np.array([r.filtered for r in records]
                   + [(r.raw.u, r.raw.v) for r in records if r.raw is not None])
    pad = 60 * resolution_scale(meta.width, meta.height) + 20
    x0, y0 = np.maximum(pts.min(0) - pad, 0)
    x1 = min(pts[:, 0].max() + pad, base.shape[1])
    y1 = min(pts[:, 1].max() + pad, base.shape[0])
    x0, y0, x1, y1 = int(x0), int(y0), max(int(x1), int(x0) + 50), max(int(y1), int(y0) + 50)
    k = min(8.0, max(1.0, 1800.0 / max(x1 - x0, y1 - y0)))
    img = cv2.resize(base[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    img = (img * 0.55).astype(np.uint8)
    banner = np.full((190, max(img.shape[1], 1100), 3), 20, np.uint8)
    canvas_w = banner.shape[1]
    if img.shape[1] < canvas_w:
        img = np.hstack([img, np.zeros((img.shape[0], canvas_w - img.shape[1], 3), np.uint8)])

    def m(p):
        return _pt(((p[0] - x0) * k, (p[1] - y0) * k))
    for a, b in zip(records, records[1:]):
        if a.segment == b.segment:
            cv2.line(img, m(a.filtered), m(b.filtered), CYAN, 1, cv2.LINE_AA)
    for (_, c) in excluded:
        cv2.drawMarker(img, m((c.u, c.v)), RED, cv2.MARKER_TILTED_CROSS, 14, 2)
    for n, r in enumerate(records):
        for c, _ in r.rejected:
            cv2.drawMarker(img, m((c.u, c.v)), RED, cv2.MARKER_TILTED_CROSS, 14, 2)
        if r.measured:
            cv2.drawMarker(img, m((r.raw.u, r.raw.v)), YELLOW, cv2.MARKER_CROSS, 14, 1)
            cv2.circle(img, m(r.filtered), 4, GREEN if not r.bounce_reset else ORANGE, -1)
        else:
            cv2.drawMarker(img, m(r.filtered), MAGENTA, cv2.MARKER_DIAMOND, 14, 2)
        p = m(r.filtered)
        cv2.putText(img, str(r.frame), (p[0] + (10 if n % 2 else -45), p[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    n_acc = sum(r.measured for r in records)
    for i, (t, col) in enumerate([
            (f"2-D Kalman  |  accepted {n_acc}  predicted/rejected {len(records) - n_acc}  (zoom x{k:.1f})", WHITE),
            ("yellow +: raw detection (accepted)", YELLOW), ("green dot: filtered   orange dot: bounce reset", GREEN),
            ("magenta diamond: prediction only (not a measurement)", MAGENTA),
            ("red X: rejected detection", RED), ("cyan: filtered trajectory   numbers: frame", CYAN)]):
        cv2.putText(banner, t, (12, 28 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 1, cv2.LINE_AA)
    return _save(out, np.vstack([banner, img]))


def save_3d_kalman_debug(records: List[Record3D], speed: Optional[SpeedResult], release: Optional[ReleaseInfo],
                         bounce: Optional[BounceResult], bounce_xyz, post_meas: List[Measurement3D],
                         out: str, note: str = "") -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        img = _blank(1000, 500)
        _panel(img, [("matplotlib is not installed: 3-D plot unavailable", RED)])
        return _save(out, img)
    fig = plt.figure(figsize=(15, 11))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    side, top, spd = (fig.add_subplot(2, 2, k) for k in (2, 3, 4))
    if not records:
        fig.suptitle(f"3-D trajectory unavailable: {note}", color="red", wrap=True)
    else:
        meas = [r for r in records if r.measured]
        est = [r for r in records if r.smoothed is not None]
        groups = [
            ("raw 3-D measurement", [r.raw for r in meas], dict(c="0.55", marker="x")),
            ("rejected measurement", [r.raw for r in records if r.status == "rejected" and r.raw is not None],
             dict(c="red", marker="x")),
            ("predicted only", [r.smoothed[:3] for r in est if not r.measured],
             dict(c="magenta", marker="D")),
            ("after bounce (not used)", [m.position for m in post_meas if m.valid],
             dict(c="tan", marker="+"))]
        def path(source):
            """Estimates in order, with a break (NaN) wherever the filter was re-initialised."""
            rows, last = [], None
            for r in est:
                if last is not None and r.segment != last:
                    rows.append(np.full(3, np.nan))
                rows.append(r.state(source)[:3])
                last = r.segment
            return np.array(rows)
        filt, sm = path("filtered"), path("smoothed")
        marks = []
        if speed and speed.c1:
            marks.append(("C1", speed.c1.world, "green"))
        if speed and speed.c2:
            marks.append(("C2", speed.c2.world, "blue"))
        if release:
            rr = next((r for r in est if r.frame >= release.frame), None)
            if rr is not None:
                marks.append((f"release (first state, frame {rr.frame})", rr.smoothed[:3], "black"))
        if bounce_xyz is not None:
            marks.append((f"bounce ({bounce.status})", bounce_xyz, "orange"))
        for ax, (i, j) in ((side, (2, 1)), (top, (2, 0))):
            ax.plot(filt[:, i], filt[:, j], "--", c="c", label="filtered (forward)")
            ax.plot(sm[:, i], sm[:, j], "-", c="navy", label="smoothed (RTS)")
            for label, pts, kw in groups:
                if pts:
                    a = np.array(pts)
                    ax.scatter(a[:, i], a[:, j], s=22, label=label, **kw)
            for label, p, col in marks:
                # the release ring is larger and underneath, so a C1 on the same state stays visible
                is_rel = label.startswith("release")
                ax.scatter([p[i]], [p[j]], s=260 if is_rel else 110, zorder=3 if is_rel else 4,
                           facecolors="none", edgecolors=col, linewidths=2, label=label)
            ax.set_xlabel("Z along pitch (m)")
            ax.set_ylabel(("X lateral" if j == 0 else "Y height") + " (m)")
            ax.grid(alpha=0.3)
        side.axhline(0, c="brown", lw=1)
        side.set_title("side view")
        top.set_title("top view")
        side.legend(fontsize=7, loc="best")
        ax3.plot(sm[:, 0], sm[:, 2], sm[:, 1], c="navy")
        for _, pts, kw in groups[:3]:
            if pts:
                a = np.array(pts)
                ax3.scatter(a[:, 0], a[:, 2], a[:, 1], s=15, **kw)
        c1_at = speed.c1.world if speed and speed.c1 else None
        rel_at = next((p for label, p, _ in marks if label.startswith("release")), None)
        same = c1_at is not None and rel_at is not None and np.allclose(c1_at, rel_at)
        for label, p, col in marks:
            if same and label.startswith("release"):
                continue
            ax3.scatter([p[0]], [p[2]], [p[1]], s=90, c=col)
            ax3.text(p[0], p[2], p[1], "C1 = release" if same and label == "C1" else label.split(" ")[0])
        ax3.set_xlabel("X (m)")
        ax3.set_ylabel("Z (m)")
        ax3.set_zlabel("Y height (m)")
        t = [r.t for r in est]
        # the forward filter's velocity is meaningless until a few measurements have defined it
        known = [r.velocity_initialized and math.sqrt(max(np.trace(r.filtered_cov[3:, 3:]) / 3, 0)) < 8.0
                 for r in est]
        spd.plot(t, [np.linalg.norm(r.filtered[3:]) * 3.6 if k else np.nan for r, k in zip(est, known)], "--",
                 c="c", label="filtered (once velocity is known)")
        spd.plot(t, [np.linalg.norm(r.smoothed[3:]) * 3.6 for r in est], c="navy", label="smoothed")
        sig = np.array([math.sqrt(max(np.trace(r.smoothed_cov[3:, 3:]) / 3, 0)) * 3.6 for r in est])
        v = np.array([np.linalg.norm(r.smoothed[3:]) * 3.6 for r in est])
        spd.fill_between(t, v - sig, v + sig, alpha=0.15, color="navy", label="~1 sigma")
        if speed and speed.c2:
            spd.hlines(speed.speed_kmh, speed.c1.t, speed.c2.t, colors="green",
                       label=f"C1-C2 {'speed' if speed.ok else '(REJECTED)'} {speed.speed_kmh:.1f} km/h")
        spd.set_ylim(0, min(250, max(float(np.percentile(v, 95)) * 1.5, 60)))
        spd.set_xlabel("time (s)")
        spd.set_ylabel("km/h")
        spd.set_title("instantaneous 3-D speed")
        spd.grid(alpha=0.3)
        spd.legend(fontsize=7)
        status = "VALID" if speed and speed.ok else "INVALID"
        if speed and speed.ok:
            status += (f"  {speed.speed_kmh:.1f} km/h  +/- {speed.uncertainty['total_kmh']:.1f} "
                       "(model 1-sigma, not validated)")
        elif speed:
            status += "  -  " + speed.reason[:110]
        fig.suptitle(f"3-D Kalman trajectory  |  speed result: {status}")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("  saved", out)
    return out


def save_line_calibration_debug(cal: Calibration, out: str) -> str:
    w, h = cal.image_size if cal.image_size[0] else (1280, 720)
    img = cal.background.copy() if cal.background is not None else _blank(w, h)
    wk, ls = cal.wickets, cal.landmark_set
    r = max(4, int(8 * resolution_scale(w, h)))
    if ls:
        for p in ls.edge_inliers:
            cv2.circle(img, _pt(p), 2, GREEN, -1)
        for p in ls.edge_rejected:
            cv2.circle(img, _pt(p), 2, RED, -1)
        if wk and wk.ok:
            for key in ("left", "right"):
                if key in ls.lines:
                    a, b = ls.lines[key]
                    cv2.line(img, _pt((a * wk.far.base + b, wk.far.base)),
                             _pt((a * wk.near.base + b, wk.near.base)), YELLOW, 1, cv2.LINE_AA)
            for end in ("near", "far"):
                if f"{end}_crease" in ls.lines and "left" in ls.lines and "right" in ls.lines:
                    pa = intersect_side_and_crease(ls.lines["left"], ls.lines[f"{end}_crease"])
                    pb = intersect_side_and_crease(ls.lines["right"], ls.lines[f"{end}_crease"])
                    if pa and pb:
                        cv2.line(img, _pt(pa), _pt(pb), ORANGE, 1, cv2.LINE_AA)
    crease_method = cal.checks.get("method") == "crease_pose"
    if crease_method and ls:
        for ln in cal.checks.get("crease_detection", {}).get("lines", []):       # every white line found
            u0, u1 = ln["span_px"]
            cv2.line(img, _pt((u0, ln["m"] * u0 + ln["c"])), _pt((u1, ln["m"] * u1 + ln["c"])), RED, 2, cv2.LINE_AA)
        for key, label in (("bowling_crease", "bowling crease (Z = 0)"),
                           ("popping_crease", f"popping crease (Z = {POPPING_CREASE_Z_M} m)")):
            if key in ls.lines:
                m_, c_ = ls.lines[key]
                cv2.line(img, _pt((0, c_)), _pt((w - 1, m_ * (w - 1) + c_)), ORANGE, 3, cv2.LINE_AA)
                _text(img, label, (20, c_ - 14), ORANGE, 0.8)
        if cal.homography:      # the same two creases as the fitted pose predicts them
            for z in (0.0, POPPING_CREASE_Z_M):
                seg = [cal.homography.ground_to_image(x, z) for x in np.linspace(-1.5, 1.5, 30)]
                for p, q in zip(seg, seg[1:]):
                    if p and q:
                        cv2.line(img, _pt(p), _pt(q), MAGENTA, 2, cv2.LINE_AA)
    if cal.homography and not crease_method:
        hw = PITCH_WIDTH_M / 2
        corners = [(-hw, 0), (hw, 0), (hw, PITCH_LENGTH_M), (-hw, PITCH_LENGTH_M), (-hw, 0)]
        for a, b in zip(corners, corners[1:]):
            seg = [cal.homography.ground_to_image(*(np.array(a) + s * (np.array(b) - np.array(a))))
                   for s in np.linspace(0, 1, 40)]
            for p, q in zip(seg, seg[1:]):
                if p and q:
                    cv2.line(img, _pt(p), _pt(q), MAGENTA, 2, cv2.LINE_AA)
    if wk and wk.ok:
        n, f = wk.near.center, wk.far.center
        cv2.line(img, _pt(n), _pt(f), CYAN, 2, cv2.LINE_AA)
        _text(img, f"auto longitudinal line = {PITCH_LENGTH_M} m",
              ((n[0] + f[0]) / 2 + 10, (n[1] + f[1]) / 2), CYAN, 0.8)
        for box, label in ((wk.near, "near wicket"), (wk.far, "far wicket")):
            cv2.circle(img, _pt(box.center), r, CYAN, 2)
            _text(img, label, (box.center[0] + r + 4, box.center[1] + r + 12), CYAN, 0.7)
    shown = cal.landmarks or ([dict(name=n, pixel=p, inlier=False, reprojection_error_px=None)
                               for n, p in ls.points.items()] if ls else [])
    for lm in shown:
        col = GREEN if lm["inlier"] else RED
        cv2.drawMarker(img, _pt(lm["pixel"]), col, cv2.MARKER_CROSS if lm["inlier"]
                       else cv2.MARKER_TILTED_CROSS, 3 * r, 2)
        if crease_method and lm["name"] not in WICKET_NAMES:
            err = lm.get("reprojection_error_px")
            _text(img, lm["name"].replace("_", " ") + ("" if err is None or not np.isfinite(err) else f" {err:.1f}px"),
                  (lm["pixel"][0] + r, lm["pixel"][1] - 2 * r), col, 0.5)
        elif "corner" in lm["name"]:
            err = lm.get("reprojection_error_px")
            label = lm["name"].replace("_corner", "") + ("" if err is None or not np.isfinite(err)
                                                          else f" {err:.1f}px")
            right = "right" in lm["name"]
            _text(img, label, (lm["pixel"][0] + (r if right else -170 * resolution_scale(w, h) - r),
                               lm["pixel"][1] - r), col, 0.55)
    lines = [(f"calibration status: {cal.status.upper()}  confidence {cal.confidence:.2f}",
              GREEN if cal.status == "valid" else RED),
             (f"landmarks: {ls.source if ls else 'none'}", WHITE)]
    if cal.reprojection_rms_px is not None:
        lines.append((f"reprojection RMS {cal.reprojection_rms_px:.2f} px, inliers "
                      f"{cal.inlier_count}/{len(cal.landmarks)}", WHITE))
    if cal.camera:
        c = cal.camera.center
        lines.append((f"camera f={cal.camera.focal:.0f}px ({cal.camera.source}), height {c[1]:.2f} m", WHITE))
    lines += [(f"REJECT: {x}", RED) for x in cal.reasons] + [(f"warning: {x}", ORANGE) for x in cal.warnings]
    _panel(img, lines, 0.8)
    return _save(out, img)


def save_homography_debug(cal: Calibration, out: str) -> str:
    w, h = cal.image_size if cal.image_size[0] else (1280, 720)
    base = cal.background.copy() if cal.background is not None else _blank(w, h)
    hom = cal.homography
    if hom is None:
        _panel(base, [("homography unavailable", RED)] + [(x, RED) for x in cal.reasons])
        return _save(out, base)
    img = base.copy()
    half = PITCH_WIDTH_M / 2

    def line(a, b, col, th=1):
        pts = [hom.ground_to_image(*(np.array(a) + s * (np.array(b) - np.array(a))))
               for s in np.linspace(0, 1, 60)]
        for p, q in zip(pts, pts[1:]):
            if p and q:
                cv2.line(img, _pt(p), _pt(q), col, th, cv2.LINE_AA)
    zs = list(np.arange(0, PITCH_LENGTH_M, 2.0)) + [PITCH_LENGTH_M]
    for z in zs:
        line((-half, z), (half, z), YELLOW)
        p = hom.ground_to_image(half, z)
        if p:
            _text(img, f"Z={z:g}", (p[0] + 8, p[1]), YELLOW, 0.5)
    for x in (-half, -half / 2, 0.0, half / 2, half):
        line((x, 0), (x, PITCH_LENGTH_M), CYAN if x == 0 else YELLOW, 2 if x == 0 else 1)
    for lm in cal.landmarks:
        g = hom.image_to_ground(*lm["pixel"])
        cv2.circle(img, _pt(lm["pixel"]), 5, GREEN if lm["inlier"] else RED, 2)
        if g and lm["name"] in WICKET_NAMES:
            _text(img, f"{lm['name']}: X={g[0]:.2f} Z={g[1]:.2f} m",
                  (lm["pixel"][0] + 12, lm["pixel"][1] + 24), MAGENTA, 0.65)
    sep = cal.checks.get("mapped_wicket_distance_m")
    info = [(f"status {cal.status}  RMS {cal.reprojection_rms_px:.2f} px  inliers {cal.inlier_count}", WHITE),
            ((f"wicket distance {sep:.2f} m (true {PITCH_LENGTH_M}), "
              f"{'independent' if cal.checks.get('wicket_check_independent') else 'NOT independent'} check")
             if sep is not None else "wicket distance not available", WHITE),
            ("GROUND PLANE ONLY - not for airborne ball positions", ORANGE)]
    _panel(img, info, 0.75)
    # top-down metric view
    S = 45.0
    x_half, z_min, z_max = 3.0, -2.0, PITCH_LENGTH_M + 2.0
    A = np.array([[S, 0, x_half * S], [0, -S, z_max * S], [0, 0, 1.0]])
    size = (int(2 * x_half * S), int((z_max - z_min) * S))
    src = base if hom.K is None or hom.dist is None or not np.any(hom.dist) \
        else cv2.undistort(base, hom.K, hom.dist)
    warp = cv2.warpPerspective(src, A @ hom.H_i2w, size)

    def td(x, z):
        return _pt(((x + x_half) * S, (z_max - z) * S))
    for z in zs:
        cv2.line(warp, td(-half, z), td(half, z), YELLOW, 1)
        cv2.putText(warp, f"Z {z:g}", td(half + 0.1, z), cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1)
    for x in (-half, 0.0, half):
        cv2.line(warp, td(x, 0), td(x, PITCH_LENGTH_M), CYAN if x == 0 else YELLOW, 1)
        cv2.putText(warp, f"X {x:+.2f}", td(x - 0.35, -0.8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
    for lm in cal.landmarks:
        g = hom.image_to_ground(*lm["pixel"])
        if g:
            cv2.drawMarker(warp, td(*g), GREEN if lm["inlier"] else RED, cv2.MARKER_CROSS, 16, 2)
    k = img.shape[0] / warp.shape[0]
    warp = cv2.resize(warp, None, fx=k, fy=k)
    return _save(out, np.hstack([img, warp]))


def save_release_debug(frame, meta: VideoMeta, release: Optional[ReleaseInfo], out: str) -> str:
    img = frame.copy() if frame is not None else _blank(meta.width, meta.height)
    if release is None:
        _panel(img, [("release frame unavailable (no ball track)", RED)])
    else:
        lines = [(f"release frame {release.frame}", GREEN), (f"reason: {release.method}", WHITE),
                 (f"confidence {release.confidence:.2f}", WHITE)]
        if release.box:
            x1, y1, x2, y2, conf = release.box
            cv2.rectangle(img, _pt((x1, y1)), _pt((x2, y2)), (255, 0, 0), 4)
            _text(img, f"main bowler {conf:.2f}", (x1, y1 - 10), (255, 120, 0))
        else:
            lines.append(("no bowler bounding box at this frame", ORANGE))
        _panel(img, lines, 1.3)
    return _save(out, img)


def save_grid(path: str, frame_idx: int, out: str = "calibration_grid.png") -> None:
    fr = read_frame(path, frame_idx)
    if fr is None:
        raise RuntimeError("frame not found")
    h, w = fr.shape[:2]
    for y in range(0, h, 100):
        cv2.line(fr, (0, y), (w, y), RED, 1)
        cv2.putText(fr, str(y), (4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
    for x in range(0, w, 100):
        cv2.line(fr, (x, 0), (x, h), (255, 0, 0), 1)
        cv2.putText(fr, str(x), (x + 4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    _save(out, fr)


# ============================================================================
# JSON REPORT AND CONSOLE OUTPUT
# ============================================================================
def to_jsonable(o):
    """numpy -> Python, NaN / inf -> null."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def _cand_dict(f: int, c: Candidate) -> Dict[str, Any]:
    w, h = c.sides
    return dict(frame=f, u=c.u, v=c.v, confidence=c.conf, diameter_px=c.diameter,
                long_side_px=c.long_side, truncated=c.truncated, width_px=w, height_px=h,
                size_spread_px=c.size_spread)


def _record2d_dict(r: Record2D) -> Dict[str, Any]:
    return dict(frame=r.frame, time_s=r.t, status=r.status, source=r.source,
                raw_px=[r.raw.u, r.raw.v] if r.raw else None,
                confidence=r.raw.conf if r.raw else None, predicted_px=r.predicted,
                filtered_px=r.filtered if r.measured else None,
                prediction_only_px=None if r.measured else r.filtered,
                velocity_px_s=r.velocity, innovation_px=r.innovation, nis=r.nis,
                covariance=r.covariance, measurement_sigma_px=r.measurement_noise_px,
                bounce_reset=r.bounce_reset, missed_frames=r.missed, track_segment=r.segment,
                rejected=[dict(u=c.u, v=c.v, confidence=c.conf, reason=why) for c, why in r.rejected])


def _segment(r: Record2D, release: Optional[ReleaseInfo], bounce: Optional[BounceResult]) -> str:
    if release is not None and r.frame < release.frame:
        return "before_release"
    if bounce is not None and bounce.t is not None and r.t >= bounce.t - BOUNCE_GUARD_S:
        return "at_or_after_bounce"
    return "pre_bounce"


def _record3d_dict(r: Record3D, velocity_known: bool) -> Dict[str, Any]:
    """`velocity_known`: the whole segment has enough measurements for the smoother to define it."""
    # measured, filtered and prediction-only positions are kept in separate fields
    def part(x, a, b):
        return None if x is None else x[a:b]
    best = r.smoothed if r.smoothed is not None else r.filtered
    return dict(frame=r.frame, time_s=r.t, status=r.status, reason=r.reason, track_segment=r.segment,
                missed_frames=r.missed, velocity_initialized=r.velocity_initialized,
                raw_xyz_m=r.raw, measurement_covariance=r.R,
                predicted_xyz_m=part(r.predicted, 0, 3), predicted_covariance=r.predicted_cov,
                filtered_xyz_m=part(r.filtered, 0, 3) if r.measured else None,
                smoothed_xyz_m=part(r.smoothed, 0, 3) if r.measured else None,
                prediction_only_xyz_m=None if r.measured else part(best, 0, 3),
                filtered_velocity_ms=part(r.filtered, 3, 6) if r.velocity_initialized else None,
                filtered_covariance=r.filtered_cov,
                smoothed_velocity_ms=part(r.smoothed, 3, 6) if velocity_known else None,
                smoothed_covariance=r.smoothed_cov,
                speed_ms=None if r.smoothed is None or not velocity_known
                else float(np.linalg.norm(r.smoothed[3:])),
                innovation_mahalanobis_sq=r.nis, confidence_3d=r.confidence)


def _measurement_dict(m: Measurement3D, camera: Optional[CameraModel]) -> Dict[str, Any]:
    cov = measurement_covariance(m, camera, m.depth_m) if m.valid and camera is not None else None
    return dict(frame=m.frame, time_s=m.t, valid=m.valid, reason=m.reason, center_px=m.center_px,
                camera_xyz_m=m.camera_xyz, xyz_m=m.position, covariance_m2=cov, depth_m=m.depth_m,
                depth_sigma_random_m=m.depth_sigma_m, depth_sigma_systematic_m=m.depth_sigma_systematic_m,
                depth_quality=m.depth_quality, box_aspect=m.aspect, raw_diameter_px=m.raw_diameter_px,
                corrected_diameter_px=m.corrected_diameter_px)


def _capture_dict(c: Optional[Capture]):
    return None if c is None else dict(frame=c.frame, time_s=c.t, pixel=c.px, xyz_m=c.world,
                                       sigma_xyz_m=c.sigma_xyz_m)


COORDINATE_FRAMES = dict(
    image="pixels of the ORIGINAL decoded frame, u right, v down (distortion not removed)",
    camera="metres, origin at the camera centre, x right, y down, z forward",
    world="metres, origin on the ground at the near wicket centre; X lateral (+ camera right), "
          "Y up, Z along the pitch (far wicket at Z = 20.12)",
    time="seconds from the first frame")


def _speed_dict(speed: SpeedResult) -> Dict[str, Any]:
    ok = speed.ok
    return dict(c1=_capture_dict(speed.c1), c2=_capture_dict(speed.c2), method=speed.method,
                used_fallback=speed.used_fallback, status="valid" if ok else "invalid",
                reason=None if ok else speed.reason,
                distance_m=speed.distance_m if speed.c2 else None,
                time_interval_s=speed.dt_s if speed.c2 else None,
                speed_ms=speed.speed_ms if ok else None, speed_kmh=speed.speed_kmh if ok else None,
                unvalidated_speed_kmh=None if ok or not speed.c2 else speed.speed_kmh,
                random_sigma_kmh=speed.random_sigma_kmh, systematic_sigma_kmh=speed.systematic_sigma_kmh,
                uncertainty=speed.uncertainty, checks=speed.checks)


def build_report(meta: VideoMeta, cal: Calibration, roi, raw: Candidates, selection, release, rec2d,
                 meas, rec3d, bounce, speed: SpeedResult, warnings: List[str]) -> Dict[str, Any]:
    ok = speed.ok
    return dict(
        frame_speeds=frame_speeds(rec3d),
        schema_version="5.0",
        coordinate_frames=COORDINATE_FRAMES,
        status="valid" if ok else "invalid",
        rejection_reason=None if ok else speed.reason,
        video=dict(path=meta.path, width=meta.width, height=meta.height, fps_container=meta.fps_container,
                   fps=meta.fps, n_frames=meta.n_frames, timing_source=meta.timing_source,
                   timestamps_s=meta.times),
        calibration=cal.to_dict(),
        search_roi_px=list(roi),
        raw_ball_detections=[_cand_dict(f, c) for f in sorted(raw) for c in raw[f]],
        track=None if selection is None else dict(
            candidate_tracks=selection.n_tracks, low_confidence=selection.low_confidence,
            frames=[f for f, _ in selection.track],
            excluded=[dict(_cand_dict(f, c), reason=why) for (f, c), why in selection.excluded.items()]),
        release=None if release is None else dict(
            frame=release.frame, time_s=float(meta.times[min(release.frame, meta.n_frames - 1)]),
            method=release.method, bowler_box=release.box, confidence=release.confidence),
        kalman_2d=[dict(_record2d_dict(r), segment=_segment(r, release, bounce)) for r in rec2d],
        reconstruction_3d=[_measurement_dict(m, cal.camera) for _, m in sorted(meas.items())],
        kalman_3d=[_record3d_dict(r, r.segment in {q.segment for q in rec3d if q.velocity_initialized})
                   for r in rec3d],
        bounce=None if bounce is None else dict(bounce.__dict__),
        speed=dict(c1=_capture_dict(speed.c1), c2=_capture_dict(speed.c2), method=speed.method,
                   used_fallback=speed.used_fallback, estimate_source=SPEED_ESTIMATE_SOURCE,
                   speed_method=SPEED_METHOD, window_m=[WINDOW_MIN_M, WINDOW_MAX_M] if SPEED_METHOD == "window" else None,
                   distance_m=speed.distance_m if speed.c2 else None,
                   time_interval_s=speed.dt_s if speed.c2 else None,
                   speed_ms=speed.speed_ms if ok else None, speed_kmh=speed.speed_kmh if ok else None,
                   unvalidated_speed_kmh=None if ok or not speed.c2 else speed.speed_kmh,
                   random_sigma_kmh=speed.random_sigma_kmh,
                   systematic_sigma_kmh=speed.systematic_sigma_kmh,
                   uncertainty=speed.uncertainty, checks=speed.checks, diagnostics=speed.diagnostics),
        confidence=dict(score=speed.confidence, level=speed.confidence_level,
                        components=speed.confidence_components),
        warnings=warnings + cal.warnings + speed.warnings,
        config=dict(diameter_correction=DIAMETER_CORRECTION,
                    diameter_correction_calibrated=DIAMETER_CORRECTION_CALIBRATED,
                    ball_box_padding_px=BALL_BOX_PADDING_PX, ball_diameter_m=BALL_DIAMETER_M,
                    pitch_length_m=PITCH_LENGTH_M, pitch_width_m=PITCH_WIDTH_M,
                    gravity_ms2=GRAVITY_MS2, kf2d_accel_psd=KF2D_ACCEL_PSD, kf3d_accel_psd=KF3D_ACCEL_PSD,
                    drag_coefficient_per_m=DRAG_COEFF_PER_M, drag_rel_uncertainty=DRAG_REL_UNCERTAINTY,
                    allow_c2_fallback=ALLOW_C2_FALLBACK, timestamp_sigma_s=TIMESTAMP_SIGMA_S,
                    rolling_shutter_readout_s=ROLLING_SHUTTER_READOUT_S,
                    allow_estimated_intrinsics=ALLOW_ESTIMATED_INTRINSICS,
                    plausible_kmh=[MIN_PLAUSIBLE_KMH, MAX_PLAUSIBLE_KMH],
                    max_ball_speed_ms=MAX_BALL_SPEED_MS),
        accuracy_note="Uncertainty figures are model-based estimates, not validated accuracy. "
                      "Validate against radar on representative videos.")


def write_report(report: Dict[str, Any], path: str) -> str:
    with open(path, "w") as fh:
        json.dump(to_jsonable(report), fh, indent=1, allow_nan=False)
    print("  saved", path)
    return path


def print_track_table(rec2d: List[Record2D], rec3d: List[Record3D]) -> None:
    by3 = {r.frame: r for r in rec3d}
    print("\n  frame  time(s)  2-D        filtered px    diam   raw X,Y,Z (m)          "
          "estimate X,Y,Z (m)     3-D")
    t0 = rec2d[0].t if rec2d else 0.0
    for r in rec2d:
        q = by3.get(r.frame)

        def xyz(a):
            return "-" if a is None else f"{a[0]:6.2f},{a[1]:5.2f},{a[2]:6.2f}"
        diam = f"{r.raw.diameter:5.1f}" if r.raw else "    -"
        print(f"  {r.frame:5d}  {r.t - t0:7.4f}  {r.status:9s}  {r.filtered[0]:6.0f},{r.filtered[1]:5.0f}  "
              f"{diam}  {xyz(q.raw if q else None):21s}  "
              f"{xyz(q.state(SPEED_ESTIMATE_SOURCE)[:3] if q is not None and q.smoothed is not None else None):21s}"
              f"  {q.status if q else 'not used'}")
    print()


def print_frame_speeds(rec3d: List[Record3D]) -> None:
    rows = frame_speeds(rec3d)
    if not rows:
        return
    print("\n  FRAME-BY-FRAME BALL SPEED (Kalman velocity, model quantity; 'raw step' = unfiltered, very noisy)")
    print("  frame  time(s)  status      speed km/h   +/-1sig   along-pitch km/h   raw step km/h")
    t0 = rows[0]["time_s"]
    f = lambda v, w, d=1: f"{v:{w}.{d}f}" if v is not None else " " * (w - 1) + "-"
    for r in rows:
        print(f"  {r['frame']:5d}  {r['time_s'] - t0:7.4f}  {r['status']:9s}  {f(r['speed_kmh'], 10)}  "
              f"{f(r['speed_sigma_kmh'], 8)}  {f(r['longitudinal_kmh'], 16)}  {f(r['raw_step_kmh'], 13)}")
    print()


def print_report(res: SpeedResult, title: str = "RESULT (3-D Kalman, pre-bounce, accepted measurements only)") -> None:
    print("--- " + title)
    if res.c1 and res.c2:
        print(f"    C1 frame {res.c1.frame} -> C2 frame {res.c2.frame} | method = {res.method}"
              + ("   ** FALLBACK **" if res.used_fallback else ""))
        print(f"    C1 {tuple(round(v, 2) for v in res.c1.world)} | C2 {tuple(round(v, 2) for v in res.c2.world)}")
        print(f"    distance {res.distance_m:.2f} m in {res.dt_s * 1000:.1f} ms")
    if res.ok:
        print(f"    VALID: {res.speed_ms:.2f} m/s = {res.speed_kmh:.1f} km/h")
        u = res.uncertainty
        print(f"    model uncertainty (1 sigma): random {res.random_sigma_kmh:.1f}, "
              f"systematic {res.systematic_sigma_kmh:.1f}, total {u['total_kmh']:.1f} km/h")
        print("      " + ", ".join(f"{k[:-4].replace('_', ' ')} {u[k]:.1f}" for k in (
            "endpoint_position_kmh", "timestamp_jitter_kmh", "ball_size_scale_kmh", "focal_length_kmh",
            "rolling_shutter_kmh", "drag_model_kmh")))
        print(f"    confidence: {res.confidence_level} ({res.confidence:.2f})")
    else:
        print(f"    INVALID - no speed reported. Reason: {res.reason}")
        if res.c2:
            print(f"    (rejected candidate value for debugging: {res.speed_kmh:.1f} km/h)")
    for w in res.warnings:
        print("    warning:", w)


# ============================================================================
# PIPELINE
# ============================================================================
def analyze(meta: VideoMeta, cal: Calibration, raw: Candidates, roi,
            person_provider: Optional[Callable[[Sequence[int]], Dict[int, List[Box]]]],
            frame_reader: Callable[[int], Optional[np.ndarray]], output_dir: str,
            warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    """Everything after model inference on the ball: tracking -> speed -> outputs."""
    os.makedirs(output_dir, exist_ok=True)

    def out(name):
        return os.path.join(output_dir, name)
    warnings = list(warnings or [])
    scale = resolution_scale(meta.width, meta.height)
    cands = remove_static_candidates(raw, meta.times, scale)
    selection = select_ball_track(cands, meta.times, scale) if cands else None
    release, bounce, bounce_xyz = None, None, None
    recon: Optional[Dict[str, Any]] = None
    gc: Optional[Dict[str, Any]] = None
    rec2d: List[Record2D] = []
    rec3d: List[Record3D] = []
    meas: Dict[int, Measurement3D] = {}
    post: List[Measurement3D] = []

    if selection is None:
        speed = SpeedResult(False, "no ball flight found after false-detection removal")
    else:
        first = selection.track[0][0]
        people = person_provider(list(release_window(first, meta.fps))) if person_provider else {}
        release = find_release_frame(select_main_person(people), first, meta.fps)
        release.frame = min(max(release.frame, 0), meta.n_frames - 1)
        print(f"Release frame: {release.frame}  ({release.method}, conf {release.confidence:.2f}) | "
              f"first ball frame: {first}")
        rec2d = run_kalman_2d(selection, cands, meta.times, scale)
        excluded_before = sum(r.frame < release.frame for r in rec2d)
        if excluded_before:
            warnings.append(f"{excluded_before} tracked point(s) before the release frame excluded")
        result = analyze_flight(rec2d, cal, release, meta.times, meta.timing_source, selection.low_confidence,
                                (meta.width, meta.height), scale)
        speed, bounce, meas, rec3d = result.speed, result.bounce, result.meas, result.rec3d
        post, bounce_xyz = result.post, result.bounce_xyz
        recon, gc = result.reconstruction, result.ground_contact
        if result.size_inflation > 1.05:
            warnings.append("ball box sizes are noisier than modelled: depth noise inflated "
                            f"x{result.size_inflation:.2f}")
        if bounce.frame is not None:
            print(f"Bounce {bounce.status} at frame {bounce.frame}: {bounce.evidence}; "
                  f"using {sum(r.measured for r in result.pre)} pre-bounce detections")
        elif result.pre:
            print("No bounce detected in the track - using the whole post-release track")
        print_track_table(rec2d, rec3d)

    track_frame = frame_reader(rec2d[0].frame if rec2d else 0)
    excluded = selection.excluded if selection else {}
    save_ball_track_debug(track_frame, meta, roi, raw, rec2d, excluded, release, out("ball_track_debug.png"))
    save_2d_kalman_debug(track_frame, meta, rec2d, excluded, out("ball_2d_kalman_debug.png"))
    save_3d_kalman_debug(rec3d, speed, release, bounce, bounce_xyz, post, out("ball_3d_kalman_debug.png"),
                         speed.reason)
    save_line_calibration_debug(cal, out("line_calibration_debug.png"))
    save_homography_debug(cal, out("homography_debug.png"))
    save_release_debug(frame_reader(release.frame) if release else track_frame, meta, release,
                       out("release_debug.png"))
    report = build_report(meta, cal, roi, raw, selection, release, rec2d, meas, rec3d, bounce, speed, warnings)
    report["reconstruction_validation"], report["ground_contact_check"] = recon, gc
    ledger = build_observation_ledger(raw, cands, selection, rec2d, release.frame if release else None,
                                      bounce, meas, rec3d)
    report["observation_ledger"], report["track_losses"] = ledger, track_losses(rec2d)
    write_report(report, out("report.json"))
    print_frame_speeds(rec3d)
    print_report(speed, "SPEED: first measured point -> last measured point before the bounce "
                        "(3-D Kalman, accepted measurements only)" if SPEED_METHOD != "window" else
                        "RESULT (C1 -> C2 5-8 m window, 3-D Kalman, accepted measurements only)")
    return report


def _load(path, label, required=False):
    if path and os.path.isfile(path):
        from ultralytics import YOLO
        return YOLO(path)
    msg = f"{label} model not found: {path!r}"
    if required:
        raise FileNotFoundError(msg + ". Edit the path at the top of the file or pass it on the command line.")
    if path:
        print("  WARNING:", msg, "-> skipping")
    return None


def process_video(video_path: str, ball_model, bowler_model, stump_model, pitch_model,
                  output_dir: str, intrinsics_path: Optional[str] = None,
                  landmarks_path: Optional[str] = None) -> Dict[str, Any]:
    fps, width, height = video_info(video_path)
    print(f"Video: {width}x{height} @ {fps:.2f} fps (container)")
    cap = cv2.VideoCapture(video_path)
    n_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print("Calibration (automatic line-based) ...")
    print("  intrinsics: " + (f"file {intrinsics_path}" if intrinsics_path else
                              "none supplied; focal length " + ("will be ESTIMATED from the scene (low confidence)"
                                                                if ALLOW_ESTIMATED_INTRINSICS else
                                                                "is NOT estimated (use --intrinsics, or "
                                                                "--allow-estimated-intrinsics for a low-confidence result)")))
    cal = calibrate(sample_calibration_frames(video_path, n_hint), stump_model, pitch_model,
                    intrinsics_path, landmarks_path)
    print(f"  status: {cal.status}")
    for a in cal.attempts:
        print(f"  - {a['source']}: {a['status']}" + (f" ({a['reason']})" if a["reason"] else ""))
    for r in cal.reasons:
        print("  REJECTED:", r)
    for w in cal.warnings:
        print("  warning:", w)
    if cal.camera is not None:
        c = cal.camera.center
        print(f"  camera: f = {cal.camera.focal:.0f} px ({cal.camera.source}), {c[1]:.2f} m high, "
              f"{-c[2]:.2f} m behind the near wicket, reprojection {cal.reprojection_rms_px:.2f} px")
    roi = compute_search_roi(width, height, cal)
    print(f"Search ROI (px): {roi}  ({roi[2] - roi[0]}x{roi[3] - roi[1]})")

    print("Detecting ...")
    SCALE_HITS.clear()
    raw, n_frames, cv_ts = run_detection(video_path, ball_model, roi)
    if n_frames < 2:
        raise RuntimeError("video has fewer than 2 decodable frames")
    fps_used, times, source, warnings = resolve_timing(fps, n_frames, get_timestamps(video_path, n_frames), cv_ts)
    for w in warnings:
        print("  note:", w)
    meta = VideoMeta(video_path, width, height, fps, fps_used, n_frames, times, source)
    n_raw = sum(len(v) for v in raw.values())
    print(f"{n_frames} frames @ {fps_used:.2f} fps | {n_raw} raw ball detections in {len(raw)} frames | "
          f"timing: {source}")
    print("  raw hits per crop scale:", dict(sorted(SCALE_HITS.items())))
    if n_raw < 10:
        print("  Very few ball detections. Try: lower DETECT_CONF, add scales to DETECT_SCALES, "
              "or check the ROI in ball_track_debug.png")

    def people_in(indices):
        found = ((i, detect_persons(fr, bowler_model)) for i, fr in read_frames(video_path, indices))
        return {i: boxes for i, boxes in found if boxes}
    return analyze(meta, cal, raw, roi, people_in if bowler_model is not None else None,
                   lambda i: read_frame(video_path, i), output_dir, warnings)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cricket ball speed: line calibration + 2-D/3-D Kalman")
    ap.add_argument("--video", default=VIDEO_PATH)
    ap.add_argument("--ball-model", default=BALL_MODEL_PATH)
    ap.add_argument("--bowler-model", default=BOWLER_MODEL_PATH)
    ap.add_argument("--stump-model", default=STUMP_MODEL_PATH)
    ap.add_argument("--pitch-model", default=PITCH_MODEL_PATH)
    ap.add_argument("--intrinsics", default=CAMERA_INTRINSICS_PATH)
    ap.add_argument("--landmarks", default=PITCH_LANDMARKS_PATH)
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--demo", action="store_true", help="synthetic end-to-end self-check (no models needed)")
    ap.add_argument("--grid", type=int, nargs="?", const=0, help="save a pixel grid of the given frame")
    ap.add_argument("--calibrate-camera", metavar="DIR_OR_VIDEO", help="chessboard photos folder or video")
    ap.add_argument("--allow-estimated-intrinsics", action="store_true",
                    help="opt in to focal length estimated from the pitch (low confidence)")
    ap.add_argument("--board", default="9x6", help="inner corners, e.g. 9x6")
    ap.add_argument("--calibrate-ball-size", action="append", metavar="FILE:METRES",
                    help="video/image of a ball at a measured distance (repeat for several)")
    ap.add_argument("--ball-size", metavar="JSON", help="file written by --calibrate-ball-size")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres")
    args, _ = ap.parse_known_args(argv)      # tolerate notebook kernel arguments

    if args.allow_estimated_intrinsics:
        global ALLOW_ESTIMATED_INTRINSICS
        ALLOW_ESTIMATED_INTRINSICS = True
    if args.demo:
        demo(os.path.join(args.output_dir, "demo_output"))
        return 0
    if args.calibrate_camera:
        cols, rows = (int(x) for x in args.board.lower().split("x"))
        calibrate_camera_from_chessboard(args.calibrate_camera, (cols, rows), args.square,
                                         os.path.join(args.output_dir, "camera_intrinsics.json"))
        return 0
    if args.calibrate_ball_size:
        if not args.intrinsics:
            ap.error("--calibrate-ball-size needs --intrinsics")
        samples = [(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in args.calibrate_ball_size]
        os.makedirs(args.output_dir, exist_ok=True)
        calibrate_ball_size(samples, _load(args.ball_model, "ball", required=True), args.intrinsics,
                            os.path.join(args.output_dir, "ball_size.json"))
        return 0
    if args.ball_size:
        apply_ball_size_calibration(args.ball_size)
    if not os.path.isfile(args.video):
        raise FileNotFoundError(f"Video not found: {args.video!r}. Edit VIDEO_PATH or pass --video.")
    if args.grid is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        save_grid(args.video, args.grid, os.path.join(args.output_dir, "calibration_grid.png"))
        return 0
    if args.intrinsics and not os.path.isfile(args.intrinsics):
        raise FileNotFoundError(f"intrinsics file not found: {args.intrinsics!r}")
    if args.landmarks and not os.path.isfile(args.landmarks):
        raise FileNotFoundError(f"landmark file not found: {args.landmarks!r}")
    ball = _load(args.ball_model, "ball", required=True)
    process_video(args.video, ball, _load(args.bowler_model, "bowler"), _load(args.stump_model, "stump"),
                  _load(args.pitch_model, "pitch"), args.output_dir, args.intrinsics, args.landmarks)
    return 0


# ============================================================================
# SYNTHETIC SCENE  (used by --demo and by the tests; never used for real videos)
# ============================================================================
def synthetic_camera(width=1080, height=1920, focal=1800.0, position=(0.25, 2.4, -9.0),
                     target=(0.0, 0.4, 10.0), dist=None) -> CameraModel:
    C = _FLIP_Y @ np.asarray(position, float)
    fwd = _FLIP_Y @ np.asarray(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0.0, 1.0, 0.0], fwd)
    right /= np.linalg.norm(right)
    R = np.vstack([right, np.cross(fwd, right), fwd])
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    return CameraModel(K, np.zeros(5) if dist is None else np.asarray(dist, float), R, -R @ C, "calibrated_file")


def synthetic_delivery(fps=60.0, p0=(0.25, 2.1, 18.5), v0=(-0.5, -2.0, -33.0), bounce=True,
                       restitution=0.65, z_end=1.5, times=None, drag: Optional[float] = None,
                       swing=(0.0, 0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """Flight with gravity, quadratic air drag (`drag` per metre, default DRAG_COEFF_PER_M), an optional
    constant extra acceleration `swing` and one bounce. Integrated with its own fine time step,
    independently of the filter. Returns (times, positions, bounce time)."""
    if times is None:
        times = np.arange(0, int(1.5 * fps)) / fps
    drag = DRAG_COEFF_PER_M if drag is None else drag
    p, v, t_prev = np.array(p0, float), np.array(v0, float), 0.0
    out_t, out_p, t_b = [], [], None
    g = np.array([0.0, -GRAVITY_MS2, 0.0]) + np.asarray(swing, float)
    r = BALL_DIAMETER_M / 2

    def accel(vel):
        return g - drag * np.linalg.norm(vel) * vel
    for t in times:
        steps = max(1, int(math.ceil((t - t_prev) / 2.5e-4)))
        h = (t - t_prev) / steps
        for k in range(steps):
            mid = v + 0.5 * h * accel(v)                      # midpoint (RK2)
            new, vel = p + h * mid, v + h * accel(mid)
            if bounce and t_b is None and new[1] < r and vel[1] < 0:
                frac = float(np.clip((p[1] - r) / max(p[1] - new[1], 1e-12), 0.0, 1.0))
                t_b = t_prev + (k + frac) * h
                hit = p + frac * (new - p)
                out = v + frac * (vel - v)
                vel = np.array([out[0] * 0.9, -out[1] * restitution, out[2] * 0.85])
                new = hit + (1 - frac) * h * vel
            p, v = new, vel
        t_prev = t
        if p[2] < z_end:
            break
        out_t.append(t)
        out_p.append(p.copy())
    return np.array(out_t), np.array(out_p), t_b


def sphere_box(camera: CameraModel, position) -> Tuple[float, float]:
    """Exact image box (width, height) of the cricket ball at a world position (perspective + lens)."""
    c = camera.to_camera(position)[0]
    dist = float(np.linalg.norm(c))
    r = BALL_DIAMETER_M / 2
    axis = c / dist
    a = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    ang = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    rim = c * (1 - (r / dist) ** 2) + r * math.sqrt(1 - (r / dist) ** 2) * (
        np.outer(np.cos(ang), a) + np.outer(np.sin(ang), b))
    px, _ = cv2.projectPoints(rim.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), camera.K, camera.dist)
    w, h = np.ptp(px.reshape(-1, 2), axis=0)
    return float(w), float(h)


def synthetic_candidates(camera: CameraModel, positions, start_frame=0, center_sigma=0.0, diam_sigma=0.0,
                         conf=0.8, seed=0, drop=(), box_scale=1.0) -> Candidates:
    """`diam_sigma` is applied INDEPENDENTLY to width and height, as a detector's box noise is."""
    rng = np.random.default_rng(seed)
    px = camera.project(positions)
    out: Candidates = {}
    for i, ((u, v), pos) in enumerate(zip(px, positions)):
        if i in drop:
            continue
        bw, bh = sphere_box(camera, pos)
        w, h = np.maximum(np.array([bw, bh]) * box_scale + rng.normal(0, diam_sigma, 2), 0.5).tolist()
        out[start_frame + i] = [Candidate(float(u + rng.normal(0, center_sigma)),
                                          float(v + rng.normal(0, center_sigma)), conf, min(w, h), max(w, h),
                                          False, w, h)]
    return out


def synthetic_wicket_box(camera: CameraModel, z: float) -> Tuple[float, float, float, float, float]:
    # 0.711 m (stump height) is used here only to DRAW test data; calibration never uses stump height
    base = camera.project([(-WICKET_WIDTH_M / 2, 0, z), (0, 0, z), (WICKET_WIDTH_M / 2, 0, z)])
    top = camera.project([(0, 0.711, z)])
    return float(base[0, 0]), float(top[0, 1]), float(base[2, 0]), float(base[1, 1]), 0.9


def render_synthetic_pitch(camera: CameraModel, width=1080, height=1920) -> np.ndarray:
    ss = 2
    img = np.full((height * ss, width * ss, 3), (45, 125, 50), np.uint8)

    def poly(world, color):
        p = camera.project(world) * ss
        cv2.fillPoly(img, [np.round(p * 16).astype(np.int32)], color, cv2.LINE_AA, 4)

    def ground_rect(x0, x1, z0, z1, color):
        edge = [(x, 0, z0) for x in np.linspace(x0, x1, 20)] + [(x1, 0, z) for z in np.linspace(z0, z1, 60)] \
               + [(x, 0, z1) for x in np.linspace(x1, x0, 20)] + [(x0, 0, z) for z in np.linspace(z1, z0, 60)]
        poly(np.array(edge), color)
    half = PITCH_WIDTH_M / 2
    ground_rect(-half, half, -1.5, PITCH_LENGTH_M + 1.5, (110, 165, 200))
    for z in (0.0, 1.22, PITCH_LENGTH_M - 1.22, PITCH_LENGTH_M):
        ground_rect(-1.32, 1.32, z - 0.025, z + 0.025, (245, 245, 245))
    for z in (PITCH_LENGTH_M, 0.0):
        for x in (-0.095, 0.0, 0.095):
            poly([(x - 0.019, 0, z), (x + 0.019, 0, z), (x + 0.019, 0.711, z), (x - 0.019, 0.711, z)],
                 (60, 90, 150))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


class _StaticBoxes:
    def __init__(self, boxes):
        a = np.asarray(boxes, float).reshape(-1, 5)
        self.xyxy, self.conf, self.cls = a[:, :4], a[:, 4], np.zeros(len(a))

    def __len__(self):
        return len(self.conf)


class StaticModel:
    """Minimal stand-in for an ultralytics model (synthetic tests only)."""
    names = {0: "stump"}

    def __init__(self, boxes):
        self.boxes = _StaticBoxes(boxes)

    def predict(self, *_a, **_k):
        return [type("R", (), {"boxes": self.boxes, "masks": None, "keypoints": None})()]


def demo(output_dir: str = "demo_output") -> Dict[str, Any]:
    """Render a synthetic pitch, calibrate from it automatically, and measure a known delivery."""
    w, h, fps, release = 1080, 1920, 60.0, 8
    cam = synthetic_camera(w, h)
    background = render_synthetic_pitch(cam, w, h)
    stumps = StaticModel([synthetic_wicket_box(cam, 0.0), synthetic_wicket_box(cam, PITCH_LENGTH_M)])
    os.makedirs(output_dir, exist_ok=True)
    intr = os.path.join(output_dir, "demo_intrinsics.json")
    with open(intr, "w") as fh:
        json.dump(dict(camera_matrix=cam.K.tolist(), dist_coeffs=[0] * 5, image_size=[w, h]), fh)
    cal = calibrate([background] * 5, stumps, intrinsics_path=intr)
    t, pos, t_b = synthetic_delivery(fps)
    raw = synthetic_candidates(cam, pos, release, center_sigma=0.8, diam_sigma=0.25, seed=4, drop=(6,))
    raw.setdefault(release + 9, []).append(Candidate(220.0, 700.0, 0.3, 7.0, 7.0))
    n = release + len(t) + 10
    meta = VideoMeta("synthetic", w, h, fps, fps, n, np.arange(n) / fps, "ffprobe")
    hand = cam.project([pos[0]])[0]
    people = {f: [(float(hand[0] - 40), float(hand[1] + 2 * abs(f - release) + 4),
                   float(hand[0] + 40), float(hand[1] + 190), 0.9)] for f in range(0, release + 8)}
    report = analyze(meta, cal, raw, compute_search_roi(w, h, cal),
                     lambda idx: {i: people[i] for i in idx if i in people},
                     lambda i: background.copy(), output_dir, ["synthetic demo data"])
    truth = None
    s = report["speed"]
    if s["c1"] and s["c2"]:
        a, b = s["c1"]["frame"] - release, s["c2"]["frame"] - release
        truth = float(np.linalg.norm(pos[b] - pos[a]) / (t[b] - t[a]) * 3.6)
        print(f"\nDEMO ground truth for the same C1-C2 frames: {truth:.1f} km/h | true bounce time "
              f"{t_b + release / fps:.3f}s")
    report["demo_truth_kmh"] = truth
    return report


if __name__ == "__main__":
    _rc = main()
    if _rc:                      # exit(0) in a notebook/IPython raises SystemExit and looks like a crash
        sys.exit(_rc)
