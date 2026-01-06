"""
Improved speed estimation module for BEV sequences + video overlay (MULTI-DEVICE).
Keeps:
- Speed text per frame
- Direction arrow in BEV
- Kalman smoothing for speed magnitude

CHANGE (Option A):
- Replaced per-frame median(dx, dy) displacement with RANSAC-based robust motion estimation
  using cv2.estimateAffinePartial2D(..., method=cv2.RANSAC), then refining translation from
  inlier displacements (median over inliers).
"""

import os
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import pandas as pd


# ---------------- STATIC CONFIGURATION ---------------- #
DEVICES = ["Dev0", "Dev3"]

FRAME_START = 49
FRAME_END = 149  # inclusive

FPS = 4.0        # frames per second of the original video
PPM = 80.0       # pixels per metre in the BEV domain
MARGIN_PX = 40   # padding added around the BEV image when generating it

# Feature tracking configuration
MAX_FEATURES = 1000
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 5
WIN_SIZE = (21, 21)
MAX_LEVEL = 3
LK_CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    30,
    0.01,
)  # Lucas–Kanade

# Output directory for saving BEV images, logs, and video
OUT_DIR = f"outputs_fn49_149"
os.makedirs(OUT_DIR, exist_ok=True)
LOG_FILE = os.path.join(OUT_DIR, "processing_log.csv")

# ---------- VIDEO OUTPUT CONFIG ---------- #
WRITE_VIDEO = True
VIDEO_PATH = os.path.join(OUT_DIR, "speed.mp4")
VIDEO_FPS = FPS
VIDEO_CODEC = "mp4v"

GAP_PX = 20  # requested separation between Dev0 and Dev3 panels

# Do not draw LK tracks
DRAW_TRACKS = False

ARROW_LEN_PX = 80
ARROW_THICKNESS = 3
ARROW_TIP_LENGTH = 0.25
SMOOTH_WINDOW = 5

# ---------- KALMAN SPEED SMOOTHING ---------- #
KF_SIGMA_Z = 1.2  # measurement noise
KF_SIGMA_A = 0.5  # process noise

# ---------- RANSAC (Option A) ---------- #
RANSAC_REPROJ_THRESH_PX = 3.0
RANSAC_MAX_ITERS = 2000
RANSAC_CONFIDENCE = 0.99
RANSAC_REFINE_ITERS = 10
RANSAC_MIN_INLIERS = 20


def log_step(log_entries: List[dict], step_name: str, message: str, status: str = "SUCCESS") -> None:
    entry = {"Step": step_name, "Message": message, "Status": status}
    log_entries.append(entry)
    pd.DataFrame(log_entries).to_csv(LOG_FILE, index=False)


def load_points(device_id: str) -> Optional[np.ndarray]:
    possible_paths = [
        f"outputs_fn49/{device_id}_points.npy",
        f"{device_id}_points.npy",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return np.load(path).astype(np.float32)
    return None


def generate_bev(device_id: str, pts_src: np.ndarray, img: np.ndarray, frame_idx: int) -> np.ndarray:
    world_m = np.array(
        [
            [0.0, 0.0], [3.0, 0.0],
            [0.0, 3.0], [3.0, 3.0],
            [0.0, 6.0], [3.0, 6.0],
        ],
        dtype=np.float32,
    )
    world_px = world_m * PPM
    world_px[:, 0] += MARGIN_PX
    world_px[:, 1] += MARGIN_PX

    bev_w = int(3.0 * PPM + 2 * MARGIN_PX)
    bev_h = int(6.0 * PPM + 2 * MARGIN_PX)
    bev_size = (bev_w, bev_h)

    H, _status = cv2.findHomography(pts_src, world_px)
    if H is None:
        raise RuntimeError(f"Homography computation failed for {device_id}.")

    bev = cv2.warpPerspective(img, H, bev_size)

    # Save BEVs per device (optional but useful)
    dev_dir = os.path.join(OUT_DIR, device_id)
    os.makedirs(dev_dir, exist_ok=True)
    save_path = os.path.join(dev_dir, f"bev_fn{frame_idx}.jpg")
    cv2.imwrite(save_path, bev)

    return bev


def load_bev_sequence(device_id: str) -> Tuple[List[int], List[np.ndarray]]:
    pts = load_points(device_id)
    frame_indices: List[int] = []
    bev_frames: List[np.ndarray] = []
    log_entries: List[dict] = []

    for idx in range(FRAME_START, FRAME_END + 1):
        if pts is None:
            log_step(log_entries, f"Load BEV ({device_id})", f"No calibration points for frame {idx}", status="WARNING")
            continue

        img_path = f"pictures/{device_id}_Image_w1920_h1200_fn{idx}.jpg"
        if not os.path.exists(img_path):
            img_path = f"{device_id}_Image_w1920_h1200_fn{idx}.jpg"
        if not os.path.exists(img_path):
            log_step(log_entries, f"Load BEV ({device_id})", f"Missing image for frame {idx}", status="WARNING")
            continue

        img = cv2.imread(img_path)
        if img is None:
            log_step(log_entries, f"Load BEV ({device_id})", f"Failed to read image for frame {idx}", status="WARNING")
            continue

        bev = generate_bev(device_id, pts, img, idx)
        frame_indices.append(idx)
        bev_frames.append(bev)
        log_step(log_entries, f"Load BEV ({device_id})", f"Generated BEV for frame {idx}")

    return frame_indices, bev_frames


def _ransac_dxdy_affine(
    valid_prev: np.ndarray,
    valid_curr: np.ndarray,
    thresh_px: float = RANSAC_REPROJ_THRESH_PX,
    min_inliers: int = RANSAC_MIN_INLIERS,
) -> Tuple[Optional[float], Optional[float], Optional[np.ndarray], float, int]:
    """
    Robustly estimate translation prev -> curr using RANSAC affine (partial).
    Returns:
      dx, dy, inlier_mask (N,), inlier_ratio, inlier_count
    """
    if valid_prev is None or valid_curr is None:
        return None, None, None, 0.0, 0
    if len(valid_prev) < max(10, min_inliers):
        return None, None, None, 0.0, 0

    M, inliers = cv2.estimateAffine2D(
        valid_prev,
        valid_curr,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(thresh_px),
        maxIters=int(RANSAC_MAX_ITERS),
        confidence=float(RANSAC_CONFIDENCE),
        refineIters=int(RANSAC_REFINE_ITERS),
    )

    if M is None or inliers is None:
        return None, None, None, 0.0, 0

    inlier_mask = inliers.reshape(-1).astype(bool)
    inlier_count = int(inlier_mask.sum())
    if inlier_count < int(min_inliers):
        return None, None, None, float(inlier_count) / float(len(valid_prev)), inlier_count

    dx = float(M[0, 2])
    dy = float(M[1, 2])
    inlier_ratio = float(inlier_count) / float(len(valid_prev))
    return dx, dy, inlier_mask, inlier_ratio, inlier_count


def estimate_speed_klt(
    prev_bev: np.ndarray,
    curr_bev: np.ndarray
) -> Tuple[float, float, float, Optional[np.ndarray], Optional[np.ndarray], bool, float, int, int]:
    """
    Returns:
      dy_px, dx_px, speed_kmh,
      valid_prev_pts (Nx2), valid_curr_pts (Nx2),
      ransac_ok, inlier_ratio, n_tracks, n_inliers
    """
    prev_gray = cv2.cvtColor(prev_bev, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bev, cv2.COLOR_BGR2GRAY)

    pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=7,
    )
    if pts is None or len(pts) == 0:
        return 0.0, 0.0, 0.0, None, None, False, 0.0, 0, 0

    pts = pts.reshape(-1, 1, 2)

    pts_next, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts,
        None,
        winSize=WIN_SIZE,
        maxLevel=MAX_LEVEL,
        criteria=LK_CRITERIA,
    )  # PyrLK sparse

    status = status.reshape(-1)
    valid_prev = pts[status == 1].reshape(-1, 2)
    valid_curr = pts_next[status == 1].reshape(-1, 2)

    n_tracks = int(len(valid_prev))
    if n_tracks < 10:
        return 0.0, 0.0, 0.0, None, None, False, 0.0, n_tracks, 0

    displacements = valid_curr - valid_prev  # Nx2
    dx_vals = displacements[:, 0]
    dy_vals = displacements[:, 1]

    # -------- Option A: RANSAC affine (partial) -> translation + refine by inlier medians --------
    dx_r, dy_r, inlier_mask, inlier_ratio, n_inliers = _ransac_dxdy_affine(
        valid_prev, valid_curr,
        thresh_px=RANSAC_REPROJ_THRESH_PX,
        min_inliers=RANSAC_MIN_INLIERS
    )

    ransac_ok = (dx_r is not None and dy_r is not None and inlier_mask is not None) 

    if ransac_ok:
        inl_disp = displacements[inlier_mask]
        dx_inl = inl_disp[:, 0]
        dy_inl = inl_disp[:, 1]

        positive_dy = dy_inl[dy_inl > 0]
        if len(positive_dy) >= 5:
            dy_est = float(np.median(positive_dy))
        else:
            dy_est = float(np.median(dy_inl))

        dx_est = float(np.median(dx_inl))
    else:
        # Fallback: original median logic on all tracks
        positive_dy = dy_vals[dy_vals > 0]
        if len(positive_dy) >= 5:
            dy_est = float(np.median(positive_dy))
        else:
            dy_est = float(np.median(dy_vals))
        dx_est = float(np.median(dx_vals))
        inlier_ratio = 0.0
        n_inliers = 0

    pixels_per_frame = abs(dy_est)
    meters_per_frame = pixels_per_frame / PPM
    speed_mps = meters_per_frame * FPS
    speed_kmh = speed_mps * 3.6

    return dy_est, dx_est, speed_kmh, valid_prev, valid_curr, ransac_ok, float(inlier_ratio), n_tracks, int(n_inliers)


def _rolling_median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    return float(np.median(np.array(vals, dtype=np.float32)))


class KalmanSpeedFilterCA:
    """
    1D Kalman filter with Constant-Acceleration (CA) model.
    State: [v, a]^T  where v is speed (m/s), a is acceleration (m/s^2)
    Measurement: v (m/s)
    """
    def __init__(self, dt: float, sigma_a: float = 1.0, sigma_z: float = 0.5):
        self.dt = float(dt)

        self.F = np.array([[1.0, self.dt],
                           [0.0, 1.0]], dtype=np.float32)

        self.H = np.array([[1.0, 0.0]], dtype=np.float32)

        self.x = np.zeros((2, 1), dtype=np.float32)
        self.P = np.eye(2, dtype=np.float32) * 10.0

        q = float(sigma_a) ** 2
        dt = self.dt
        self.Q = q * np.array([[dt**4 / 4.0, dt**3 / 2.0],
                               [dt**3 / 2.0, dt**2]], dtype=np.float32)

        r = float(sigma_z) ** 2
        self.R = np.array([[r]], dtype=np.float32)

        self.I = np.eye(2, dtype=np.float32)
        self.initialized = False

    def predict(self) -> float:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0, 0])

    def update(self, z_mps: float) -> float:
        z = np.array([[float(z_mps)]], dtype=np.float32)

        if not self.initialized:
            self.x[0, 0] = z[0, 0]
            self.x[1, 0] = 0.0
            self.P = np.eye(2, dtype=np.float32)
            self.initialized = True
            return float(self.x[0, 0])

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        self.P = (self.I - (K @ self.H)) @ self.P
        return float(self.x[0, 0])


def _annotate_frame(
    frame_bgr: np.ndarray,
    device_id: str,
    frame_idx: int,
    speed_kmh: float,
    dy_px: float,
    dx_px: float,
    arrow_dx: float,
    arrow_dy: float,
    speed_raw_kmh: Optional[float] = None,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Top-left label
    cv2.putText(
        out,
        f"{device_id}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Text overlay
    if speed_raw_kmh is None:
        text = f"frame {frame_idx} | speed: {speed_kmh:.2f} km/h | dy={dy_px:.2f}px dx={dx_px:.2f}px"
    else:
        text = (
            f"frame {frame_idx} | speed(kf): {speed_kmh:.2f} km/h | raw: {speed_raw_kmh:.2f} km/h | "
            f"dy={dy_px:.2f}px dx={dx_px:.2f}px"
        )

    cv2.putText(
        out,
        text,
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Direction arrow (car direction = -flow direction)
    start = (w // 2, h // 2)
    end = (int(start[0] + arrow_dx), int(start[1] + arrow_dy))
    cv2.arrowedLine(out, start, end, (0, 255, 0), ARROW_THICKNESS, tipLength=ARROW_TIP_LENGTH)

    return out


def _fit_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    scale = target_h / float(h)
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _stack_side_by_side(left: np.ndarray, right: np.ndarray, gap_px: int = 20) -> np.ndarray:
    # make same height
    h = max(left.shape[0], right.shape[0])
    left_r = _fit_to_height(left, h)
    right_r = _fit_to_height(right, h)

    gap = np.zeros((h, gap_px, 3), dtype=np.uint8)
    return np.concatenate([left_r, gap, right_r], axis=1)


def process_sequence(device_id: str) -> Tuple[pd.DataFrame, List[int], List[np.ndarray]]:
    frame_indices, bev_frames = load_bev_sequence(device_id)
    log_entries: List[dict] = []
    results = []

    dt = 1.0 / float(FPS) if FPS > 0 else 0.25
    kf = KalmanSpeedFilterCA(dt=dt, sigma_a=KF_SIGMA_A, sigma_z=KF_SIGMA_Z)

    for i in range(len(bev_frames) - 1):
        idx_prev = frame_indices[i]
        idx_curr = frame_indices[i + 1]

        dy, dx, speed_kmh_raw, p0, p1, ransac_ok, inlier_ratio, n_tracks, n_inliers = estimate_speed_klt(
            bev_frames[i], bev_frames[i + 1]
        )

        # Gate the Kalman measurement update on RANSAC success
        meas_ok = (p0 is not None and p1 is not None and bool(ransac_ok))

        v_pred_mps = kf.predict()

        if meas_ok:
            v_filt_mps = kf.update(speed_kmh_raw / 3.6)
        else:
            v_filt_mps = v_pred_mps

        speed_kmh_kf = v_filt_mps * 3.6

        results.append({
            "frame_prev": idx_prev,
            "frame_curr": idx_curr,
            "dy_pixels": dy,
            "dx_pixels": dx,
            "speed_kmh_raw": speed_kmh_raw,
            "speed_kmh_kf": speed_kmh_kf,
            "meas_ok": bool(meas_ok),
            "ransac_ok": bool(ransac_ok),
            "inlier_ratio": float(inlier_ratio),
            "n_tracks": int(n_tracks),
            "n_inliers": int(n_inliers),
        })

        log_step(
            log_entries,
            f"Speed Estimation ({device_id})",
            f"Frames {idx_prev}->{idx_curr}: dy={dy:.2f} px, dx={dx:.2f} px, "
            f"raw={speed_kmh_raw:.2f} km/h, kf={speed_kmh_kf:.2f} km/h, "
            f"ransac_ok={ransac_ok}, inliers={n_inliers}/{n_tracks} ({inlier_ratio:.2f}), meas_ok={meas_ok}",
        )

    df = pd.DataFrame(results)
    dev_dir = os.path.join(OUT_DIR, device_id)
    os.makedirs(dev_dir, exist_ok=True)
    df.to_csv(os.path.join(dev_dir, "speed_estimates.csv"), index=False)
    return df, frame_indices, bev_frames


def create_side_by_side_video(
    devA: str,
    devB: str,
    seqA: Tuple[pd.DataFrame, List[int], List[np.ndarray]],
    seqB: Tuple[pd.DataFrame, List[int], List[np.ndarray]],
) -> None:
    dfA, idxA, framesA = seqA
    dfB, idxB, framesB = seqB

    if not framesA or not framesB:
        print("Missing frames for one of the devices; cannot create combined video.")
        return

    # Use common frame indices only (align by frame number)
    mapA = {fi: fr for fi, fr in zip(idxA, framesA)}
    mapB = {fi: fr for fi, fr in zip(idxB, framesB)}
    common = sorted(set(mapA.keys()) & set(mapB.keys()))
    if len(common) < 2:
        print("Not enough overlapping frames between devices to create video.")
        return

    # For speed rows: pair i->i+1, so index by frame_curr
    rowA_by_curr = {int(r["frame_curr"]): r for _, r in dfA.iterrows()}
    rowB_by_curr = {int(r["frame_curr"]): r for _, r in dfB.iterrows()}

    # Determine output size from first stacked frame
    f0A = mapA[common[0]]
    f0B = mapB[common[0]]
    stacked0 = _stack_side_by_side(f0A, f0B, GAP_PX)
    out_h, out_w = stacked0.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, float(VIDEO_FPS), (out_w, out_h), True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at: {VIDEO_PATH}")

    # per-device arrow smoothing
    smA_dx: List[float] = []
    smA_dy: List[float] = []
    smB_dx: List[float] = []
    smB_dy: List[float] = []

    # First frame (no estimate yet)
    firstA = _annotate_frame(
        mapA[common[0]], devA, common[0],
        speed_kmh=0.0, dy_px=0.0, dx_px=0.0,
        arrow_dx=0.0, arrow_dy=-ARROW_LEN_PX,
        speed_raw_kmh=None,
    )
    firstB = _annotate_frame(
        mapB[common[0]], devB, common[0],
        speed_kmh=0.0, dy_px=0.0, dx_px=0.0,
        arrow_dx=0.0, arrow_dy=-ARROW_LEN_PX,
        speed_raw_kmh=None,
    )
    writer.write(_stack_side_by_side(firstA, firstB, GAP_PX))

    # Subsequent frames
    for k in range(1, len(common)):
        fi = common[k]

        # ---- Device A annotation ----
        rA = rowA_by_curr.get(fi, None)
        if rA is None:
            dyA = dxA = speedA_raw = speedA_kf = 0.0
        else:
            dyA = float(rA["dy_pixels"])
            dxA = float(rA["dx_pixels"])
            speedA_raw = float(rA.get("speed_kmh_raw", 0.0))
            speedA_kf = float(rA.get("speed_kmh_kf", speedA_raw))

        carA_dx = -dxA
        carA_dy = -dyA
        smA_dx.append(carA_dx); smA_dy.append(carA_dy)
        if len(smA_dx) > SMOOTH_WINDOW:
            smA_dx.pop(0); smA_dy.pop(0)

        mdxA = _rolling_median(smA_dx)
        mdyA = _rolling_median(smA_dy)
        normA = float(np.hypot(mdxA, mdyA))
        if normA < 1e-6:
            arrowA_dx, arrowA_dy = 0.0, -float(ARROW_LEN_PX)
        else:
            arrowA_dx = (mdxA / normA) * ARROW_LEN_PX
            arrowA_dy = (mdyA / normA) * ARROW_LEN_PX

        annA = _annotate_frame(
            mapA[fi], devA, fi,
            speed_kmh=speedA_kf, dy_px=dyA, dx_px=dxA,
            arrow_dx=arrowA_dx, arrow_dy=arrowA_dy,
            speed_raw_kmh=speedA_raw,
        )

        # ---- Device B annotation ----
        rB = rowB_by_curr.get(fi, None)
        if rB is None:
            dyB = dxB = speedB_raw = speedB_kf = 0.0
        else:
            dyB = float(rB["dy_pixels"])
            dxB = float(rB["dx_pixels"])
            speedB_raw = float(rB.get("speed_kmh_raw", 0.0))
            speedB_kf = float(rB.get("speed_kmh_kf", speedB_raw))

        carB_dx = -dxB
        carB_dy = -dyB
        smB_dx.append(carB_dx); smB_dy.append(carB_dy)
        if len(smB_dx) > SMOOTH_WINDOW:
            smB_dx.pop(0); smB_dy.pop(0)

        mdxB = _rolling_median(smB_dx)
        mdyB = _rolling_median(smB_dy)
        normB = float(np.hypot(mdxB, mdyB))
        if normB < 1e-6:
            arrowB_dx, arrowB_dy = 0.0, -float(ARROW_LEN_PX)
        else:
            arrowB_dx = (mdxB / normB) * ARROW_LEN_PX
            arrowB_dy = (mdyB / normB) * ARROW_LEN_PX

        annB = _annotate_frame(
            mapB[fi], devB, fi,
            speed_kmh=speedB_kf, dy_px=dyB, dx_px=dxB,
            arrow_dx=arrowB_dx, arrow_dy=arrowB_dy,
            speed_raw_kmh=speedB_raw,
        )

        # Stack and write
        stacked = _stack_side_by_side(annA, annB, GAP_PX)

        # Ensure writer size matches
        if stacked.shape[1] != out_w or stacked.shape[0] != out_h:
            stacked = cv2.resize(stacked, (out_w, out_h), interpolation=cv2.INTER_AREA)

        writer.write(stacked)

    writer.release()
    print(f"Saved side-by-side annotated video to: {VIDEO_PATH}")


def main() -> None:
    seq: Dict[str, Tuple[pd.DataFrame, List[int], List[np.ndarray]]] = {}

    for dev in DEVICES:
        df, frame_indices, bev_frames = process_sequence(dev)
        seq[dev] = (df, frame_indices, bev_frames)

        if df.empty:
            print(f"[{dev}] No BEV pairs were processed. Check BEV/images for this device.")
        else:
            speeds = df["speed_kmh_kf"].values
            print(f"\n[{dev}] Estimated speed summary (Kalman smoothed):")
            print(f"  Mean  = {float(np.mean(speeds)):.2f} km/h")
            print(f"  Median= {float(np.median(speeds)):.2f} km/h")
            print(f"  Pairs processed: {len(df)}")
            print(f"  RANSAC ok rate: {float(np.mean(df['ransac_ok'].values)) * 100.0:.1f}%")

    if WRITE_VIDEO:
        create_side_by_side_video(DEVICES[0], DEVICES[1], seq[DEVICES[0]], seq[DEVICES[1]])


if __name__ == "__main__":
    main()
