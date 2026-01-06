
"""
Improved speed estimation module for BEV sequences + video overlay.

Adds:
- Annotated video output (MP4) with per-frame speed text
- A vector arrow showing the car motion direction in BEV
- (Optional) draw LK tracks for debugging
"""

import os
from glob import glob
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd


# ---------------- STATIC CONFIGURATION ---------------- #
DEVICE_ID = "Dev0"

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
)

# Output directory for saving BEV images, logs, and video
OUT_DIR = f"outputs_speed_measurement_{DEVICE_ID}_improved"
os.makedirs(OUT_DIR, exist_ok=True)
LOG_FILE = os.path.join(OUT_DIR, "processing_log.csv")

# ---------- VIDEO OUTPUT CONFIG ---------- #
WRITE_VIDEO = True
VIDEO_PATH = os.path.join(OUT_DIR, "speed_overlay.mp4")
VIDEO_FPS = FPS                 # playback fps of the output video
VIDEO_CODEC = "mp4v"            # "mp4v" works broadly; change if needed

DRAW_TRACKS = True              # draw LK features + motion lines
MAX_TRACKS_DRAW = 300           # cap drawn tracks for clarity/speed

ARROW_LEN_PX = 80               # arrow length (pixels) in overlay
ARROW_THICKNESS = 3
ARROW_TIP_LENGTH = 0.25
SMOOTH_WINDOW = 5               # rolling median smoothing for arrow direction


def log_step(log_entries: List[dict], step_name: str, message: str, status: str = "SUCCESS") -> None:
    entry = {"Step": step_name, "Message": message, "Status": status}
    log_entries.append(entry)
    pd.DataFrame(log_entries).to_csv(LOG_FILE, index=False)


def load_points() -> Optional[np.ndarray]:
    possible_paths = [
        f"outputs_fn{FRAME_START}/{DEVICE_ID}_points.npy",
        f"{DEVICE_ID}_points.npy",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return np.load(path).astype(np.float32)
    return None


def generate_bev(pts_src: np.ndarray, img: np.ndarray, frame_idx: int) -> np.ndarray:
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
        raise RuntimeError("Homography computation failed.")

    bev = cv2.warpPerspective(img, H, bev_size)
    save_path = os.path.join(OUT_DIR, f"bev_fn{frame_idx}.jpg")
    cv2.imwrite(save_path, bev)
    return bev


def load_bev_sequence() -> Tuple[List[int], List[np.ndarray]]:
    pts = load_points()
    frame_indices: List[int] = []
    bev_frames: List[np.ndarray] = []
    log_entries: List[dict] = []

    for idx in range(FRAME_START, FRAME_END + 1):
        bev_path = f"debug_bev_fn{idx}.jpg"
        if os.path.exists(bev_path):
            bev = cv2.imread(bev_path)
            if bev is not None:
                frame_indices.append(idx)
                bev_frames.append(bev)
                log_step(log_entries, "Load BEV", f"Loaded precomputed BEV for frame {idx}")
                continue

        if pts is None:
            log_step(log_entries, "Load BEV", f"No BEV or calibration available for frame {idx}", status="WARNING")
            continue

        img_path = f"pictures/{DEVICE_ID}_Image_w1920_h1200_fn{idx}.jpg"
        if not os.path.exists(img_path):
            img_path = f"{DEVICE_ID}_Image_w1920_h1200_fn{idx}.jpg"
        if not os.path.exists(img_path):
            log_step(log_entries, "Load BEV", f"Missing image for frame {idx}", status="WARNING")
            continue

        img = cv2.imread(img_path)
        if img is None:
            log_step(log_entries, "Load BEV", f"Failed to read image for frame {idx}", status="WARNING")
            continue

        bev = generate_bev(pts, img, idx)
        frame_indices.append(idx)
        bev_frames.append(bev)
        log_step(log_entries, "Load BEV", f"Generated BEV for frame {idx}")

    return frame_indices, bev_frames


def estimate_speed_klt(
    prev_bev: np.ndarray,
    curr_bev: np.ndarray
) -> Tuple[float, float, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Returns:
      dy_median, dx_median, speed_kmh, valid_prev_pts (Nx2), valid_curr_pts (Nx2)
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
        return 0.0, 0.0, 0.0, None, None

    pts = pts.reshape(-1, 1, 2)

    pts_next, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts,
        None,
        winSize=WIN_SIZE,
        maxLevel=MAX_LEVEL,
        criteria=LK_CRITERIA,
    )

    status = status.reshape(-1)
    valid_prev = pts[status == 1].reshape(-1, 2)
    valid_curr = pts_next[status == 1].reshape(-1, 2)

    if len(valid_prev) < 10:
        return 0.0, 0.0, 0.0, None, None

    displacements = valid_curr - valid_prev
    dx_vals = displacements[:, 0]
    dy_vals = displacements[:, 1]

    positive_dy = dy_vals[dy_vals > 0]
    if len(positive_dy) >= 5:
        dy_median = float(np.median(positive_dy))
    else:
        dy_median = float(np.median(dy_vals))

    dx_median = float(np.median(dx_vals))

    pixels_per_frame = abs(dy_median)
    meters_per_frame = pixels_per_frame / PPM
    speed_mps = meters_per_frame * FPS
    speed_kmh = speed_mps * 3.6

    return dy_median, dx_median, speed_kmh, valid_prev, valid_curr


def _rolling_median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    return float(np.median(np.array(vals, dtype=np.float32)))


def _annotate_frame(
    frame_bgr: np.ndarray,
    frame_idx: int,
    speed_kmh: float,
    dy_px: float,
    dx_px: float,
    arrow_dx: float,
    arrow_dy: float,
    prev_pts: Optional[np.ndarray],
    curr_pts: Optional[np.ndarray],
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Text overlay
    cv2.putText(
        out,
        f"frame {frame_idx} | speed: {speed_kmh:.2f} km/h | dy={dy_px:.2f}px dx={dx_px:.2f}px",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Car direction arrow
    # IMPORTANT:
    # - Optical flow measures how *features move* in the image.
    # - If "forward motion" makes features move DOWN (positive dy),
    #   then the CAR is moving UP in the BEV, i.e. car_velocity = -flow.
    start = (w // 2, h // 2)
    end = (int(start[0] + arrow_dx), int(start[1] + arrow_dy))
    cv2.arrowedLine(out, start, end, (0, 255, 0), ARROW_THICKNESS, tipLength=ARROW_TIP_LENGTH)

    # Optional track drawing for debugging
    if DRAW_TRACKS and prev_pts is not None and curr_pts is not None:
        n = min(len(prev_pts), MAX_TRACKS_DRAW)
        # sample evenly if many points
        if len(prev_pts) > n:
            idxs = np.linspace(0, len(prev_pts) - 1, n).astype(int)
            p0 = prev_pts[idxs]
            p1 = curr_pts[idxs]
        else:
            p0, p1 = prev_pts, curr_pts

        for (x0, y0), (x1, y1) in zip(p0, p1):
            cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 255), 1)
            cv2.circle(out, (int(x1), int(y1)), 2, (0, 200, 255), -1)

    return out


def create_speed_video(
    frame_indices: List[int],
    bev_frames: List[np.ndarray],
    df: pd.DataFrame,
) -> None:
    if not bev_frames:
        print("No frames available for video.")
        return

    h, w = bev_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, float(VIDEO_FPS), (w, h), True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at: {VIDEO_PATH}")

    # Speed/flow for frame i+1 comes from pair i -> i+1
    # We’ll write:
    # - first frame with speed 0
    # - then each subsequent frame with that pair’s speed + arrow
    sm_dx: List[float] = []
    sm_dy: List[float] = []

    # First frame: no estimate yet
    first = _annotate_frame(
        bev_frames[0],
        frame_indices[0],
        speed_kmh=0.0,
        dy_px=0.0,
        dx_px=0.0,
        arrow_dx=0.0,
        arrow_dy=-ARROW_LEN_PX,  # default “forward” up
        prev_pts=None,
        curr_pts=None,
    )
    writer.write(first)

    # Subsequent frames
    for i in range(len(bev_frames) - 1):
        idx_curr = frame_indices[i + 1]
        row = df.iloc[i]

        dy_px = float(row["dy_pixels"])
        dx_px = float(row["dx_pixels"])
        speed_kmh = float(row["speed_kmh"])

        # Car direction = -flow direction (see note above)
        car_dx = -dx_px
        car_dy = -dy_px

        sm_dx.append(car_dx)
        sm_dy.append(car_dy)
        if len(sm_dx) > SMOOTH_WINDOW:
            sm_dx.pop(0)
            sm_dy.pop(0)

        mdx = _rolling_median(sm_dx)
        mdy = _rolling_median(sm_dy)

        # Normalize to fixed arrow length
        norm = float(np.hypot(mdx, mdy))
        if norm < 1e-6:
            arrow_dx, arrow_dy = 0.0, -float(ARROW_LEN_PX)
        else:
            arrow_dx = (mdx / norm) * ARROW_LEN_PX
            arrow_dy = (mdy / norm) * ARROW_LEN_PX

        # For optional track drawing: recompute LK points for this pair
        prev_pts = None
        curr_pts = None
        if DRAW_TRACKS:
            _, _, _, prev_pts, curr_pts = estimate_speed_klt(bev_frames[i], bev_frames[i + 1])

        annotated = _annotate_frame(
            bev_frames[i + 1],
            idx_curr,
            speed_kmh=speed_kmh,
            dy_px=dy_px,
            dx_px=dx_px,
            arrow_dx=arrow_dx,
            arrow_dy=arrow_dy,
            prev_pts=prev_pts,
            curr_pts=curr_pts,
        )
        writer.write(annotated)

    writer.release()
    print(f"Saved annotated video to: {VIDEO_PATH}")


def process_sequence() -> Tuple[pd.DataFrame, List[int], List[np.ndarray]]:
    frame_indices, bev_frames = load_bev_sequence()
    log_entries: List[dict] = []
    results = []

    for i in range(len(bev_frames) - 1):
        idx_prev = frame_indices[i]
        idx_curr = frame_indices[i + 1]

        dy, dx, speed, _p0, _p1 = estimate_speed_klt(bev_frames[i], bev_frames[i + 1])
        results.append({
            "frame_prev": idx_prev,
            "frame_curr": idx_curr,
            "dy_pixels": dy,
            "dx_pixels": dx,
            "speed_kmh": speed,
        })
        log_step(
            log_entries,
            "Speed Estimation",
            f"Frames {idx_prev}->{idx_curr}: dy={dy:.2f} px, dx={dx:.2f} px, speed={speed:.2f} km/h",
        )

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "speed_estimates.csv"), index=False)
    return df, frame_indices, bev_frames


def main() -> None:
    df, frame_indices, bev_frames = process_sequence()
    if df.empty:
        print("No BEV pairs were processed. Ensure that BEV or raw images are available.")
        return

    print("Per-pair speed estimates (km/h):")
    for _, row in df.iterrows():
        print(
            f"Frames {int(row['frame_prev'])}->{int(row['frame_curr'])}: "
            f"{row['speed_kmh']:.2f} km/h (dy={row['dy_pixels']:.2f}px)"
        )

    speeds = df["speed_kmh"].values
    median_speed = float(np.median(speeds))
    mean_speed = float(np.mean(speeds))
    print(
        f"\nEstimated speed summary:\n"
        f"  Mean  = {mean_speed:.2f} km/h\n"
        f"  Median= {median_speed:.2f} km/h\n"
        f"  Pairs processed: {len(df)}"
    )

    if WRITE_VIDEO:
        create_speed_video(frame_indices, bev_frames, df)


if __name__ == "__main__":
    main()
