import os
import cv2
import numpy as np
import pandas as pd

# ---------------- 1. STATIC CONFIGURATION ---------------- #

# Sequence Settings
START_FRAME = 49
END_FRAME = 149

# File Settings
INPUT_DIR = "pictures"  # Directory containing raw images
DEVICE_ID = "Dev0"
# Matches: Dev0_Image_w1920_h1200_fn49.jpg
FILE_TEMPLATE = f"{DEVICE_ID}_Image_w1920_h1200_fn{{}}.jpg" 
POINTS_FILE = f"{DEVICE_ID}_points.npy" # Calibration points file

# Physical Parameters
FPS = 4.0
PPM = 80.0          # Pixels per Meter
MARGIN_PX = 40      # Padding for BEV to keep features in view

# Algorithm Tuning (SIFT + RANSAC)
SIFT_CONTRAST = 0.03    # Lower to detect more features on low-contrast pavement
SIFT_EDGE = 10          # Edge threshold
RANSAC_THRESH = 3.0     # Max pixel error for inliers

# Output
OUT_DIR = f"outputs_speed_{START_FRAME}_{END_FRAME}"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------- 2. HELPER FUNCTIONS ---------------- #

def load_calibration_points():
    """Loads the calibration points for BEV transformation."""
    # Try looking in common locations
    candidates = [
        POINTS_FILE,
        os.path.join(f"outputs_fn{START_FRAME}", POINTS_FILE),
        os.path.join("calibration", POINTS_FILE)
    ]
    
    for path in candidates:
        if os.path.exists(path):
            print(f"[INIT] Loaded calibration points from: {path}")
            return np.load(path).astype(np.float32)
            
    raise FileNotFoundError(f"Could not find {POINTS_FILE} in current directory or subfolders.")

def generate_bev(img, pts_src, frame_idx):
    """Warps the raw perspective image to a Top-Down view."""
    # Target World Grid (2x3 grid, 3m spacing)
    # We map the 4 source points to these 4 physical destination points
    world_m = np.array([
        [0.0, 0.0], [3.0, 0.0], # Row 1
        [0.0, 3.0], [3.0, 3.0], # Row 2
        [0.0, 6.0], [3.0, 6.0], # Row 3
    ], dtype=np.float32)

    # Convert meters to pixels
    world_px = world_m * PPM
    world_px[:, 0] += MARGIN_PX
    world_px[:, 1] += MARGIN_PX
    
    # BEV Image Dimensions
    bev_w = int(3.0 * PPM + 2 * MARGIN_PX)
    bev_h = int(6.0 * PPM + 2 * MARGIN_PX)

    # Calculate Homography
    H, _ = cv2.findHomography(pts_src, world_px)
    
    # Warp
    bev_img = cv2.warpPerspective(img, H, (bev_w, bev_h))
    
    # Save for verification
    debug_path = os.path.join(OUT_DIR, f"debug_bev_fn{frame_idx}.jpg")
    cv2.imwrite(debug_path, bev_img)
    
    return bev_img

def calculate_speed_sift(img_prev, img_curr, prev_idx, curr_idx):
    """Calculates displacement using sparse feature matching."""
    # 1. Enhance Contrast (CLAHE)
    # Essential for pavement texture
    gray_prev = cv2.cvtColor(img_prev, cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.cvtColor(img_curr, cv2.COLOR_BGR2GRAY)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_prev = clahe.apply(gray_prev)
    gray_curr = clahe.apply(gray_curr)

    # 2. Detect Features
    sift = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST, edgeThreshold=SIFT_EDGE)
    kp1, des1 = sift.detectAndCompute(gray_prev, None)
    kp2, des2 = sift.detectAndCompute(gray_curr, None)

    if des1 is None or des2 is None or len(kp1) < 5 or len(kp2) < 5:
        return None, 0

    # 3. Match
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)

    # 4. Filter (Lowe's Ratio Test)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        return None, 0

    # 5. RANSAC for Rigid Transform
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, 
                                             method=cv2.RANSAC, 
                                             ransacReprojThreshold=RANSAC_THRESH)

    if M is None:
        return None, 0

    # 6. Extract Vectors & Visualization
    inlier_count = np.sum(inliers)
    dx = M[0, 2]
    dy = M[1, 2]
    
    # Draw matches for debug
    matches_mask = inliers.ravel().tolist()
    draw_params = dict(matchColor=(0,255,0), singlePointColor=None, matchesMask=matches_mask, flags=2)
    debug_match = cv2.drawMatches(img_prev, kp1, img_curr, kp2, good, None, **draw_params)
    cv2.imwrite(os.path.join(OUT_DIR, f"match_{prev_idx}_{curr_idx}.jpg"), debug_match)

    return np.array([dx, dy]), inlier_count


# ---------------- 3. MAIN EXECUTION ---------------- #

def main():
    try:
        print("--- INITIALIZING ---")
        pts_dev = load_calibration_points()
        
        # Buffers for iteration
        prev_bev = None
        prev_idx = None
        
        results = []

        print(f"--- PROCESSING FRAMES {START_FRAME} TO {END_FRAME} ---")

        for curr_idx in range(START_FRAME, END_FRAME + 1):
            
            # 1. Load Raw Image
            img_path = os.path.join(INPUT_DIR, FILE_TEMPLATE.format(curr_idx))
            if not os.path.exists(img_path):
                print(f"[WARN] Frame {curr_idx} not found at {img_path}. Skipping.")
                continue
                
            raw_img = cv2.imread(img_path)
            
            # 2. Generate BEV
            curr_bev = generate_bev(raw_img, pts_dev, curr_idx)
            
            # 3. Calculate Speed (if we have a previous frame)
            if prev_bev is not None:
                vector, inliers = calculate_speed_sift(prev_bev, curr_bev, prev_idx, curr_idx)
                
                if vector is not None:
                    # Conversion
                    pixel_dist = np.linalg.norm(vector)
                    speed_kmh = (pixel_dist / PPM) * FPS * 3.6
                    
                    results.append({
                        "Frame_Pair": f"{prev_idx}-{curr_idx}",
                        "Speed_kmh": speed_kmh,
                        "Vector_X_px": vector[0],
                        "Vector_Y_px": vector[1],
                        "Inliers": inliers
                    })
                    
                    print(f" > Pair {prev_idx}-{curr_idx}: Speed={speed_kmh:.2f} km/h (Inliers: {inliers})")
                else:
                    print(f" > Pair {prev_idx}-{curr_idx}: FAILED (Insufficient Features)")

            # Update buffers
            prev_bev = curr_bev
            prev_idx = curr_idx

        # 4. Final Report
        if results:
            df = pd.DataFrame(results)
            csv_path = os.path.join(OUT_DIR, "results_summary.csv")
            df.to_csv(csv_path, index=False)
            
            # Robust Average (filtering outliers > 1.5 std dev)
            if len(df) > 4:
                mean = df["Speed_kmh"].mean()
                std = df["Speed_kmh"].std()
                valid_df = df[abs(df["Speed_kmh"] - mean) <= 1.5 * std]
                if valid_df.empty: valid_df = df
            else:
                valid_df = df

            avg_speed = valid_df["Speed_kmh"].mean()
            
            print("\n" + "="*40)
            print(f"FINAL RESULT ({len(results)} pairs processed)")
            print(f"Average Speed: {avg_speed:.2f} km/h")
            print(f"Detailed logs saved to: {OUT_DIR}")
            print("="*40)
        else:
            print("\n[ERROR] No valid speed measurements obtained.")

    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()