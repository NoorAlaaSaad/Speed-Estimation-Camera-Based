import os
import numpy as np
import cv2

# ---------------- SETTINGS ---------------- #
PPM = 80          
MARGIN_PX = 40    
FRAME_START = 49
FRAME_END = FRAME_START + 100
FPS = 4  
GAP_PX = 20       # <--- New: Width of the gap between the two BEVs

# Directories
INPUT_DIR = "pictures"      
OUT_DIR = f"outputs_fn{FRAME_START}_{FRAME_END}"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- 1) LOAD PRE-SAVED DATA ---------------- #
try:
    H0_to_bev = np.load(f"outputs_fn{FRAME_START}/H0_to_bev.npy")
    H3_to_bev = np.load(f"outputs_fn{FRAME_START}/H3_to_bev.npy")
    print("Homography matrices loaded successfully.")
except FileNotFoundError:
    raise FileNotFoundError("Could not find .npy files. Please run the calibration script first.")

# Calculate BEV dimensions
bev_w = int(3.0 * PPM + 2 * MARGIN_PX)
bev_h = int(6.0 * PPM + 2 * MARGIN_PX)
bev_size = (bev_w, bev_h)

# Video settings: Width = (bev_w * 2) + GAP_PX
video_size = (bev_w * 2 + GAP_PX, bev_h)
video_path = os.path.join(OUT_DIR, "bev.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_video = cv2.VideoWriter(video_path, fourcc, FPS, video_size)

# Create the black gap/spacer image
spacer = np.zeros((bev_h, GAP_PX, 3), dtype=np.uint8)

# ---------------- 2) PROCESSING LOOP ---------------- #
print(f"Processing frames {FRAME_START} to {FRAME_END}...")

for fn in range(FRAME_START, FRAME_END + 1):
    fname0 = os.path.join(INPUT_DIR, f"Dev0_Image_w1920_h1200_fn{fn}.jpg")
    fname3 = os.path.join(INPUT_DIR, f"Dev3_Image_w1920_h1200_fn{fn}.jpg")
    
    img0 = cv2.imread(fname0)
    img3 = cv2.imread(fname3)
    
    if img0 is None or img3 is None:
        continue

    # Warp images
    bev0 = cv2.warpPerspective(img0, H0_to_bev, bev_size)
    bev3 = cv2.warpPerspective(img3, H3_to_bev, bev_size)

    # Concatenate: [BEV0] + [SPACER] + [BEV3]
    combined_frame = np.hstack((bev0, spacer, bev3))

    # Add text labels (Adjusted horizontal position for Dev3)
    cv2.putText(combined_frame, f"Frame: {fn}", (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(combined_frame, "Dev0", (20, bev_h - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(combined_frame, "Dev3", (bev_w + GAP_PX + 20, bev_h - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    out_video.write(combined_frame)

# ---------------- 3) CLEANUP ---------------- #
out_video.release()
print(f"Successfully saved video to: {video_path}")