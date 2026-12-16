from contextlib import contextmanager
import os
import sys

os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe Pose landmark indices for upper and lower body joints
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28

# Path to the downloaded MediaPipe PoseLandmarker task model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker_full.task")

# Ordered list of the 6 engineered clip-level motion features
FEATURE_NAMES = [
    "max_knee_lift",       # 1. Highest upward knee elevation relative to hip
    "max_knee_asymmetry",  # 2. Max height gap between left and right knees
    "hip_x_range",         # 3. Sideways hip shift across the clip
    "max_step_width",      # 4. Widest horizontal ankle spread
    "max_wrist_lift",      # 5. Highest upward wrist elevation relative to shoulder
    "wrist_lift_std"       # 6. Vertical wrist movement variation (separates rhythmic arm raises from static poses)
]

# Standard upper & lower body skeleton pairs (MediaPipe Pose indices)
POSE_CONNECTIONS = [
    (11, 12),                      # Shoulders
    (11, 13), (13, 15),            # Left arm
    (12, 14), (14, 16),            # Right arm
    (11, 23), (12, 24), (23, 24),  # Torso
    (23, 25), (25, 27), (27, 31),  # Left leg & foot
    (24, 26), (26, 28), (28, 32)   # Right leg & foot
]


def draw_pose_skeleton(rgb_frame: np.ndarray, landmarks) -> np.ndarray:
    annotated = rgb_frame.copy()
    h, w, _ = annotated.shape

    # Draw bone connections between visible joints
    for start_idx, end_idx in POSE_CONNECTIONS:
        p1, p2 = landmarks[start_idx], landmarks[end_idx]
        if (p1.visibility is None or p1.visibility >= 0.5) and (p2.visibility is None or p2.visibility >= 0.5):
            pt1 = (int(p1.x * w), int(p1.y * h))
            pt2 = (int(p2.x * w), int(p2.y * h))
            cv2.line(annotated, pt1, pt2, (0, 255, 0), 3)  # Green lines (RGB)

    # Draw joint dots for body landmarks (indices 11 to 32)
    for idx in range(11, 33):
        lm = landmarks[idx]
        if lm.visibility is None or lm.visibility >= 0.5:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(annotated, (cx, cy), 5, (255, 0, 0), -1)  # Red dots (RGB)

    return annotated

# Suppress the logs
@contextmanager
def suppress_cpp_logs():
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)

def extract_clip_features(video_path: str, mirror: bool = False):
    # Check if the .task pose model file exists in the project directory
    if not os.path.exists(MODEL_PATH):
        return None, f"Missing pose model file: {MODEL_PATH}", None

    # Open the video file and verify it is readable
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Corrupt or unreadable MP4 file", None

    # Read FPS and total frame count to validate video metadata
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frame_count <= 0:
        cap.release()
        return None, "Invalid video metadata", None

    # Check video duration (accepts ~2–4 second clips with a small tolerance buffer)
    duration = frame_count / fps
    if duration < 1.8 or duration > 4.5:
        cap.release()
        return None, f"Unsupported duration ({duration:.2f}s; expected 2–4s)", None

    # Uniformly sample 8 frame indices across the full clip duration
    indices = np.linspace(0, frame_count - 1, 8, dtype=int)
    sampled_frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Convert OpenCV BGR image to RGB format expected by MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if mirror:
                rgb_frame = cv2.flip(rgb_frame, 1)  # Horizontal mirror flip
            sampled_frames.append(rgb_frame)
    cap.release()

    # Ensure all 8 target frames were successfully decoded
    if len(sampled_frames) < 8:
        return None, "Could not decode 8 frames", None

    # Initialize MediaPipe PoseLandmarker with the .task model file
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5
    )

    # Lists to store frame-by-frame normalized kinematic measurements and annotated images
    knee_lifts, knee_asymmetries, hip_xs, step_widths, wrist_lifts = [], [], [], [], []
    annotated_frames = []
    usable_poses = 0

    # Start MediaPipe PoseLandmarker and process each of the 8 sampled frames
    with suppress_cpp_logs():
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            for frame in sampled_frames:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                result = landmarker.detect(mp_image)

                # Keep original frame if no person/pose was detected
                if not result.pose_landmarks or len(result.pose_landmarks) == 0:
                    annotated_frames.append(frame)
                    continue

                lm = result.pose_landmarks[0]

                # Draw the green skeleton and red joint dots onto this frame
                annotated_frames.append(draw_pose_skeleton(frame, lm))

                # Verify that all key lower-body and torso joints meet the visibility threshold
                required_ids = [
                    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
                    LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE
                ]
                if any((lm[i].visibility is not None and lm[i].visibility < 0.5) for i in required_ids):
                    continue

                usable_poses += 1

                # Compute torso length as a body-scale normalizer (invariant to camera distance)
                mid_shoulder_y = (lm[LEFT_SHOULDER].y + lm[RIGHT_SHOULDER].y) / 2.0
                mid_hip_x = (lm[LEFT_HIP].x + lm[RIGHT_HIP].x) / 2.0
                mid_hip_y = (lm[LEFT_HIP].y + lm[RIGHT_HIP].y) / 2.0
                torso_len = max(abs(mid_hip_y - mid_shoulder_y), 1e-3)

                # Calculate upward knee elevation (y increases downward in image coordinates)
                l_knee = (lm[LEFT_HIP].y - lm[LEFT_KNEE].y) / torso_len
                r_knee = (lm[RIGHT_HIP].y - lm[RIGHT_KNEE].y) / torso_len
                knee_lifts.append(max(l_knee, r_knee))
                knee_asymmetries.append(abs(l_knee - r_knee))

                # Record normalized horizontal hip center and ankle-to-ankle step width
                hip_xs.append(mid_hip_x / torso_len)
                step_widths.append(abs(lm[LEFT_ANKLE].x - lm[RIGHT_ANKLE].x) / torso_len)

                # Calculate upward wrist elevation relative to shoulder height
                l_wrist = (lm[LEFT_SHOULDER].y - lm[LEFT_WRIST].y) / torso_len
                r_wrist = (lm[RIGHT_SHOULDER].y - lm[RIGHT_WRIST].y) / torso_len
                wrist_lifts.append(max(l_wrist, r_wrist))

    # Reject clips with fewer than 6 valid pose detections out of 8 frames
    if usable_poses < 6:
        return None, f"Insufficient usable poses ({usable_poses}/8 frames)", annotated_frames

    # Aggregate frame measurements into a single 6-feature summary vector for the clip
    feature_vector = np.array([
        np.max(knee_lifts),
        np.max(knee_asymmetries),
        np.max(hip_xs) - np.min(hip_xs),
        np.max(step_widths),
        np.max(wrist_lifts),
        np.std(wrist_lifts)
    ], dtype=np.float32)
    
    return feature_vector, "Valid", annotated_frames