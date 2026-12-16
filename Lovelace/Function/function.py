import os
import cv2
import joblib
import numpy as np
import tkinter as tk

from tkinter import filedialog
from .pipeline import extract_clip_features
from pathlib import Path

MODEL_BUNDLE_PATH = (
    Path(__file__).resolve().parent.parent / "Model" / "dance_model.joblib"
)

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_FRAMES_DIR = os.path.join(APP_DIR, "sampled_outputs")

CONFIDENCE_THRESHOLD = 0.80

# Get the next output directory
def get_next_output_dir(base_dir: str) -> str:
    """Finds the highest numbered folder in `sampled_outputs/` and returns the next number (1, 2, 3...)."""
    os.makedirs(base_dir, exist_ok=True)
    existing_nums = [
        int(name) for name in os.listdir(base_dir)
        if name.isdigit() and os.path.isdir(os.path.join(base_dir, name))
    ]
    next_num = max(existing_nums, default=0) + 1
    save_dir = os.path.join(base_dir, str(next_num))
    os.makedirs(save_dir, exist_ok=True)
    return save_dir

# Save 8 data sampling
def save_8_frames(sampled_frames: list) -> str:
    save_dir = get_next_output_dir(OUTPUT_FRAMES_DIR)

    resized_tiles = []
    for i, rgb_frame in enumerate(sampled_frames, start=1):
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        frame_path = os.path.join(save_dir, f"frame_{i}.jpg")
        cv2.imwrite(frame_path, bgr_frame)

        # Create a labeled thumbnail for the 2x4 summary grid
        thumb = cv2.resize(bgr_frame, (320, 240))
        cv2.putText(
            thumb, f"Frame {i}/8", (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        resized_tiles.append(thumb)

    # Combine into a 2-row x 4-column summary image
    if len(resized_tiles) == 8:
        top_row = np.hstack(resized_tiles[:4])
        bottom_row = np.hstack(resized_tiles[4:])
        grid_img = np.vstack([top_row, bottom_row])
        cv2.imwrite(os.path.join(save_dir, "grid_8_frames.jpg"), grid_img)

    return save_dir

# Here is where we call the model
def run_manual_test(videoPath: str = "") -> dict:
    if videoPath is "":
        print("No video path provided.")
        return {"status": "Error", "message": "No video path provided."}

    if not os.path.exists(MODEL_BUNDLE_PATH):
        print(f"[ERROR] '{MODEL_BUNDLE_PATH}' not found. Run 'python train.py' first.")
        return {'status': "Error", "message": f"'{MODEL_BUNDLE_PATH}' not found. Run 'python train.py' first."}

    artifact = joblib.load(MODEL_BUNDLE_PATH)
    clf = artifact["model"]
    feature_names = artifact["feature_names"]
    classes = artifact["classes"]

    print(f"Loaded '{MODEL_BUNDLE_PATH}' | Trained classes: {classes}")

    print("\n" + "=" * 60)
    print(f"Testing Clip: {os.path.basename(videoPath)}")
    print("=" * 60)

    feature_vector, status, sampled_frames = extract_clip_features(videoPath, mirror=False)

    grid_path = None
    if sampled_frames:
        saved_path = save_8_frames(sampled_frames)
        candidate = os.path.join(saved_path, "grid_8_frames.jpg")
        if os.path.exists(candidate):
            grid_path = candidate

    if feature_vector is None:
        # Error for less than 8 frames or unsupported duration
        print(f"❌ INVALID CLIP: {status}")
        return {
            'status': "Error", 
            'message': f"❌ INVALID CLIP: {status}", 
            'label': 'unsupported', 
            'confidence': 0.0
        }
    else:
        X_input = feature_vector.reshape(1, -1)
        probs = clf.predict_proba(X_input)[0]
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        top_class = classes[best_idx]

        if best_prob < CONFIDENCE_THRESHOLD:
            # Error for low confidence prediction so like human review is needed
            print(f"❌ LOW CONFIDENCE PREDICTION: {best_prob:.2%} (Closest match: {top_class})")
            return {
                'status': "Manual Review", 
                'message': f"❌ LOW CONFIDENCE PREDICTION: {best_prob:.2%} (Closest match: {top_class})", 
                'label': 'human_review', 
                'confidence': best_prob
            }

        # Here we return the final prediction result
        final_label = top_class
        print(f"✅ PREDICTION: {final_label} | Confidence: {best_prob:.2%}")
        return {
            'status': "Success", 
            'label': final_label, 
            'confidence': best_prob,
            'grid_path': grid_path
        }