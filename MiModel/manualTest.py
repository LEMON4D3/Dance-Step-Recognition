import os
import cv2
import joblib
import numpy as np
import tkinter as tk
from tkinter import filedialog
from pipeline import extract_clip_features

MODEL_BUNDLE_PATH = "dance_model.joblib"
UNSEEN_FOLDER = "unseen_videos"
OUTPUT_FRAMES_DIR = "sampled_outputs"
CONFIDENCE_THRESHOLD = 0.80


def pick_video_file() -> str:
    """
    Lists .mp4 files in `unseen_videos/` for quick CLI selection,
    or opens a Windows File Explorer picker if you choose option 0.
    """
    os.makedirs(UNSEEN_FOLDER, exist_ok=True)
    videos = sorted([
        f for f in os.listdir(UNSEEN_FOLDER)
        if f.lower().endswith((".mp4", ".mov", ".avi"))
    ])

    if videos:
        print(f"\n=== Videos in '{UNSEEN_FOLDER}/' ===")
        for idx, fname in enumerate(videos, start=1):
            print(f"  [{idx}] {fname}")
        print("  [0] Browse with File Explorer...")

        choice = input("\nSelect a video number (or press Enter for File Explorer): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(videos):
            return os.path.join(UNSEEN_FOLDER, videos[int(choice) - 1])

    print("\nOpening file picker...")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title="Select an Unseen Dance Clip (2–4 seconds)",
        initialdir=os.path.abspath(UNSEEN_FOLDER),
        filetypes=[("Video files", "*.mp4 *.mov *.avi"), ("All files", "*.*")]
    )
    root.destroy()
    return file_path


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


def save_8_frames(sampled_frames: list) -> str:
    """Saves frame_1.jpg..frame_8.jpg and grid_8_frames.jpg into the next numbered folder."""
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


def run_manual_test():
    if not os.path.exists(MODEL_BUNDLE_PATH):
        print(f"[ERROR] '{MODEL_BUNDLE_PATH}' not found. Run 'python train.py' first.")
        return

    artifact = joblib.load(MODEL_BUNDLE_PATH)
    clf = artifact["model"]
    feature_names = artifact["feature_names"]
    classes = artifact["classes"]

    print(f"Loaded '{MODEL_BUNDLE_PATH}' | Trained classes: {classes}")

    while True:
        video_path = pick_video_file()
        if not video_path:
            print("No video selected. Exiting.")
            break

        print("\n" + "=" * 60)
        print(f"Testing Clip: {os.path.basename(video_path)}")
        print("=" * 60)

        feature_vector, status, sampled_frames = extract_clip_features(video_path, mirror=False)

        if sampled_frames:
            saved_path = save_8_frames(sampled_frames)
            print(f"SAVED 8 FRAMES : {saved_path}/ (frame_1..8.jpg + grid_8_frames.jpg)")

        if feature_vector is None:
            print(f"STATUS         : ❌ INVALID CLIP")
            print(f"REASON         : {status}")
            print("ACTION         : Rejected before prediction (F5 recovery state).")
        else:
            X_input = feature_vector.reshape(1, -1)
            probs = clf.predict_proba(X_input)[0]
            best_idx = int(np.argmax(probs))
            best_prob = float(probs[best_idx])
            top_class = classes[best_idx]

            if best_prob >= CONFIDENCE_THRESHOLD:
                final_label = top_class
                result_status = "✅ CONFIDENT PREDICTION"
            else:
                final_label = "Unknown (Low Confidence — Flagged for Manual Review)"
                result_status = f"⚠️ UNCERTAIN (< {CONFIDENCE_THRESHOLD:.0%} threshold)"

            print(f"STATUS         : {result_status}")
            print(f"\n--- Extracted Clip Features (6-Feature Vector) ---")
            for name, val in zip(feature_names, feature_vector):
                print(f"  {name:<20}: {val:.4f}")

            print(f"\n--- Model Prediction ---")
            print(f"  FINAL DECISION      : {final_label}")
            print(f"  TOP CONFIDENCE      : {best_prob:.2%} (Closest match: {top_class})")
            print(f"  CLASS PROBABILITIES :")
            for cls_name, prob in zip(classes, probs):
                bar = "█" * int(prob * 20)
                print(f"    {cls_name:<26}: {prob:6.2%}  {bar}")

        print("=" * 60)
        again = input("\nTest another unseen video? (y/n): ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    run_manual_test()