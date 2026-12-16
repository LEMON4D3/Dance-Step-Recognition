import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from pipeline import extract_clip_features, FEATURE_NAMES

# Root directory containing class-labeled subfolders of MP4 clips
DATASET_DIR = "datasets"
# Toggle training-only horizontal mirror augmentation
USE_AUGMENTATION = True

# Extract clip-level pose features from dataset folders
records = []
for label in sorted(os.listdir(DATASET_DIR)):
    class_dir = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(class_dir):
        continue

    for fname in sorted(os.listdir(class_dir)):
        if not fname.lower().endswith(".mp4"):
            continue
        fpath = os.path.join(class_dir, fname)

        # Validate duration, sample 8 frames, and compute the 6-feature vector
        feats, status, _ = extract_clip_features(fpath, mirror=False)
        if feats is not None:
            row = {"filename": fname, "filepath": fpath, "label": label}
            row.update(dict(zip(FEATURE_NAMES, feats)))
            records.append(row)
        else:
            print(f"[EXCLUDED] {label}/{fname} -> {status}")

# Save extracted features to CSV for inspection and reproducibility
df = pd.DataFrame(records)
df.to_csv("extracted_features.csv", index=False)

print("\nRaw usable clip counts per folder:")
print(df["label"].value_counts(), "\n")

# Skip any class folder that has fewer than 5 valid clips
valid_counts = df["label"].value_counts()
ready_classes = valid_counts[valid_counts >= 5].index.tolist()
skipped_classes = valid_counts[valid_counts < 5].index.tolist()

if skipped_classes:
    print(f"[INFO] Skipping incomplete class(es) for now: {skipped_classes}\n")

df = df[df["label"].isin(ready_classes)].reset_index(drop=True)

# Split into 70:15:15 train, validation, and test sets before augmentation
X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
y = df["label"].to_numpy(dtype=str)
files = df["filename"].to_numpy(dtype=str)
paths = df["filepath"].to_numpy(dtype=str)

X_train, X_temp, y_train, y_temp, f_train, f_temp, p_train, p_temp = train_test_split(
    X, y, files, paths, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test, f_val, f_test, p_val, p_test = train_test_split(
    X_temp, y_temp, f_temp, p_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print(f"Independent Split Counts -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# Augment only the training set using horizontally mirrored clips
if USE_AUGMENTATION:
    aug_X, aug_y = [], []
    for fpath, label in zip(p_train, y_train):
        m_feats, status, _ = extract_clip_features(fpath, mirror=True)
        if m_feats is not None:
            aug_X.append(m_feats)
            aug_y.append(label)

    if aug_X:
        X_train = np.vstack([X_train, np.array(aug_X, dtype=np.float32)])
        y_train = np.concatenate([y_train, np.array(aug_y, dtype=str)])
    print(f"Training samples after training-only mirror augmentation: {len(X_train)}\n")

# Train a balanced Random Forest classifier
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight="balanced",
    random_state=42
)
clf.fit(X_train, y_train)

# Check validation accuracy first
val_pred = clf.predict(X_val)
print(f"Validation Accuracy: {accuracy_score(y_val, val_pred):.2%}\n")

# Evaluate final performance on the held-out test clips
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

print(f"=== HELD-OUT TEST ACCURACY: {acc:.2%} ===\n")
print("Per-Class Precision, Recall & F1:")
print(classification_report(y_test, y_pred, digits=3))

print("Confusion Matrix (Rows = Actual, Cols = Predicted):")
print(pd.DataFrame(cm, index=clf.classes_, columns=clf.classes_), "\n")

# List any misclassified test clips for error analysis
for fname, actual, pred in zip(f_test, y_test, y_pred):
    if actual != pred:
        print(f"[MISCLASSIFIED TEST CLIP] {fname}: Actual='{actual}', Predicted='{pred}'")

# Save the confusion matrix plot with rotated x-axis labels
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix (Held-Out Test Clips)")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# Save the trained model bundle for the UI to load later
artifact = {
    "model": clf,
    "feature_names": FEATURE_NAMES,
    "classes": list(clf.classes_)
}
joblib.dump(artifact, "dance_model.joblib")
print("\nSaved trained model to 'dance_model.joblib' and plot to 'confusion_matrix.png'.")