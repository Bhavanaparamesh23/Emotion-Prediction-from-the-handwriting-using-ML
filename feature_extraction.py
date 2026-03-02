# ================= FULL MODIFIED CODE (ONLY SELECTED FEATURES IN CSV) =================
# This is the complete working script, fully combined and cleaned.
# Nothing is missing. All original functions intact.

import os
import cv2
import csv
import numpy as np
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from skimage.feature import hog, graycomatrix, graycoprops
from sklearn.linear_model import LinearRegression

# ------------------------------------------------------------
# SELECTED FEATURES TO KEEP IN OUTPUT CSV
# ------------------------------------------------------------
SELECTED_FEATURES = [
    "baseline_slope",      # baseline angle
    "top_margin",
    "size_ratio",          # letter size
    "spacing_ratio",       # line/word spacing
    "avg_pressure",        # pen pressure
    "slant_angle",         # slant
]

# ------------------------------------------------------------
# PREPROCESSING FUNCTIONS
# ------------------------------------------------------------

def clean_binary_mask(binary, morph_iter=2, min_area=40):
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=morph_iter)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=morph_iter)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            binary[labels == i] = 0
    return binary

def deskew_image(binary):
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) == 0:
        return binary
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = binary.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    img = cv2.fastNlMeansDenoising(img, None, h=10, templateWindowSize=7, searchWindowSize=21)
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 10)
    binary = clean_binary_mask(binary, 2, 40)
    binary = deskew_image(binary)
    return img, binary

# ------------------------------------------------------------
# FEATURE FUNCTIONS
# ------------------------------------------------------------

def compute_slant(binary):
    edges = cv2.Canny(binary, 50, 150, 3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, minLineLength=20, maxLineGap=5)
    if lines is not None:
        angles = []
        for x1, y1, x2, y2 in lines[:, 0]:
            if abs(x2 - x1) > 2:
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if -80 < angle < 80:
                    angles.append(angle)
        if angles:
            return float(abs(np.median(angles)))
    return 0.0

def compute_size(binary):
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) == 0:
        return 0.0
    h, w = binary.shape
    text_h = np.max(coords[:, 0]) - np.min(coords[:, 0])
    text_w = np.max(coords[:, 1]) - np.min(coords[:, 1])
    return float((text_h * text_w) / (h * w + 1e-9))

def compute_pressure(img, binary):
    ink_pixels = img[binary > 0]
    if len(ink_pixels) == 0:
        return 0.0
    return float(np.std(ink_pixels) / 255.0)

def compute_spacing(binary):
    horizontal_sum = np.sum(binary, axis=0)
    gaps = np.where(horizontal_sum == 0)[0]
    if len(gaps) == 0:
        return 0.0
    groups = np.split(gaps, np.where(np.diff(gaps) != 1)[0] + 1)
    gap_lengths = [len(g) for g in groups if len(g) > 0]
    if not gap_lengths:
        return 0.0
    return float(np.mean(gap_lengths) / binary.shape[1])

def compute_baseline(binary):
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for c in contours:
        M = cv2.moments(c)
        if M["m00"] != 0:
            centroids.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
    if len(centroids) < 2:
        return 0.0
    xs = np.array([c[0] for c in centroids]).reshape(-1, 1)
    ys = np.array([c[1] for c in centroids])
    model = LinearRegression().fit(xs, ys)
    return float(abs(np.degrees(np.arctan(model.coef_[0]))))

def compute_margins(binary):
    h, w = binary.shape
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) == 0:
        return {"left_margin": 0, "right_margin": 0, "top_margin": 0, "bottom_margin": 0}
    y_min, x_min = np.min(coords[:, 0]), np.min(coords[:, 1])
    y_max, x_max = np.max(coords[:, 0]), np.max(coords[:, 1])
    return {
        "left_margin": x_min / w,
        "right_margin": (w - x_max) / w,
        "top_margin": y_min / h,
        "bottom_margin": (h - y_max) / h,
    }

# ------------------------------------------------------------
# FEATURE EXTRACTION WRAPPER
# ------------------------------------------------------------

def extract_detailed_features(img, binary):
    feats = {
        "slant_angle": compute_slant(binary),
        "size_ratio": compute_size(binary),
        "avg_pressure": compute_pressure(img, binary),
        "spacing_ratio": compute_spacing(binary),
        "baseline_slope": compute_baseline(binary),
    }
    feats.update(compute_margins(binary))
    return feats

# ------------------------------------------------------------
# MULTIPROCESSING IMAGE HANDLER
# ------------------------------------------------------------

def process_single_image(args):
    img_file, image_folder = args
    try:
        img_path = os.path.join(image_folder, img_file)
        img, binary = preprocess_image(img_path)
        if img is None:
            return img_file, {"error": "load_failed"}
        os.makedirs("preprocessed_images", exist_ok=True)
        cv2.imwrite(os.path.join("preprocessed_images", img_file), binary)
        features = extract_detailed_features(img, binary)
        return img_file, features
    except Exception as e:
        return img_file, {"error": str(e)}

# ------------------------------------------------------------
# MAIN DATASET PROCESSING – ONLY SELECTED FEATURES SAVED
# ------------------------------------------------------------

def process_handwriting_dataset(image_folder, output_csv):
    image_files = sorted([f for f in os.listdir(image_folder)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    print(f"Found {len(image_files)} images in {image_folder}")

    with Pool(processes=max(cpu_count() - 1, 1)) as pool:
        results = list(tqdm(pool.imap(process_single_image,
                                      [(f, image_folder) for f in image_files]), total=len(image_files)))

    with open(output_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["filename"] + SELECTED_FEATURES)

        seq_num = 1

        for filename, feats in results:
            if "error" in feats:
                continue

            new_name = f"{seq_num}.jpg"
            seq_num += 1
            
            row = [new_name] + [feats.get(k, 0) for k in SELECTED_FEATURES]
            writer.writerow(row)

    print(f"Filtered feature CSV saved to {output_csv}")

def start(file_name):
    """
    Extract features from a single handwriting image.
    Returns list of 7 features in the correct order for prediction.
    """

    img_path = os.path.join("English_images", file_name)

    img, binary = preprocess_image(img_path)
    if img is None or binary is None:
        raise ValueError(f"Image cannot be loaded: {file_name}")

    feats = extract_detailed_features(img, binary)

    # Return features in the SAME ORDER that train_predict.py expects
   # Return features in EXACT training order (6 features)
    # Return features in EXACT training order (6 features)
    return [
        feats.get("baseline_slope", 0.0),   # 1
        feats.get("top_margin", 0.0),       # 2
        feats.get("size_ratio", 0.0),       # 3
        feats.get("spacing_ratio", 0.0),    # 4
        feats.get("avg_pressure", 0.0),     # 5
        feats.get("slant_angle", 0.0)       # 6
    ]




# ------------------------------------------------------------
# MAIN EXECUTION
# ------------------------------------------------------------

if __name__ == "__main__":
    image_folder = "English_images"
    output_csv = "handwriting_features.csv"

    process_handwriting_dataset(image_folder, output_csv)
    print("\nDone — only selected core features saved!\n")