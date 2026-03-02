import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import feature_extraction
import os
import sys, os
sys.path.append(os.getcwd())


# -----------------------------------------------------
# 1. Load features
# -----------------------------------------------------
features = pd.read_csv("handwriting_features.csv")
labels = pd.read_csv("label_list_new.csv")

# Merge by filename
merged = pd.merge(features, labels, on="filename")

# New personality traits
TRAITS = [
    "introvert", "extrovert", "calm", "anxiety", "openness",
    "reserved", "sad", "happy", "angry"
]

X = merged[[
    "baseline_slope", "top_margin", "size_ratio", "spacing_ratio",
    "avg_pressure", "slant_angle"
]].values

# Standard scaler
scaler = StandardScaler()
X = scaler.fit_transform(X)

joblib.dump(scaler, "scaler_new_traits.pkl")

# -----------------------------------------------------
# 2. Train + save one classifier per trait + save accuracies
# -----------------------------------------------------
classifiers = {}
accuracy_logs = []

for trait in TRAITS:
    y = merged[trait].values

    if len(set(y)) == 1:
        print(f"Skipping {trait}: only one class present {set(y)}")
        continue

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = SVC(kernel="linear", probability=True)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)

    # Save accuracy
    accuracy_logs.append({"trait": trait, "accuracy": acc})

    print(f"{trait} classifier accuracy: {acc}")

    joblib.dump(clf, f"clf_{trait}.pkl")
    classifiers[trait] = clf

# SAVE accuracy_results.csv
pd.DataFrame(accuracy_logs).to_csv("accuracy_results.csv", index=False)
print("accuracy_results.csv saved!")
print("Training complete.--------------------------\n")

# -----------------------------------------------------
# 3. Prediction loop (FIXED)
# -----------------------------------------------------
while True:
    file_name = input("Enter file name to predict or z to exit: ")
    if file_name.lower() == "z":
        break

    try:
        raw_features = feature_extraction.start(file_name)
    except Exception as e:
        print("Error:", e)
        continue

    f = [
        raw_features[0],  # baseline_slope
        raw_features[1],  # top_margin
        raw_features[2],  # size_ratio
        raw_features[3],  # spacing_ratio
        raw_features[4],  # avg_pressure
        raw_features[5]   # slant_angle
    ]

    f = scaler.transform([f])

    print("\nPredictions for", file_name)
    print("-----------------------------------")

    for trait in TRAITS:
        model_path = f"clf_{trait}.pkl"
        if not os.path.exists(model_path):
            print(f"{trait}: (skipped, no model)")
            continue

        clf = joblib.load(model_path)
        pred = clf.predict(f)[0]

        if clf.probability:
            prob = clf.predict_proba(f)[0][1]
        else:
            prob = 0.0

        print(f"{trait.capitalize()}: {pred}  (prob={prob:.2f})")

    print("-----------------------------------\n")