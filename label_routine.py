import os
import pandas as pd

# Folder containing the handwriting images
image_folder = "English_images"

# Collect all image filenames in sorted order
image_files = sorted([
    f for f in os.listdir(image_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

# Personality & emotion traits used in labeling
traits = [
    "introvert", "extrovert", "calm", "anxiety",
    "openness", "reserved", "sad", "happy", "angry"
]

# Create a DataFrame with one row per image
df = pd.DataFrame({"filename": image_files})

# Add empty columns for each trait (default = 0)
for t in traits:
    df[t] = 0   # manually filled later during labeling

# Save the label sheet
df.to_csv("label_list_new1.csv", index=False)

print("label_list_new1.csv generated successfully.")
