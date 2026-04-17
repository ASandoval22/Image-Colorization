import os
import cv2
import numpy as np

def load_images_to_lab(folder_path):
    images_lab = []

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(folder_path, filename)

            # Load BGR
            img = cv2.imread(img_path)
            
            # Skip corrupted files
            if img is None:
                print(f"Warning: Could not read image {filename}. Skipping.")
                continue
            
            # Skip grayscale
            if len(img.shape) != 3 or img.shape[2] != 3:
                print(f"Warning: Skipping {filename}, not a 3-channel BGR image.")
                continue

            # Resize to 64x64 if needed
            img = cv2.resize(img, (64, 64))

            # Convert BGR → Lab
            lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

            # --- START OF FIX ---
            # Convert to float32 *before* doing math
            lab_img = lab_img.astype(np.float32) 
            # --- END OF FIX ---

            # normalize L to [0,100], AB to [-128,127]
            # Now this math will work correctly
            lab_img[:, :, 0] = lab_img[:, :, 0] / 255.0 * 100
            lab_img[:, :, 1:] = lab_img[:, :, 1:] - 128

            images_lab.append(lab_img)

    return np.array(images_lab)   # shape: (N, 64, 64, 3)

# --- The rest of your script ---
folder = "face-dataset/training"
dataset = load_images_to_lab(folder)

if dataset.size > 0:
    # Save as .dat (but really an NPZ file)
    np.savez("face-dataset-training", images=dataset)
    print("Saved face-dataset-training with shape:", dataset.shape)
else:
    print("No valid images were found.")