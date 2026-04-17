import argparse
import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from skimage import color
from torch.utils.data import DataLoader

# Ensure we can import from parent directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import your specific classes
# (Ensure these paths match your actual project structure)
from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from vae.vae_model import VAEModel, Encoder, Decoder

def lab_to_rgb(L_tensor, ab_tensor):
    """
    Converts standard normalized LAB tensors to an RGB numpy image for visualization.
    
    Args:
        L_tensor: (1, H, W) tensor, typically in range [0, 1]
        ab_tensor: (2, H, W) tensor, typically in range [-1, 1] (Tanh output)
    Returns:
        (H, W, 3) RGB numpy array in range [0, 1]
    """
    # 1. Denormalize L from [0, 1] -> [0, 100]
    L_np = L_tensor.cpu().numpy().squeeze(0) * 100.0
    
    # 2. Denormalize ab from [-1, 1] -> [-128, 128]
    # (Assuming training data was scaled this way for Tanh)
    ab_np = ab_tensor.cpu().detach().numpy() * 128.0
    
    # 3. Stack into (H, W, 3) for skimage
    # L_np is (H, W), ab_np is (2, H, W)
    lab_np = np.zeros((L_np.shape[0], L_np.shape[1], 3), dtype=np.float64)
    lab_np[:, :, 0] = L_np
    lab_np[:, :, 1] = ab_np[0, :, :] # channel 'a'
    lab_np[:, :, 2] = ab_np[1, :, :] # channel 'b'
    
    # 4. Convert to RGB using skimage
    # It handles the LAB ranges automatically if we provide them correctly above.
    rgb_np = color.lab2rgb(lab_np)
    
    # Clip just in case of slight numerical overshoots
    return np.clip(rgb_np, 0, 1)

def test_model(model_path=None, num_images=5, device="cpu", data_type="church"):
    print(f"Setting up testing on {device}...")

    # --- 1. Model Setup ---
    encoder = Encoder()
    decoder = Decoder()
    model = VAEModel(encoder, decoder) # Loss not needed for testing

    if model_path is not None:
        if os.path.exists(model_path):
            # Use map_location to handle loading GPU models on CPU if needed
            checkpoint = torch.load(model_path, map_location=device)

            model.load_state_dict(checkpoint['model_state'])
            print(f"Loaded model weights from {model_path}")
        else:
            print(f"ERROR: Model file not found at {model_path}")
            return

    model.to(device)
    model.eval()

    # --- 2. Data Setup ---
    # (Ensure these match your actual training total_images if using Memmap)
    total_images = 126227 
    
    if data_type == "church":
        test_dataset = ChurchDataset(
            l_path='dataset/church_outdoor_train_l.dat',
            ab_path='dataset/church_outdoor_train_ab.dat',
            shape_l=(total_images, 64, 64, 1),
            shape_ab=(total_images, 64, 64, 2)
        )
    else:
        test_dataset = FaceDataset(
            'dataset/face-dataset-training.npz'
        )
    # Batch size 1 for easy visualization
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    # --- 3. Testing Loop ---
    print("Starting visualization...")
    with torch.no_grad():
        for i, (L_batch, ab_batch_gt) in enumerate(test_loader):
            if i >= num_images:
                break
            
            # L_batch: (1, 1, 64, 64)
            # ab_batch_gt: (1, 2, 64, 64)
            
            # Move to device
            ab_batch_gt = ab_batch_gt.to(device)
            
            # --- Run VAE Reconstruction ---
            # We pass ground truth AB to see how well VAE reconstructs it.
            # Returns: (reconstructed_ab, z_mean, z_logvar)
            ab_batch_pred, _, _ = model(ab_batch_gt)

            # --- Prepare for Visualization ---
            # Grab the first (and only) item in the batch
            L_tensor = L_batch[0]           # (1, 64, 64)
            ab_gt_tensor = ab_batch_gt[0]   # (2, 64, 64)
            ab_pred_tensor = ab_batch_pred[0] # (2, 64, 64)
            
            # Convert both GT and Pred to RGB
            rgb_gt = lab_to_rgb(L_tensor, ab_gt_tensor)
            rgb_pred = lab_to_rgb(L_tensor, ab_pred_tensor)
            
            # Get Grayscale for display (just the L channel)
            grayscale = L_tensor.squeeze().numpy()

            # --- Plotting ---
            plt.figure(figsize=(12, 4))
            
            plt.subplot(1, 3, 1)
            plt.title("Input (Grayscale)")
            plt.imshow(grayscale, cmap='gray')
            plt.axis('off')

            plt.subplot(1, 3, 2)
            plt.title("VAE Reconstruction")
            plt.imshow(rgb_pred)
            plt.axis('off')

            plt.subplot(1, 3, 3)
            plt.title("Ground Truth")
            plt.imshow(rgb_gt)
            plt.axis('off')

            plt.tight_layout()
            plt.show()

            print(f"Displayed image {i+1}/{num_images}")

if __name__ == "__main__":
    #python3 vae/test.py --model_path face_vae_color_64_0.001_0.04_0.8_0.001_10.pth --num_images 5 --device cpu --data_type face    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", "-p", type=str, default="vae_epoch_10.pth", help="Path to saved model weights")
    parser.add_argument("--num_images", "-n", type=int, default=5, help="Number of images to test")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--data_type", type=str, default="church", help="Type of dataset (e.g., church, face)")
    args = parser.parse_args()

    test_model(model_path=args.model_path, num_images=args.num_images, device=args.device, data_type=args.data_type)