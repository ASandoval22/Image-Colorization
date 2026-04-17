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
from data.face_dataset import FaceDataset
from data.church_dataset import ChurchDataset
from vae.vae_model import VAEModel, Encoder, Decoder
from vae.mdn_model import MDNModel

def lab_to_rgb(L_tensor, ab_tensor):
    """
    Converts standard normalized LAB tensors to an RGB numpy image for visualization.
    
    Args:
        L_tensor: (1, H, W) tensor, typically in range [0, 1] (on device)
        ab_tensor: (2, H, W) tensor, typically in range [-1, 1] (on device)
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

def test_model(vae_model_path=None, mdn_model_path=None, num_images=5, device="cuda", data_type="church"):
    print(f"Setting up testing on {device}...")

    # --- 1. Model Setup ---
    encoder = Encoder()
    decoder = Decoder()
    model = VAEModel(encoder, decoder) # Loss not needed for testing

    mdn_model = MDNModel()

    if vae_model_path is not None:
        if os.path.exists(vae_model_path):
            # Use map_location to handle loading GPU models on CPU if needed
            checkpoint = torch.load(vae_model_path, map_location=device)

            model.load_state_dict(checkpoint['model_state'])
            print(f"Loaded model weights from {vae_model_path}")
        else:
            print(f"ERROR: Model file not found at {vae_model_path}")
            return
        
    if mdn_model_path is not None:
        if os.path.exists(mdn_model_path):
            print("Loading MDN model weights...")
            # Load MDN model weights if needed
            mdn_checkpoint = torch.load(mdn_model_path, map_location=device)
            # Assuming MDNModel class exists and is imported
            mdn_model.load_state_dict(mdn_checkpoint['model_state'])
            print(f"Loaded MDN model weights from {mdn_model_path}")
        else:
            print(f"ERROR: MDN Model file not found at {mdn_model_path}")
            return

    model.to(device)
    model.eval()
    mdn_model.to(device)
    mdn_model.eval()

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
            L_batch = L_batch.to(device)

            # --- Run MDN ---
            means, weights = mdn_model(L_batch)  # Assuming MDNModel takes L channel as input

            # Sample from MDN to get latent code z
            # based on weights, sample one of the means
            weights_np = weights.cpu().numpy().squeeze(0)  # (num_mixtures,)
            means_np = means.cpu().numpy().squeeze(0)      # (num_mixtures, latent_dim)

            # Get all 8 samples from means instead of picking one
            num_mixtures = means_np.shape[0]
            z_samples = torch.from_numpy(means_np).to(device)  # (num_mixtures, latent_dim)

            # Decode using VAE decoder
            ab_batch_pred = model.decoder(z_samples)  # (num_mixtures, 2, 64, 64)

            # --- Prepare for Visualization ---
            # Grab the first (and only) item in the batch
            L_tensor = L_batch[0]           # (1, 64, 64) (on device)
            ab_gt_tensor = ab_batch_gt[0]   # (2, 64, 64) (on device)
            
            # Convert GT to RGB
            rgb_gt = lab_to_rgb(L_tensor, ab_gt_tensor)
            
            # Get Grayscale for display (just the L channel)
            grayscale = L_tensor.cpu().squeeze().numpy()

            # --- Plotting ---
            
            # +2 for Grayscale and Ground Truth
            total_plots = num_mixtures + 2
            
            # Make the figure wide enough to accommodate all plots
            plt.figure(figsize=(total_plots * 3, 4)) 
            
            # --- Plot 1: Input (Grayscale) ---
            plt.subplot(1, total_plots, 1)
            plt.title("Input (Grayscale)")
            plt.imshow(grayscale, cmap='gray')
            plt.axis('off')

            # --- Plot 2: Ground Truth ---
            plt.subplot(1, total_plots, 2)
            plt.title("Ground Truth")
            plt.imshow(rgb_gt)
            plt.axis('off')

            # --- Plot 3...N: Predictions ---
            for k in range(num_mixtures):
                # Get the k-th predicted ab tensor
                ab_pred_k = ab_batch_pred[k] # (2, 64, 64) (on device)
                weight_k = weights_np[k]
                
                # Convert it to RGB
                rgb_pred_k = lab_to_rgb(L_tensor, ab_pred_k)
                
                # Plot it
                # Subplot indices are 1-based, so start at 3
                plt.subplot(1, total_plots, k + 3) 
                # show weight in subtitle
                plt.title(f"Prediction {k+1}\nWeight: {weight_k:.2f}")
                plt.imshow(rgb_pred_k)
                plt.axis('off')

            plt.tight_layout()
            plt.show()

            print(f"Displayed image {i+1}/{num_images}")

# example usage:
# python3 vae/test_mdn.py --vae_model_path models/face_vae_color_64_0.001_0.04_0.8_0.001.pth --mdn_model_path models/face_mdn_64_0.001.pth --num_images 15 --device cpu --data_type face
# python3 vae/test_mdn.py --vae_model_path models/church_vae_color_64_0.001_0.03_0.5_0.001.pth --mdn_model_path models/church_mdn_64_0.001.pth --num_images 15 --device cpu --data_type church
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae_model_path", "-p", type=str, default="vae_epoch_10.pth", help="Path to saved VAE model weights")
    parser.add_argument("--mdn_model_path", "-m", type=str, default="mdn_epoch_10.pth", help="Path to saved MDN model weights")
    parser.add_argument("--num_images", "-n", type=int, default=5, help="Number of images to test")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--data_type", type=str, default="church", help="Type of dataset (e.g., church, face)")
    args = parser.parse_args()

    test_model(vae_model_path=args.vae_model_path, mdn_model_path=args.mdn_model_path, num_images=args.num_images, device=args.device, data_type=args.data_type)