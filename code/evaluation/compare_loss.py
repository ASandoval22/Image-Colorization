# This program runs each model on the test dataset and compares the outputs by visualizing colorized images.


import warnings
import numpy as np
import torch
from torch.utils.data import DataLoader
import os
import sys
import argparse

# Ensure we can import from parent directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from unet.model import UNet
from vae.vae_model import Encoder, Decoder, VAEModel
from vae.mdn_model import MDNModel
from dcgan.model import Generator64
from skimage import color
import matplotlib.pyplot as plt

def lab_to_rgb(L, ab):
    """
    Converts a batch of LAB images to RGB.
    L: (B, 1, H, W) tensor in [0, 1]
    ab: (B, 2, H, W) tensor in [-1, 1]
    Returns: (B, H, W, 3) numpy array in [0, 1]
    """
    # Scale the inputs to their LAB ranges
    L = L.cpu().numpy() * 100.0         # scale L to [0, 100]
    ab = (ab.cpu().numpy() * 128.0)    # scale ab from [-1, 1] back to [-128, 128]
    
    B, _, H, W = L.shape
    rgb_images = []
    for i in range(B):
        lab = np.zeros((H, W, 3), dtype=np.float32)
        lab[:, :, 0] = np.clip(L[i, 0], 0, 100)
        lab[:, :, 1] = np.clip(ab[i, 0], -128, 127)
        lab[:, :, 2] = np.clip(ab[i, 1], -128, 127)
        
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="skimage.color.colorconv")
            rgb = color.lab2rgb(lab)
        rgb_images.append(np.clip(rgb, 0, 1))
    return np.stack(rgb_images, axis=0)

def visualize_results(gray, gt, mse, mae, cl, num_samples=5, save_path="comparison.png"):
    """
    Plots a grid of images.
    Rows: Different input samples
    Cols: Gray | GT | MSE UNet | MAE UNet | CL UNet
    """
    num_cols = 5
    
    # Create figure
    plt.figure(figsize=(3 * num_cols, 3 * num_samples))

    for i in range(num_samples):
        # 1. Gray Input (if provided)
        plt.subplot(num_samples, num_cols, i * num_cols + 1)
        plt.imshow(gray[i].cpu().numpy().squeeze(0), cmap='gray')
        # Print title only for first row
        if i == 0:
            plt.title("Gray Input")
        plt.axis('off')

        # 2. Ground Truth
        plt.subplot(num_samples, num_cols, i * num_cols + 2)
        plt.imshow(gt[i])
        if i == 0:
            plt.title("Ground Truth")
        plt.axis('off')

        # 3. UNet
        plt.subplot(num_samples, num_cols, i * num_cols + 3)
        if mse is not None:
            plt.imshow(mse[i])
        if i == 0:
            plt.title("MSE UNet")
        plt.axis('off')

        # 4. DCGAN
        plt.subplot(num_samples, num_cols, i * num_cols + 4)
        if mae is not None:
            plt.imshow(mae[i])
        if i == 0:
            plt.title("MAE UNet")
        plt.axis('off')

        # 5. VAE Samples (Diverse outputs)
        plt.subplot(num_samples, num_cols, i * num_cols + 5)
        if cl is not None:
            plt.imshow(cl[i]) # cl is a batch: [batch_idx]
        if i == 0:
            plt.title("CL UNet")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved visualization to {save_path}")

def evaluate_models(mse_path=None, mae_path=None, cl_path=None, device="cpu", data_type="face"):
    # Load datasets
    # no testing dataset for church in the original repo, so using part of training data as test
    dataset_loader = None
    num_samples = 0
    if data_type == "church":
        church_dataset = ChurchDataset(
            l_path='dataset/church_outdoor_train_l.dat',
            ab_path='dataset/church_outdoor_train_ab.dat',
            shape_l=(15000, 64, 64, 1),
            shape_ab=(15000, 64, 64, 2)
        )
        dataset_loader = DataLoader(church_dataset, batch_size=5, shuffle=False)
        num_samples = 15000
    elif data_type == "face":
        face_dataset = FaceDataset(
            'dataset/face-dataset-testing.npz'
        )
        dataset_loader = DataLoader(face_dataset, batch_size=5, shuffle=False)
        num_samples = len(face_dataset)

    # Load models
    unet_mse = UNet()
    unet_mae = UNet()
    unet_cl = UNet()
    unet_mse.to(device)
    unet_mae.to(device)
    unet_cl.to(device)
    unet_mse.eval()
    unet_mae.eval()
    unet_cl.eval()

    # Load model weights
    if mse_path and os.path.exists(mse_path):
        unet_mse.load_state_dict(torch.load(mse_path, map_location=device)['model_state'])
        print(f"Loaded MSE UNet model weights from {mse_path}")
    else:
        print(f"MSE UNet model path invalid: {mse_path}")

    if mae_path and os.path.exists(mae_path):
        unet_mae.load_state_dict(torch.load(mae_path, map_location=device)['model_state'])
        print(f"Loaded MAE UNet model weights from {mae_path}")
    else:
        print(f"MAE UNet model path invalid: {mae_path}")

    if cl_path and os.path.exists(cl_path):
        unet_cl.load_state_dict(torch.load(cl_path, map_location=device)['model_state'])
        print(f"Loaded CL UNet model weights from {cl_path}")
    else:
        print(f"CL UNet model path invalid: {cl_path}")

    with torch.no_grad():
        for batch_idx, (L_batch, ab_batch_gt) in enumerate(dataset_loader):
            L_batch = L_batch.to(device)  # (B, 1, 64, 64)
            ab_batch_gt = ab_batch_gt.to(device)  # (B, 2, 64, 64)

            # UNet Prediction
            if mse_path and os.path.exists(mse_path):
                # Ensure UNet handles 3 channels if trained that way, otherwise keep as is
                L_unet_input = L_batch.repeat(1, 3, 1, 1) 
                ab_unet_pred = unet_mse(L_unet_input)
                # Normalize output to [-1, 1] from [0, 1]
                ab_unet_mse_pred = ab_unet_pred * 2 - 1
            else:
                ab_unet_mse_pred = torch.zeros_like(ab_batch_gt)

            # MDN Prediction
            ab_batch_pred = None 
            if mae_path and os.path.exists(mae_path):
                # Ensure UNet handles 3 channels if trained that way, otherwise keep as is
                L_unet_input = L_batch.repeat(1, 3, 1, 1) 
                ab_unet_pred = unet_mae(L_unet_input)
                # Normalize output to [-1, 1] from [0, 1]
                ab_unet_mae_pred = ab_unet_pred * 2 - 1
            else:
                ab_unet_mae_pred = torch.zeros_like(ab_batch_gt)
                
            if cl_path and os.path.exists(cl_path):
                # Ensure UNet handles 3 channels if trained that way, otherwise keep as is
                L_unet_input = L_batch.repeat(1, 3, 1, 1) 
                ab_unet_pred = unet_cl(L_unet_input)
                # Normalize output to [-1, 1] from [0, 1]
                ab_unet_cl_pred = ab_unet_pred * 2 - 1
            else:
                ab_unet_cl_pred = torch.zeros_like(ab_batch_gt)

            rgb_gt = lab_to_rgb(L_batch, ab_batch_gt)
            rgb_mse = lab_to_rgb(L_batch, ab_unet_mse_pred)
            rgb_mae = lab_to_rgb(L_batch, ab_unet_mae_pred)
            rgb_cl = lab_to_rgb(L_batch, ab_unet_cl_pred)
    

            
            # Visualize first batch only
            visualize_results(
                gray=L_batch,
                gt=rgb_gt,
                mse=rgb_mse,
                mae=rgb_mae,
                cl=rgb_cl,
                num_samples=L_batch.size(0),
                save_path=f"images/comparison_{data_type}_{batch_idx}_loss_fn.png"
            )


            if batch_idx >= 40:  # Limit to first 40 batches for visualization
                break



if __name__ == "__main__":
    # Example usage:
    # !python3 evaluation/compare_loss.py --mse_path models/face_unet_64_0.01.pth --mae_path models/face_unet_64_0.01_mae.pth --cl_path models/face_unet_64_0.01_cl.pth --data_type face --device cpu
    # !python3 evaluation/compare_loss.py --mse_path models/church_unet_64_0.01.pth --mae_path models/church_unet_64_0.01_mae.pth --cl_path models/church_unet_64_0.01_cl.pth --data_type church --device cpu
    parser = argparse.ArgumentParser(description='Evaluate and compare UNet, MDN-VAE, and DCGAN models on test datasets')
    parser.add_argument('--mse_path', type=str, default=None, help='Path to the UNet mse model file')
    parser.add_argument('--mae_path', type=str, default=None, help='Path to the UNet mae model file')
    parser.add_argument('--cl_path', type=str, default=None, help='Path to the UNet cl model file')
    parser.add_argument('--data_type', type=str, default='face', help='Dataset type to evaluate on: church or face')
    parser.add_argument('--device', type=str, default='cpu', help='Device to run the evaluation on: cpu or cuda')
    args = parser.parse_args()

    evaluate_models(mse_path=args.mse_path,
                    mae_path=args.mae_path,
                    cl_path=args.cl_path,
                    data_type=args.data_type,
                    device=args.device
    )
