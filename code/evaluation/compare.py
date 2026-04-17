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

def visualize_results(gray, gt, unet, dcgan, vaes, num_samples=5, save_path="comparison.png"):
    """
    Plots a grid of images.
    Rows: Different input samples
    Cols: Gray | GT | UNet | DCGAN | VAE
    """
    
    # Total columns: GT + UNet + DCGAN + VAE samples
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
        if unet is not None:
            plt.imshow(unet[i])
        if i == 0:
            plt.title("UNet")
        plt.axis('off')

        # 4. DCGAN
        plt.subplot(num_samples, num_cols, i * num_cols + 4)
        if dcgan is not None:
            plt.imshow(dcgan[i])
        if i == 0:
            plt.title("DCGAN")
        plt.axis('off')

        # 5. VAE Samples (Diverse outputs)
        plt.subplot(num_samples, num_cols, i * num_cols + 5)
        if vaes is not None:
            plt.imshow(vaes[i]) # vaes is a batch: [batch_idx]
        if i == 0:
            plt.title("VAE")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved visualization to {save_path}")

def evaluate_models(unet_model_path=None, mdn_model_path=None, vae_model_path=None, dcgan_model_path=None, device="cpu", data_type="face"):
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
    unet = UNet()
    mdn_model = MDNModel()
    vae_encoder = Encoder()
    vae_decoder = Decoder()
    vae_model = VAEModel(vae_encoder, vae_decoder)
    dcgan_generator = Generator64()

    if unet_model_path and os.path.exists(unet_model_path):
        unet.load_state_dict(torch.load(unet_model_path, map_location=device)['model_state'])
        unet.to(device)
        unet.eval()
    else:
        print(f"UNet model path invalid: {unet_model_path}")

    if mdn_model_path and os.path.exists(mdn_model_path):
        mdn_model.load_state_dict(torch.load(mdn_model_path, map_location=device)['model_state'])
        mdn_model.to(device)
        mdn_model.eval()
    else:
        print(f"MDN model path invalid: {mdn_model_path}")

    if vae_model_path and os.path.exists(vae_model_path):
        vae_model.load_state_dict(torch.load(vae_model_path, map_location=device)['model_state'])
        vae_model.to(device)
        vae_model.eval()
    else:
        print(f"VAE model path invalid: {vae_model_path}")

    if dcgan_model_path and os.path.exists(dcgan_model_path):
        dcgan_generator.load_state_dict(torch.load(dcgan_model_path, map_location=device)['generator_state'])
        dcgan_generator.to(device)
        dcgan_generator.eval()
    else:
        print(f"DCGAN model path invalid: {dcgan_model_path}")



    with torch.no_grad():
        for batch_idx, (L_batch, ab_batch_gt) in enumerate(dataset_loader):
            L_batch = L_batch.to(device)  # (B, 1, 64, 64)
            ab_batch_gt = ab_batch_gt.to(device)  # (B, 2, 64, 64)

            # UNet Prediction
            if unet_model_path and os.path.exists(unet_model_path):
                # Ensure UNet handles 3 channels if trained that way, otherwise keep as is
                L_unet_input = L_batch.repeat(1, 3, 1, 1) 
                ab_unet_pred = unet(L_unet_input)
                # Normalize output to [-1, 1] from [0, 1]
                ab_unet_pred = ab_unet_pred * 2 - 1
            else:
                ab_unet_pred = torch.zeros_like(ab_batch_gt)

            # MDN Prediction
            ab_batch_pred = None 
            if mdn_model_path and os.path.exists(mdn_model_path) and vae_model_path and os.path.exists(vae_model_path):
                # --- Run MDN ---
                means, weights = mdn_model(L_batch)

                # get the index of the mixture with highest weight
                max_weight_indices = torch.argmax(weights, dim=1)  # (B,)

                # Sample latent codes
                means_np = means.cpu().numpy()
                
                # Reshape/View safety check: Ensure z_samples is contiguous
                z_samples = torch.from_numpy(means_np).to(device) # (Batch, num_mixtures, latent_dim)

                # Select the mean corresponding to the highest weight for each sample
                z_selected = z_samples[range(L_batch.size(0)), max_weight_indices, :]  # (B, latent_dim)

                print(z_selected.shape)

                # --- VAE Decoding ---
                ab_batch_pred = vae_model.decoder(z_selected)  # (B, 2, 64, 64)
            else:
                ab_batch_pred = torch.zeros_like(ab_batch_gt)
                

            # DCGAN Prediction
            if dcgan_model_path and os.path.exists(dcgan_model_path):
                ab_dcgan_pred = dcgan_generator(L_batch)
            else:
                ab_dcgan_pred = torch.zeros_like(ab_batch_gt)

            rgb_gt = lab_to_rgb(L_batch, ab_batch_gt)
            rgb_unet = lab_to_rgb(L_batch, ab_unet_pred)
            rgb_dcgan = lab_to_rgb(L_batch, ab_dcgan_pred)
            rgb_vaes = lab_to_rgb(L_batch, ab_batch_pred)

            
            # Visualize first batch only
            visualize_results(
                gray=L_batch,
                gt=rgb_gt,
                unet=rgb_unet,
                dcgan=rgb_dcgan,
                vaes=rgb_vaes,
                num_samples=L_batch.size(0),
                save_path=f"images/comparison_{data_type}_{batch_idx}.png"
            )


            if batch_idx >= 40:  # Limit to first 40 batches for visualization
                break



if __name__ == "__main__":
    # Example usage:
    # !python3 evaluation/compare.py --u_path models/face_unet_64_0.01.pth --m_path models/face_mdn_64_0.001.pth --v_path models/face_vae_color_64_0.001_0.04_0.8_0.001.pth  --d_path models/faces_dcgan_128_0.0002.pth --data_type face --device cpu
    parser = argparse.ArgumentParser(description='Evaluate and compare UNet, MDN-VAE, and DCGAN models on test datasets')
    parser.add_argument('--u_path', type=str, default=None, help='Path to the UNet model file')
    parser.add_argument('--m_path', type=str, default=None, help='Path to the MDN model file')
    parser.add_argument('--v_path', type=str, default=None, help='Path to the VAE model file')
    parser.add_argument('--d_path', type=str, default=None, help='Path to the DCGAN model file (optional)')
    parser.add_argument('--data_type', type=str, default='face', help='Dataset type to evaluate on: church or face')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for evaluation')
    args = parser.parse_args()

    evaluate_models(
        unet_model_path=args.u_path,
        mdn_model_path=args.m_path,
        vae_model_path=args.v_path,
        dcgan_model_path=args.d_path,
        device=args.device,
        data_type=args.data_type
    )
