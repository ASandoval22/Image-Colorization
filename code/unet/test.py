# Test the model and evaluate its performance by visualizing some colorized outputs.
import argparse
import warnings
import torch
import os
import sys
from skimage import color

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset

from model_high import UNetHighCapacity
from torch.utils.data import DataLoader
from data.dataset import ColorizationDataset, load_dataset
from model import UNet
import matplotlib.pyplot as plt
import numpy as np
import cv2

def lab_to_rgb(L, ab):
    """
    Converts a batch of LAB images to RGB.
    L: (B, 1, H, W) tensor in [0, 1] (to be scaled to [0, 100])
    ab: (B, 2, H, W) tensor in [0, 1] (to be scaled back to [-128, 127])
    Returns: (B, H, W, 3) numpy array in [0, 1]
    """
    # Scale the inputs to their LAB ranges
    L = L.cpu().numpy() * 100.0         # scale L to [0, 100]
    ab = (ab.cpu().numpy() * 255.0) - 128.0  # scale ab from [0, 1] back to [-128, 127]
    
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

def test_model(model_path=None, num_images=5, device="cuda", data_type="church", model_size="low"):
    # Create the UNet model
    if model_size == "high":
        model = UNetHighCapacity()
    else:
        model = UNet()

    # Load model weights if provided
    if model_path is not None:
        saved_state = torch.load(model_path, map_location=device)
        model.load_state_dict(saved_state['model_state'])
        print(f"Loaded model weights from {model_path}")
    
    # Send model to GPU if available
    model.to(device)
    model.eval()  # Set model to evaluation mode
    print(f"Model loaded and moved to {device}.")

    if data_type == "church":
        # Create the Dataset and DataLoader for testing
        test_dataset = ChurchDataset(
            l_path='dataset/church_outdoor_train_l.dat',
            ab_path='dataset/church_outdoor_train_ab.dat',
            shape_l=(126227, 64, 64, 1),
            shape_ab=(126227, 64, 64, 2)
        )
    else:
        test_dataset = FaceDataset(
            'dataset/face-dataset-testing.npz'
        )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    # Visualize some colorized outputs
    
    with torch.no_grad():
        for i, (L, ab) in enumerate(test_loader):
            if i >= num_images:
                break

            L = L.to(device) # (1, 1, 64, 64)

            # Normalize AB to [0, 1] for visualization
            ab = (ab + 1) / 2.0
            # Convert L to 3 channels by repeating
            L = L.repeat(1, 3, 1, 1)  # (1, 3, 64, 64)

            output_ab = model(L)

            # Convert to RGB for visualization
            L_cpu = L.cpu()
            output_rgb = lab_to_rgb(L_cpu, output_ab)[0]
            actual_rgb = lab_to_rgb(L_cpu, ab)[0]

            # Plot the results
            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            plt.title('Input L Channel')
            plt.imshow(L_cpu[0, 0], cmap='gray')
            plt.axis('off')

            plt.subplot(1, 3, 2)
            plt.title('Colorized Output')
            plt.imshow(output_rgb)
            plt.axis('off')

            plt.subplot(1, 3, 3)
            plt.title('Ground Truth Color')
            plt.imshow(actual_rgb)
            plt.axis('off')

            # plt.show()
            plt.savefig(f'unet_colorization_result_{i+1}.png')
            print(f"Saved visualization to unet_colorization_result_{i+1}.png")
            plt.close()

if __name__ == "__main__":
    # Take the arguments and run
    # Example usage: python3 unet/test.py --model_path unet_face_64_0.01_9.pth --num_images 5 --device cpu --data_type face --model_size high
    parser = argparse.ArgumentParser(description="UNet colorization training")
    parser.add_argument("--model_path", "-p", type=str, default="unet_colorization.pth", help="path to the model weights file")
    parser.add_argument("--num_images", "-n", type=int, default=5, help="number of images to visualize")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--data_type", type=str, default="face", help="type of dataset to use (church or face)")
    parser.add_argument("--model_size", type=str, choices=["low", "high"], default="low", help="size of the model to use (low or high)")
    args = parser.parse_args()
    test_model(model_path=args.model_path, num_images=args.num_images, device=args.device, data_type=args.data_type, model_size=args.model_size)