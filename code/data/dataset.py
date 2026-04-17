import numpy as np
import os
import kagglehub
from torch.utils.data import Dataset
import torch

'''
Loads the image colorization dataset from Kagglehub.
The dataset consists of grayscale (L channel) and color (ab channels) images stored in .npy files.
'''

class ColorizationDataset(Dataset):
    def __init__(self, l_data, ab_data):
        self.l_data = l_data
        self.ab_data = ab_data

    def __len__(self):
        return len(self.l_data)

    def __getitem__(self, idx):
        # Get data at the index
        # L data: (224, 224)
        # ab data: (224, 224, 2)
        l = self.l_data[idx]
        ab = self.ab_data[idx]
        
        # 1. Convert to float tensors
        l_tensor = torch.from_numpy(l).float()
        ab_tensor = torch.from_numpy(ab).float()
        
        # 2. Add channel dimension to L
        # (224, 224) -> (1, 224, 224)
        l_tensor = l_tensor.unsqueeze(0)
        
        # 3. Replicate L channel to 3 channels for ResNet
        # (1, 224, 224) -> (3, 224, 224)
        l_tensor = l_tensor.repeat(3, 1, 1)

        # 4. Permute ab channels to (C, H, W)
        # (224, 224, 2) -> (2, 224, 224)
        ab_tensor = ab_tensor.permute(2, 0, 1)
        
        # normalize the data to [0, 1]
        l_tensor = l_tensor / 225.0  # L channel is in [0, 225]
        ab_tensor = ab_tensor / 255.0  # ab channels are in [0, 255]

        return l_tensor, ab_tensor

def load_dataset():
    print("Loading dataset from Kagglehub...")
    # Download latest version
    path = kagglehub.dataset_download("shravankumar9892/image-colorization")

    # 1. Define the new paths using the 'path' variable
    l_data_path = os.path.join(path, 'l', 'gray_scale.npy')
    ab_paths = [
        os.path.join(path, 'ab', 'ab', 'ab1.npy'),
        os.path.join(path, 'ab', 'ab', 'ab2.npy'),
        os.path.join(path, 'ab', 'ab', 'ab3.npy')
    ]

    # 2. Load the L channel
    l_data = np.load(l_data_path)

    # 3. Load and concatenate the ab channels
    ab_list = [np.load(p) for p in ab_paths]
    ab_data = np.concatenate(ab_list, axis=0)
    print(path)
    print("Dataset loaded successfully.")
    return l_data, ab_data

def load_local_dataset(path: str):
    print("Loading dataset from the path colorization_dataset/")
    l_data_path = path + "grayscale/gray_scale.npy"
    ab_paths = [
        os.path.join(path, 'ab', 'ab', 'ab1.npy'),
        os.path.join(path, 'ab', 'ab', 'ab2.npy'),
        os.path.join(path, 'ab', 'ab', 'ab3.npy'),
    ]

    l_data = np.load(l_data_path)
    ab_list = [np.load(p) for p in ab_paths]
    ab_data = np.concatenate(ab_list, axis=0)
    print("Dataset loaded successfully.")
    return l_data, ab_data
