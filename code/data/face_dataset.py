import numpy as np
import torch
from torch.utils.data import Dataset

class FaceDataset(Dataset):
    def __init__(self, dataset_path):
        """
        Args:
            dataset_path (str): Path to the .npz file containing the dataset.
            shape_l (tuple): Shape of L channel memmap, e.g. (N, H, W, 1)
            shape_ab (tuple): Shape of AB channel memmap, e.g. (N, H, W, 2)
        """
        self.dataset = np.load(dataset_path)
        self.images = self.dataset['images']

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        # Retrieve from memory map
        L = self.images[idx, :, :, 0:1]          # shape (H, W, 1)
        AB = self.images[idx, :, :, 1:3]        # shape (H, W, 2)

        # Convert to torch tensors
        L = torch.from_numpy(L).permute(2, 0, 1).clone()  # -> (1, H, W)
        AB = torch.from_numpy(AB).permute(2, 0, 1).clone()  # -> (2, H, W)

        # L in [0,100], AB in [-128,127]
        L = L / 100.0
        AB = (AB + 128) / 255.0 * 2 - 1  # normalize roughly to [-1,1]

        # L: [0, 1], AB: [-1, 1]
        return L, AB