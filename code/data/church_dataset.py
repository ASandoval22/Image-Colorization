import numpy as np
import torch
from torch.utils.data import Dataset

class ChurchDataset(Dataset):
    def __init__(self, l_path, ab_path, shape_l, shape_ab):
        """
        Args:
            l_path (str): Path to L channel memmap file.
            ab_path (str): Path to AB channel memmap file.
            shape_l (tuple): Shape of L memmap, e.g. (N, H, W, 1)
            shape_ab (tuple): Shape of AB memmap, e.g. (N, H, W, 2)
        """
        self.l_memmap = np.memmap(l_path, dtype='float32', mode='r', shape=shape_l)
        self.ab_memmap = np.memmap(ab_path, dtype='float32', mode='r', shape=shape_ab)
        self.length = shape_l[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Retrieve from memory map
        L = self.l_memmap[idx]          # shape (H, W, 1)
        AB = self.ab_memmap[idx]        # shape (H, W, 2)

        # Convert to torch tensors
        L = torch.from_numpy(L).permute(2, 0, 1).clone()  # -> (1, H, W)
        AB = torch.from_numpy(AB).permute(2, 0, 1).clone()  # -> (2, H, W)

        # Optional normalization (common for colorization)
        # L in [0,100], AB in [-128,127]
        L = L / 100.0
        AB = (AB + 128) / 255.0 * 2 - 1  # normalize roughly to [-1,1]

        # L: [0, 1], AB: [-1, 1]
        return L, AB
