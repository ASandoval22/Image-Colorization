import os
import sys

from scipy.ndimage import gaussian_filter
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from torch.utils.data import DataLoader
from sklearn.decomposition import IncrementalPCA
import numpy as np
from tqdm import tqdm


def calculate_ab_pca(dataset, batch_size=1024, n_components=20, save_dir='pca_data', p_k_file='P_k.npy', sigma_k_file='sigma_k.npy'):
    """
    Calculates top-k PCA components for the AB channels of a dataset
    using Incremental PCA to handle large datasets.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    ipca = IncrementalPCA(n_components=n_components) 
    
    print("Starting Incremental PCA calculation...")
    for i, (l_batch, ab_batch) in enumerate(tqdm(loader)):
        # ab_batch shape is (Batch, 2, H, W)
        batch_size_curr = ab_batch.shape[0]

        ab_scaled = ab_batch * 128.0  # Scale back to original range
        
        ab_flat = ab_scaled.view(batch_size_curr, -1).numpy()
        
        ipca.partial_fit(ab_flat)

    print("PCA calculation complete.")

    # components_ has shape (n_components, n_features) -> (20, 8192)
    P_k = ipca.components_
    
    sigma_k = np.sqrt(ipca.explained_variance_)

    print(f"P_k shape: {P_k.shape}")
    print(f"sigma_k shape: {sigma_k.shape}")

    # 6. Save Results
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, p_k_file), P_k)
    np.save(os.path.join(save_dir, sigma_k_file), sigma_k)
    print(f"Results saved to {save_dir}/")


def calculate_color_prior(dataset, batch_size=1024, sigma=5, save_dir='pca_data', color_weights_file='color_weights.npy', ab_grid_file='ab_grid.npy'):
    """
    Calculates the prior probability of AB colors and saves the inverse weights.
    """
    print("Calculating color prior...")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 1. Define Quantization Grid
    # AB range is approx [-128, 128]. We'll use bins of size 10, so roughly 26x26 grid.
    ab_min, ab_max = -128, 128
    bin_size = 10
    ab_grid = np.arange(ab_min, ab_max + bin_size, bin_size)
    num_bins = len(ab_grid) - 1
    
    # 2D Histogram to store counts for (a, b) pairs
    ab_histogram = np.zeros((num_bins, num_bins), dtype=np.float64)

    print(f"Quantizing into a {num_bins}x{num_bins} grid.")

    # 2. Count Occurrences
    for _, ab_batch in tqdm(loader):
        # ab_batch is (B, 2, H, W)
        a_channel = (ab_batch[:, 0, :, :] * 128.0).numpy().flatten()
        b_channel = (ab_batch[:, 1, :, :] * 128.0).numpy().flatten()

        # Fast 2D histogram
        H, _, _ = np.histogram2d(a_channel, b_channel, bins=[ab_grid, ab_grid])
        ab_histogram += H

    # 3. Normalize to get raw probabilities
    total_pixels = np.sum(ab_histogram)
    # Avoid division by zero if dataset is empty (unlikely but good practice)
    if total_pixels == 0:
        print("Error: Dataset seems empty, no pixels counted.")
        return

    prob_raw = ab_histogram / total_pixels

    # 4. Smooth the distribution
    # Mixing with uniform distribution (alpha=0.5 as typical default)
    prob_smoothed = gaussian_filter(prob_raw, sigma=sigma)
    uniform_prob = 1.0 / (num_bins * num_bins)
    prob_final = 0.5 * prob_smoothed + 0.5 * uniform_prob

    # 5. Calculate Inverse Weights
    # Weight = 1 / prob.
    weights = 1.0 / prob_final
    # Normalize so average weight is 1 for numerical stability during training
    weights = weights / np.mean(weights)

    # 6. Save
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, color_weights_file), weights)
    
    # Save grid details too so we know how to map pixels back to bins later
    np.save(os.path.join(save_dir, ab_grid_file), ab_grid)
    
    print(f"Color weights saved to {os.path.join(save_dir, color_weights_file)}")
    print(f"Grid saved to {os.path.join(save_dir, ab_grid_file)}")

if __name__ == "__main__":
    church_dataset = ChurchDataset(
        l_path='dataset/church_outdoor_train_l.dat',
        ab_path='dataset/church_outdoor_train_ab.dat',
        shape_l=(126227, 64, 64, 1),
        shape_ab=(126227, 64, 64, 2)
    )
    # face_dataset = FaceDataset(
    #     'dataset/face-dataset-training.npz'
    # )
    calculate_ab_pca(church_dataset, batch_size=1024, n_components=20, save_dir='pca_data', p_k_file='church_P_k.npy', sigma_k_file='church_sigma_k.npy')
    calculate_color_prior(church_dataset, batch_size=1024, sigma=5, save_dir='pca_data', color_weights_file='church_color_weights.npy', ab_grid_file='church_ab_grid.npy')