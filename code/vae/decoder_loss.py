import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

class DecoderLoss(nn.Module):
    """
    A custom loss class for the VAE decoder based on Equation 4 of the paper.
    L_dec = L_hist + lambda_mah * L_mah + lambda_grad * L_grad
    """
    def __init__(self, lambda_mah=0.1, lambda_grad=1e-3, device='cpu', pca_dir='pca_data', data_type='church'):
        super(DecoderLoss, self).__init__()
        self.lambda_mah = lambda_mah
        self.lambda_grad = lambda_grad
        self.device = device
        self.data_type = data_type

        # Load Pre-computed Data
        try:
            # Load color weights and grid
            self.color_weights = torch.from_numpy(np.load(os.path.join(pca_dir, f'{data_type}_color_weights.npy'))).float().to(device)
            self.ab_grid = torch.from_numpy(np.load(os.path.join(pca_dir, f'{data_type}_ab_grid.npy'))).float().to(device)
            
            # Pre-calculate grid parameters for fast lookup
            self.ab_min = self.ab_grid[0].item()
            self.bin_size = (self.ab_grid[1] - self.ab_grid[0]).item()
            self.num_bins = len(self.ab_grid) - 1
            
            print("Color weights loaded successfully.")
        except FileNotFoundError:
            print("WARNING: Color weights not found. L_hist will use standard MSE.")
            self.color_weights = None

    def get_hist_weights(self, ground_truth_color):
        """
        Maps (B, 2, H, W) ground truth colors to (B, 1, H, W) pixel weights.
        """
        if self.color_weights is None:
            return None

        # 1. Scale input to original AB range [-128, 128]
        # Assuming ground_truth_color is Tanh output [-1, 1]
        ab_scaled = ground_truth_color * 128.0

        # 2. Quantize to find bin indices for 'a' and 'b' channels
        # Formula: bin_idx = floor((value - min) / bin_size)
        a_idx = torch.floor((ab_scaled[:, 0, :, :] - self.ab_min) / self.bin_size).long()
        b_idx = torch.floor((ab_scaled[:, 1, :, :] - self.ab_min) / self.bin_size).long()

        # 3. Clamp indices to be safe (ensure they are within [0, num_bins-1])
        a_idx = torch.clamp(a_idx, 0, self.num_bins - 1)
        b_idx = torch.clamp(b_idx, 0, self.num_bins - 1)

        # 4. Look up weights
        # color_weights is (num_bins, num_bins). We use advanced indexing.
        weights = self.color_weights[a_idx, b_idx]

        # 5. Reshape to (B, 1, H, W) to match image shape for broadcasting
        return weights.unsqueeze(1)

    def forward(self, generated_color, ground_truth_color, P_k, sigma_k):
        """
        Calculates the total decoder loss.
        
        Args:
            generated_color: (B, 2, 64, 64)
            ground_truth_color: (B, 2, 64, 64)
            P_k: Top-k PCA components (k, 2*64*64)
            sigma_k: Standard deviations for PCA components (k,)
            hist_weights: Per-pixel weights for colorfulness loss (B, 1, 64, 64)
        """
        # scale generated_color and ground_truth_color to [-128, 128]
        generated_color = generated_color * 128.0
        ground_truth_color = ground_truth_color * 128.0
        # 1. Colorfulness Loss (L_hist)
        hist_weights = self.get_hist_weights(ground_truth_color)
        # matching Equation 2: || (H^-1)^T * [C - f(z,0)] ||_2^2
        diff = ground_truth_color - generated_color
        if hist_weights is None:
             # Fallback to standard MSE if no weights provided
            loss_hist = torch.mean(diff ** 2)
        else:
            # Weighted MSE
            loss_hist = torch.mean(hist_weights * (diff ** 2))

        # 2. Specificity Loss (L_mah)
        loss_mah = self.calculate_mah_loss(generated_color, ground_truth_color, P_k, sigma_k)

        # 3. Gradient Loss (L_grad)
        loss_grad = self.calculate_grad_loss(generated_color, ground_truth_color)

        # 4. Total Loss (Equation 4)
        total_loss = loss_hist + (self.lambda_mah * loss_mah) + (self.lambda_grad * loss_grad)
        
        return total_loss

    def calculate_mah_loss(self, gen_c, gt_c, P_k, sigma_k):
        """
        Implements Specificity Loss from Section 3.1.
        """
        B, C, H, W = gen_c.shape
        # Flatten images to (B, 2*64*64)
        gen_flat = gen_c.view(B, -1)
        gt_flat = gt_c.view(B, -1)
        
        # Calculate difference vector
        diff = gt_flat - gen_flat

        # Project difference onto top-k principal components
        # (B, D) x (D, k) -> (B, k)
        projections = torch.matmul(diff, P_k.T)

        # Calculate the first term of L_mah: sum( ||proj_k||^2 / sigma_k^2 )
        # sigma_k should be (k,) tensor
        term1 = torch.sum((projections ** 2) / (sigma_k ** 2).unsqueeze(0), dim=1)

        # Calculate Residuals
        # Reconstruct the part of the difference explained by top-k components
        # (B, k) x (k, D) -> (B, D)
        diff_reconstructed = torch.matmul(projections, P_k)
        
        # Residual is strictly what's LEFT OVER after projecting
        residual = diff - diff_reconstructed
        
        # Calculate second term: ||residual||^2 / sigma_20^2
        # We use the last sigma (sigma_20) as the divisor for the residual
        sigma_last_sq = sigma_k[-1] ** 2
        term2 = torch.sum(residual ** 2, dim=1) / sigma_last_sq
        
        # Mean over the batch
        loss_mah = torch.mean(term1 + term2)
        
        return loss_mah

    def calculate_grad_loss(self, gen_c, gt_c):
        """
        Implements Gradient Loss from Equation 3.
        L_grad = || grad_h(C) - grad_h(f) ||^2 + || grad_v(C) - grad_v(f) ||^2
        """
        # Simple finite difference kernels for gradients
        k_h = torch.tensor([[-1.0, 0.0, 1.0]], device=self.device).view(1, 1, 1, 3)
        k_v = torch.tensor([[-1.0], [0.0], [1.0]], device=self.device).view(1, 1, 3, 1)

        # Replicate kernels for 2 channels (a, b)
        k_h = k_h.repeat(2, 1, 1, 1)
        k_v = k_v.repeat(2, 1, 1, 1)

        # Calculate gradients using functional conv2d
        # set groups=2 for independent channel convolution
        grad_h_gen = F.conv2d(gen_c, k_h, padding=(0, 1), groups=2)
        grad_h_gt = F.conv2d(gt_c, k_h, padding=(0, 1), groups=2)
        
        grad_v_gen = F.conv2d(gen_c, k_v, padding=(1, 0), groups=2)
        grad_v_gt = F.conv2d(gt_c, k_v, padding=(1, 0), groups=2)

        # Calculate squared L2 norm of differences
        loss_h = torch.mean((grad_h_gt - grad_h_gen) ** 2)
        loss_v = torch.mean((grad_v_gt - grad_v_gen) ** 2)

        return loss_h + loss_v