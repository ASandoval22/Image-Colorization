import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import models

class MDNModel(nn.Module):
    def __init__(self, input_channels=1, num_components=8, latent_dim=64):
        super(MDNModel, self).__init__()
        
        self.num_components = num_components
        self.latent_dim = latent_dim
        
        vgg16 = models.vgg16(pretrained=True)
        
        # Slice the features module up to layer 23 (exclusive),
        # which includes layers 0 through 22.
        self.features = nn.Sequential(*list(vgg16.features.children())[:23])

        # Freeze parameters since we only use it for extraction
        for param in self.features.parameters():
            param.requires_grad = False

        '''

        CReLU (5, 1, 384) → B → CReLU (5, 1, 320) → B →

        CReLU (5, 1, 288) → B → CReLU (5, 2, 256) → B →

        CReLU (5, 1, 128) → B → F C(4096) → F C(8 × d + 8)

        '''

        # --- MDN Convolutional Layers ---
        # Switched to Conv -> BN -> ReLU order for stability
        
        # Input: (B, 512, 28, 28)
        self.layer1 = nn.Sequential(
            nn.Conv2d(512, 384, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True)
        )
        # Out: (B, 384, 28, 28)

        self.layer2 = nn.Sequential(
            nn.Conv2d(384, 320, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(320),
            nn.ReLU(inplace=True)
        )
        # Out: (B, 320, 28, 28)

        self.layer3 = nn.Sequential(
            nn.Conv2d(320, 288, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(288),
            nn.ReLU(inplace=True)
        )
        # Out: (B, 288, 28, 28)

        self.layer4 = nn.Sequential(
            nn.Conv2d(288, 256, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        # Out: (B, 256, 14, 14)

        self.layer5 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        # Out: (B, 128, 14, 14)

        # --- Fully Connected Layers ---
        self.fc1 = nn.Linear(128 * 14 * 14, 4096)
        
        # Output layer for 8 components * 64-dim means + 8 component weights
        self.fc2 = nn.Linear(4096, self.num_components * self.latent_dim + self.num_components)

    def forward(self, x):
        # x should be (B, 1, 64, 64)
        
        # --- 1. Pre-process for VGG ---
        # VGG expects 3-channel, 224x224, normalized images
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=True)
        # Normalize (VGG normalization, not strictly necessary if frozen but good practice)
        # x = self.vgg_normalize(x) # You might add this if needed

        # --- 2. Feature Extraction ---
        x = self.features(x) # Out: (B, 512, 28, 28)
        
        # --- 3. MDN Convolutions ---
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x) # Out: (B, 128, 14, 14)

        # Flatten the tensor
        x = x.view(x.size(0), -1) # Out: (B, 128 * 14 * 14)

        # --- 4. Fully Connected Layers ---
        x = F.relu(self.fc1(x))
        x = self.fc2(x) # Out: (B, 520)
        
        # --- 5. Split Output ---
        # Split into means (first 512) and weight logits (last 8)
        means_flat = x[:, :-self.num_components]    # (B, 512)
        weight_logits = x[:, -self.num_components:] # (B, 8)

        # Reshape means to (Batch, 8, 64)
        means = means_flat.view(x.size(0), self.num_components, self.latent_dim)
        
        # Apply softmax to get final mixture weights
        weights = F.softmax(weight_logits, dim=1)  # (B, 8)
        
        return means, weights
    
def count_parameters(model):
    # Sum up all parameters
    total_params = sum(p.numel() for p in model.parameters())
    
    # Sum up only parameters that require gradients (trainable)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Total Parameters:     {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    return total_params, trainable_params

if __name__ == "__main__":
    # Example usage
    mdn_model = MDNModel(input_channels=1, num_components=8, latent_dim=64)
    count_parameters(mdn_model)