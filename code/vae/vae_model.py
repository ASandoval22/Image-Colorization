import torch
import torch.nn as nn

# Convolutional Block: Conv -> BatchNorm
class ConvBlock(nn.Module):
    """
    Encoder Block: Conv -> BatchNorm -> ReLU
    """
    def __init__(self, in_c, out_c, k, s, p):
        super(ConvBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Encoder(nn.Module):
    def __init__(self, d=64, dropout_prob=0.5):
        super(Encoder, self).__init__()
        # Input: (Batch, 2, 64, 64)
        # k=5, s=2, p=2 -> strictly halves dimensions (e.g. 64 -> 32)
        self.conv1 = ConvBlock(2, 128, k=5, s=2, p=2)    # -> (128, 32, 32)
        self.conv2 = ConvBlock(128, 256, k=5, s=2, p=2)  # -> (256, 16, 16)
        self.conv3 = ConvBlock(256, 512, k=5, s=2, p=2)  # -> (512, 8, 8)
        # k=4, s=2, p=1 -> strictly halves dimensions (e.g. 8 -> 4)
        self.conv4 = ConvBlock(512, 1024, k=4, s=2, p=1) # -> (1024, 4, 4)

        # Flatten 1024*4*4 to Latent Dimension 'd'
        self.flat_size = 1024 * 4 * 4
        self.dropout = nn.Dropout(p=dropout_prob)
        self.fc_mu = nn.Linear(self.flat_size, d)
        self.fc_logvar = nn.Linear(self.flat_size, d)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.dropout(x)       # Apply dropout before FC layers
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

class UpSampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=4, kernel_size=4, stride=1, padding=2):
        super(UpSampleBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.block(x)
        return x

class Decoder(nn.Module):
    def __init__(self, d=64):
        super(Decoder, self).__init__()
        self.d = d

        # Input: 1 x 1 x d -> U(4) -> C_ReLU(4, 1, 1024) -> B = 4 x 4 x 1024
        self.layer1 = UpSampleBlock(d, 1024, scale_factor=4, kernel_size=3, stride=1, padding=1)
        
        # U(2) -> C_ReLU(5, 1, 512) -> B = 8 x 8 x 512
        self.layer2 = UpSampleBlock(1024, 512, scale_factor=2, kernel_size=5, stride=1, padding=2)

        # U(2) -> C_ReLU(5, 1, 256) -> B = 16 x 16 x 256
        self.layer3 = UpSampleBlock(512, 256, scale_factor=2, kernel_size=5, stride=1, padding=2)
        
        # U(2) -> C_ReLU(5, 1, 128) -> B = 32 x 32 x 128
        self.layer4 = UpSampleBlock(256, 128, scale_factor=2, kernel_size=5, stride=1, padding=2)

        # U(2) -> C_tanh(5, 1, 2) -> B = 64 x 64 x 2
        self.layer5 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 2, kernel_size=5, stride=1, padding=2),
            nn.Tanh() # -1 to 1 output
        )

    def forward(self, z):
        # Reshape input z from [batch_size, d] to [batch_size, d, 1, 1]
        x = z.view(-1, self.d, 1, 1)
        
        x = self.layer1(x) # Output: 4x4
        x = self.layer2(x) # Output: 8x8
        x = self.layer3(x) # Output: 16x16
        x = self.layer4(x) # Output: 32x32
        x = self.layer5(x) # Output: 64x64x2
        
        return x

class VAEModel(nn.Module):
    def __init__(self, encoder, decoder):
        super(VAEModel, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def reparameterize(self, z_mean, z_logvar):
        # Reparameterization trick
        std = torch.exp(0.5 * z_logvar)
        eps = torch.randn_like(std)
        return z_mean + eps * std

    def forward(self, ground_truth_color):
        # Define the forward pass
        z_mean, z_logvar = self.encoder(ground_truth_color)

        z = self.reparameterize(z_mean, z_logvar)

        generated_color = self.decoder(z)

        return generated_color, z_mean, z_logvar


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
    encoder = Encoder(d=64, dropout_prob=0.5)
    decoder = Decoder(d=64)
    vae_model = VAEModel(encoder, decoder)
    count_parameters(vae_model)