import torch
import torch.nn as nn
import torchvision.models as models

# Convolutional Block: Conv -> BatchNorm -> ReLU
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv_block(x)

# UNet Model from the paper "Image Colorization using U-Net with Skip Connections and Fusion Layer on Landscape Images"
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        # Pretrained ResNet34 as Encoder
        self.weight = models.ResNet34_Weights.IMAGENET1K_V1
        self.resnet = models.resnet34(weights=self.weight)

        # Input channel is 3 for grayscale images (L * L * L)
        self.encoder_input = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu
        )
        
        # Input Pool (maxpool)
        # This is the "Input Pool" from the paper 
        self.encoder_pool = self.resnet.maxpool

        self.down_layer1 = self.resnet.layer1 # 64 channels
        self.down_layer2 = self.resnet.layer2 # 128 channels
        self.down_layer3 = self.resnet.layer3 # 256 channels
        self.down_layer4 = self.resnet.layer4 # 512 channels

        self.bridge = nn.Sequential(
            ConvBlock(512, 512),
            ConvBlock(512, 512)
        )

        # Up Block 1 (Fusion Layer)
        self.up1_tconv = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up1_conv = ConvBlock(256 + 256, 256) # Concat(256 from tconv + 256 from encoder3)

        # Up Block 2
        self.up2_tconv = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up2_conv = ConvBlock(128 + 128, 128) # Concat(128 from tconv + 128 from encoder2)
        # Up Block 3
        self.up3_tconv = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up3_conv = ConvBlock(64 + 64, 64) # Concat(64 from tconv + 64 from encoder1)

        # Up Block 4
        self.up4_tconv = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.up4_conv = ConvBlock(32 + 64, 32) # Concat(32 from tconv + 64 from encoder_pool)

        # Up Block 5 (Proposed skip connection)
        self.up5_tconv = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.up5_conv = ConvBlock(16 + 3, 16) # Concat(16 from tconv + 3 from original input)
        # 6. --- FINAL OUTPUT LAYER (a*, b* channels) ---
        self.out_conv = nn.Sequential(
            nn.Conv2d(16, 2, kernel_size=1),
            nn.BatchNorm2d(2), 
            nn.Sigmoid() # To ensure output is in [0, 1]
        )

    def forward(self, x):
        # Encoder
        enc1 = self.encoder_input(x)  # Output size: (B, 64, H/2, W/2)
        enc_pool = self.encoder_pool(enc1)  # Output size: (B, 64, H/4, W/4)
        enc2 = self.down_layer1(enc_pool)  # Output size: (B, 64, H/4, W/4)
        enc3 = self.down_layer2(enc2)  # Output size: (B, 128, H/8, W/8)
        enc4 = self.down_layer3(enc3)  # Output size: (B, 256, H/16, W/16)
        enc5 = self.down_layer4(enc4)  # Output size: (B, 512, H/32, W/32)

        # Bridge
        bridge = self.bridge(enc5)  # Output size: (B, 512, H/32, W/32)

        # Decoder
        up1 = self.up1_tconv(bridge)  # Output size: (B, 256, H/16, W/16)
        up1 = torch.cat([up1, enc4], dim=1)  # Concatenate with encoder4
        up1 = self.up1_conv(up1)  # Output size: (B, 256, H/16, W/16)

        up2 = self.up2_tconv(up1)  # Output size: (B, 128, H/8, W/8)
        up2 = torch.cat([up2, enc3], dim=1)  # Concatenate with encoder3
        up2 = self.up2_conv(up2)  # Output size: (B, 128, H/8, W/8)

        up3 = self.up3_tconv(up2)  # Output size: (B, 64, H/4, W/4)
        up3 = torch.cat([up3, enc2], dim=1)  # Concatenate with encoder2
        up3 = self.up3_conv(up3)  # Output size: (B, 64, H/4, W/4)

        up4 = self.up4_tconv(up3)  # Output size: (B, 32, H/2, W/2)
        up4 = torch.cat([up4, enc1], dim=1)  # Concatenate with encoder_pool
        up4 = self.up4_conv(up4)  # Output size: (B, 32, H/2, W/2)
        up5 = self.up5_tconv(up4)  # Output size: (B, 16, H, W)
        up5 = torch.cat([up5, x], dim=1)  # Concatenate with original input
        up5 = self.up5_conv(up5)  # Output size: (B, 16, H, W)  
        out = self.out_conv(up5)  # Output size: (B, 2, H, W)
        return out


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
    unet_model = UNet()
    count_parameters(unet_model)
    