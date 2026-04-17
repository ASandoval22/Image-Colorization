import torch
import torch.nn as nn
import torchvision.models as models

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

class UNetHighCapacity(nn.Module):
    def __init__(self):
        super(UNetHighCapacity, self).__init__()
        # 1. Use ResNet152 (Huge increase in Encoder parameters)
        # Note: ResNet152 uses "Bottleneck" blocks where channels are [256, 512, 1024, 2048]
        self.weight = models.ResNet152_Weights.IMAGENET1K_V1
        self.resnet = models.resnet152(weights=self.weight)

        # Input Adaptation (Grayscale 3-channel input)
        self.encoder_input = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu
        )
        self.encoder_pool = self.resnet.maxpool

        # Encoder Layers (ResNet152)
        # layer1 out: 256 channels (vs 64 in ResNet34)
        # layer2 out: 512 channels (vs 128)
        # layer3 out: 1024 channels (vs 256)
        # layer4 out: 2048 channels (vs 512)
        self.down_layer1 = self.resnet.layer1 
        self.down_layer2 = self.resnet.layer2 
        self.down_layer3 = self.resnet.layer3 
        self.down_layer4 = self.resnet.layer4 

        # Bridge (2048 channels -> Massive parameter increase here)
        # 3x3 conv with 2048 in/out is ~37 Million params per layer
        self.bridge = nn.Sequential(
            ConvBlock(2048, 2048),
            ConvBlock(2048, 2048)
        )

        # --- DECODER ---
        
        # Up Block 1: Input 2048 (Bridge) -> Output 1024
        self.up1_tconv = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        # Skip connection from layer3 is 1024 channels. 
        # Total in_channels = 1024 (from tconv) + 1024 (from enc3) = 2048
        self.up1_conv = ConvBlock(2048, 1024) 

        # Up Block 2: Input 1024 -> Output 512
        self.up2_tconv = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        # Skip connection from layer2 is 512 channels.
        self.up2_conv = ConvBlock(512 + 512, 512) 

        # Up Block 3: Input 512 -> Output 256
        self.up3_tconv = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        # Skip connection from layer1 is 256 channels.
        self.up3_conv = ConvBlock(256 + 256, 256) 

        # Up Block 4: Input 256 -> Output 64
        # Note: We drop to 64 here to match the `encoder_pool` output (which is 64 in all ResNets)
        self.up4_tconv = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        # Skip from encoder_pool is 64 channels.
        self.up4_conv = ConvBlock(64 + 64, 64) 

        # Up Block 5: Input 64 -> Output 32
        self.up5_tconv = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        # Skip from original input is 3 channels
        self.up5_conv = ConvBlock(32 + 3, 32) 

        # Output Layer
        self.out_conv = nn.Sequential(
            nn.Conv2d(32, 2, kernel_size=1),
            nn.BatchNorm2d(2), 
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        enc1 = self.encoder_input(x)       # (B, 64, H/2, W/2)
        enc_pool = self.encoder_pool(enc1) # (B, 64, H/4, W/4)
        enc2 = self.down_layer1(enc_pool)  # (B, 256, H/4, W/4)
        enc3 = self.down_layer2(enc2)      # (B, 512, H/8, W/8)
        enc4 = self.down_layer3(enc3)      # (B, 1024, H/16, W/16)
        enc5 = self.down_layer4(enc4)      # (B, 2048, H/32, W/32)

        # Bridge
        bridge = self.bridge(enc5)         # (B, 2048, H/32, W/32)

        # Decoder
        up1 = self.up1_tconv(bridge)       # (B, 1024, H/16, W/16)
        up1 = torch.cat([up1, enc4], dim=1)
        up1 = self.up1_conv(up1)

        up2 = self.up2_tconv(up1)          # (B, 512, H/8, W/8)
        up2 = torch.cat([up2, enc3], dim=1)
        up2 = self.up2_conv(up2)

        up3 = self.up3_tconv(up2)          # (B, 256, H/4, W/4)
        up3 = torch.cat([up3, enc2], dim=1)
        up3 = self.up3_conv(up3)

        up4 = self.up4_tconv(up3)          # (B, 64, H/2, W/2)
        up4 = torch.cat([up4, enc1], dim=1)
        up4 = self.up4_conv(up4)

        up5 = self.up5_tconv(up4)          # (B, 32, H, W)
        up5 = torch.cat([up5, x], dim=1)
        up5 = self.up5_conv(up5)

        out = self.out_conv(up5)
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
    unet_model = UNetHighCapacity()
    count_parameters(unet_model)