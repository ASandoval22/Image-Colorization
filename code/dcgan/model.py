import torch
import random
import torch.nn as nn
import torchvision.datasets as dset
import numpy as np
import torchvision.utils as vutils

class Generator64(nn.Module):
    def __init__(self):
        super(Generator64, self).__init__()
        # Layer 1: 64 -> 32
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 2: 32 -> 16
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 3: 16 -> 8
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 4: 8 -> 4
        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 5: 4 -> 2
        self.enc5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 6 (Bottleneck): 2 -> 1
        self.enc6 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(inplace=True) # Paper switches to ReLU for expansive path
        )

        self.up1_tconv = nn.ConvTranspose2d(512, 512, kernel_size=4, stride=2, padding=1, bias=False)
        self.up1_bn = nn.BatchNorm2d(512) # 512 because we check dims after concat (512+512 -> ??? Wait, let's trace dims)
        
        self.up2_tconv = nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1, bias=False)
        self.up2_bn = nn.BatchNorm2d(512)
        
        self.up3_tconv = nn.ConvTranspose2d(1024, 256, kernel_size=4, stride=2, padding=1, bias=False)
        self.up3_bn = nn.BatchNorm2d(256)
        
        self.up4_tconv = nn.ConvTranspose2d(512, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.up4_bn = nn.BatchNorm2d(128)
        
        self.up5_tconv = nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1, bias=False)
        self.up5_bn = nn.BatchNorm2d(64)

        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(128, 2, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # --- ENCODER ---
        e1 = self.enc1(x)  # 32x32, 64 ch
        e2 = self.enc2(e1) # 16x16, 128 ch
        e3 = self.enc3(e2) # 8x8, 256 ch
        e4 = self.enc4(e3) # 4x4, 512 ch
        e5 = self.enc5(e4) # 2x2, 512 ch
        e6 = self.enc6(e5) # 1x1, 512 ch (Bottleneck)

        # --- DECODER ---
        
        # Block 1: Input e6 (512), Skip e5 (512)
        # Transpose e6 -> 512 ch
        d1 = self.up1_tconv(e6) 
        # Concatenate: 512 + 512 = 1024 channels
        d1 = torch.cat([d1, e5], dim=1) 

        d1 = self.relu(self.up1_bn(d1[:, :512])) # Normalize the generated part
        d1 = torch.cat([d1, e5], dim=1) # Then concat. Result: 1024 ch.

        # Block 2
        d2 = self.up2_tconv(d1) # 1024 -> 512
        d2 = self.relu(self.up2_bn(d2))
        d2 = torch.cat([d2, e4], dim=1) # 512 + 512 = 1024 ch

        # Block 3
        d3 = self.up3_tconv(d2) # 1024 -> 256
        d3 = self.relu(self.up3_bn(d3))
        d3 = torch.cat([d3, e3], dim=1) # 256 + 256 = 512 ch

        # Block 4
        d4 = self.up4_tconv(d3) # 512 -> 128
        d4 = self.relu(self.up4_bn(d4))
        d4 = torch.cat([d4, e2], dim=1) # 128 + 128 = 256 ch

        # Block 5
        d5 = self.up5_tconv(d4) # 256 -> 64
        d5 = self.relu(self.up5_bn(d5))
        d5 = torch.cat([d5, e1], dim=1) # 64 + 64 = 128 ch

        # Final
        out = self.final_layer(d5) # 128 -> 2
        
        return out
    
class Discriminator64(nn.Module):
    def __init__(self):
        super(Discriminator64, self).__init__()

        # Input: Grayscale (1) + Color (3) = 4 channels
        # Paper: "concatenated with the grayscale image"
        
        # Layer 1: 64x64 -> 32x32
        # RULE: "Batch-Norm is not applied on the first layer of discriminator"
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 2: 32x32 -> 16x16
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 3: 16x16 -> 8x8
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 4: 8x8 -> 4x4
        self.layer4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 5: 4x4 -> 1 (Scalar Output)
        # Paper: "map to a 1 dimensional output, followed by a sigmoid"
        # Since input is 4x4, a 4x4 kernel with stride 1, padding 0 reduces it to 1x1
        self.final_layer = nn.Sequential(
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, grayscale_input, color_input):
        # Concatenate inputs along channel dimension
        # grayscale: [Batch, 1, 64, 64]
        # color:     [Batch, 2, 64, 64]
        x = torch.cat([grayscale_input, color_input], dim=1) # -> [Batch, 3, 64, 64]
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.final_layer(x) # Shape: [Batch, 1, 1, 1]
        
        # Flatten to vector [Batch_size, 1]
        return x.view(-1, 1).squeeze(1) # Shape: [Batch_size]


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
    gen = Generator64()
    dis = Discriminator64()
    count_parameters(gen)
    count_parameters(dis)


# class DCGanModel(nn.Module):
#     def __init__(self):
#         super(DCGanModel, self).__init__()

#         self.seed = 999
#         random.seed(self.seed)
#         torch.manual_seed(self.seed)
#         torch.use_deterministic_algorithms(True)
#         self.batch_size = 128
#         self.image_size = 224
#         self.channels = 3
#         self.latent_gen_dim = 100
#         self.gen_feature_dim = 224
#         self.discriminator_feature_dim = 224
#         self.num_epochs = 5
#         self.lr = 0.0002
#         self.beta1 = 0.5

#         self.device = None

#         self.setup_device()

#         self.ngpu = 1
#         self.generator_model = nn.Sequential(
#             # input is Z, going into a convolution
#             nn.ConvTranspose2d( self.latent_gen_dim, self.gen_feature_dim * 8, 4, 1, 0, bias=False),
#             nn.BatchNorm2d(self.gen_feature_dim * 8),
#             nn.ReLU(True),
#             # state size. ``(ngf*8) x 4 x 4``
#             nn.ConvTranspose2d(self.gen_feature_dim * 8, self.gen_feature_dim * 4, 4, 2, 1, bias=False),
#             nn.BatchNorm2d(self.gen_feature_dim * 4),
#             nn.ReLU(True),
#             # state size. ``(ngf*4) x 8 x 8``
#             nn.ConvTranspose2d( self.gen_feature_dim * 4, self.gen_feature_dim * 2, 4, 2, 1, bias=False),
#             nn.BatchNorm2d(self.gen_feature_dim * 2),
#             nn.ReLU(True),
#             # state size. ``(ngf*2) x 16 x 16``
#             nn.ConvTranspose2d( self.gen_feature_dim * 2, self.gen_feature_dim, 4, 2, 1, bias=False),
#             nn.BatchNorm2d(self.gen_feature_dim),
#             nn.ReLU(True),
#             # state size. ``(ngf) x 32 x 32``
#             nn.ConvTranspose2d( self.gen_feature_dim, self.channels, 4, 2, 1, bias=False),
#             nn.Tanh()
#             # state size. ``(nc) x 64 x 64``
#         )

#         self.discriminator_model = self.main = nn.Sequential(
#             # input is ``(nc) x 64 x 64``
#             nn.Conv2d(self.channels, self.discriminator_feature_dim, 4, 2, 1, bias=False),
#             nn.LeakyReLU(0.2, inplace=True),
#             # state size. ``(ndf) x 32 x 32``
#             nn.Conv2d(self.discriminator_feature_dim, self.discriminator_feature_dim * 2, 4, 2, 1, bias=False),
#             nn.BatchNorm2d(self.discriminator_feature_dim * 2),
#             nn.LeakyReLU(0.2, inplace=True),
#             # state size. ``(ndf*2) x 16 x 16``
#             nn.Conv2d(self.discriminator_feature_dim * 2, self.discriminator_feature_dim * 4, 4, 2, 1, bias=False),
#             nn.BatchNorm2d(self.discriminator_feature_dim * 4),
#             nn.LeakyReLU(0.2, inplace=True),
#             # state size. ``(ndf*4) x 8 x 8``
#             nn.Conv2d(self.discriminator_feature_dim * 4, self.discriminator_feature_dim * 8, 4, 2, 1, bias=False),
#             nn.BatchNorm2d(self.discriminator_feature_dim * 8),
#             nn.LeakyReLU(0.2, inplace=True),
#             # state size. ``(ndf*8) x 4 x 4``
#             nn.Conv2d(self.discriminator_feature_dim * 8, 1, 4, 1, 0, bias=False),
#             nn.Sigmoid()
#         )

#         self.weights_init(self.discriminator_model)
#         self.weights_init(self.generator_model)
#         self.generator_model.__class__.__name__

#         self.loss_func = nn.BCELoss()

#         self.fixed_noise = torch.randn(self.gen_feature_dim, self.latent_gen_dim, 1, 1, device=self.device)

#         # Establish convention for real and fake labels during training
#         self.real_label = 1.
#         self.fake_label = 0.

#         # Setup Adam optimizers for both G and D
#         self.optimizerD = torch.optim.Adam(self.discriminator_model.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
#         self.optimizerG = torch.optim.Adam(self.generator_model.parameters(), lr=self.lr, betas=(self.beta1, 0.999))

#     # custom weights initialization called on ``netG`` and ``netD``
#     def weights_init(self, model):
#         classname = model.__class__.__name__
#         if classname.find('Conv') != -1:
#             nn.init.normal_(model.weight.data, 0.0, 0.02)
#         elif classname.find('BatchNorm') != -1:
#             nn.init.normal_(model.weight.data, 1.0, 0.02)
#             nn.init.constant_(model.bias.data, 0)

#     def setup_device(self):
#         self.device = torch.device("cuda:0" if torch.cuda.is_available() and self.ngpu > 0 else "cpu")
    
#     # Generator Code
#     def gen_forward(self, input):
#         return self.generator_model(input)
    
#     def dis_forward(self, input):
#         return self.discriminator_model(input)
    
#     def train_model(self, dataloader : torch.utils.data.DataLoader):
#         # Training Loop

#         # Lists to keep track of progress
#         img_list = []
#         G_losses = []
#         D_losses = []
#         iters = 0

#         print("Starting Training Loop...")
#         # For each epoch
#         for epoch in range(self.num_epochs):
#             # For each batch in the dataloader
#             for i, data in enumerate(dataloader, 0):

#                 ############################
#                 # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
#                 ###########################
#                 ## Train with all-real batch
#                 self.discriminator_model.zero_grad()
#                 # Format batch
#                 real_cpu = data[0].to(self.device)
#                 b_size = real_cpu.size(0)
#                 label = torch.full((b_size,), self.real_label, dtype=torch.float, device=self.device)
#                 # Forward pass real batch through D
#                 output = self.discriminator_model(real_cpu).view(-1)
#                 # Calculate loss on all-real batch
#                 errD_real : torch.Tensor = self.loss_func(output, label)
#                 # Calculate gradients for D in backward pass
#                 errD_real.backward()
#                 D_x = output.mean().item()

#                 ## Train with all-fake batch
#                 # Generate batch of latent vectors
#                 noise = torch.randn(b_size, self.latent_gen_dim, 1, 1, device=self.device)
#                 # Generate fake image batch with G
#                 fake : torch.Tensor = self.generator_model(noise)
#                 label.fill_(self.fake_label)
#                 # Classify all fake batch with D
#                 output = self.discriminator_model(fake.detach()).view(-1)
#                 # Calculate D's loss on the all-fake batch
#                 errD_fake : torch.Tensor = self.loss_func(output, label)
#                 # Calculate the gradients for this batch, accumulated (summed) with previous gradients
#                 errD_fake.backward()
#                 D_G_z1 = output.mean().item()
#                 # Compute error of D as sum over the fake and the real batches
#                 errD = errD_real + errD_fake
#                 # Update D
#                 self.optimizerD.step()

#                 ############################
#                 # (2) Update G network: maximize log(D(G(z)))
#                 ###########################
#                 self.generator_model.zero_grad()
#                 label.fill_(self.real_label)  # fake labels are real for generator cost
#                 # Since we just updated D, perform another forward pass of all-fake batch through D
#                 output = self.discriminator_model(fake).view(-1)
#                 # Calculate G's loss based on this output
#                 errG : torch.Tensor = self.loss_func(output, label)
#                 # Calculate gradients for G
#                 errG.backward()
#                 D_G_z2 = output.mean().item()
#                 # Update G
#                 self.optimizerG.step()

#                 # Output training stats
#                 if i % 50 == 0:
#                     print('[%d/%d][%d/%d]\tLoss_D: %.4f\tLoss_G: %.4f\tD(x): %.4f\tD(G(z)): %.4f / %.4f'
#                         % (epoch, self.num_epochs, i, len(dataloader),
#                             errD.item(), errG.item(), D_x, D_G_z1, D_G_z2))

#                 # Save Losses for plotting later
#                 G_losses.append(errG.item())
#                 D_losses.append(errD.item())

#                 # Check how the generator is doing by saving G's output on fixed_noise
#                 if (iters % 500 == 0) or ((epoch == self.num_epochs-1) and (i == len(dataloader)-1)):
#                     with torch.no_grad():
#                         fake = self.generator_model(self.fixed_noise).detach().cpu()
#                     img_list.append(vutils.make_grid(fake, padding=2, normalize=True))

#                 iters += 1
