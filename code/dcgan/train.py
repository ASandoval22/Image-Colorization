import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.dataset import ColorizationDataset
from data.dataset import load_dataset
from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from model import Generator64, Discriminator64
import argparse

church_total_images, church_h, church_w = 126227, 64, 64

def run(epochs=10, batch_size=64, lr=0.0002, device="cuda", checkpoint=None, checkpoint_freq=1, log_file=None, data_type="church"):
    # Create the Dataset
    if data_type == "church":
        train_dataset = ChurchDataset(
            l_path='dataset/church_outdoor_train_l.dat',
            ab_path='dataset/church_outdoor_train_ab.dat',
            shape_l=(church_total_images, church_h, church_w, 1),
            shape_ab=(church_total_images, church_h, church_w, 2)
        )
    else:
        train_dataset = FaceDataset(
            'dataset/face-dataset-training.npz'
        )

    # Create the Generator and Discriminator models
    generator = Generator64().to(device)
    discriminator = Discriminator64().to(device)

    optimizer_generator = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_discriminator = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    start_epoch = 0
    # Load checkpoint if provided
    if checkpoint is not None:
        print(f"Loading checkpoint from {checkpoint}...")
        checkpoint = torch.load(checkpoint, map_location=device)

        generator.load_state_dict(checkpoint['generator_state'])
        discriminator.load_state_dict(checkpoint['discriminator_state'])
        optimizer_generator.load_state_dict(checkpoint['optimizer_generator_state'])
        optimizer_discriminator.load_state_dict(checkpoint['optimizer_discriminator_state'])
        start_epoch = checkpoint['epoch']
        print("Checkpoint loaded successfully.")
    
    generator.to(device)
    discriminator.to(device)
    print(f"Model created successfully and moved to {device}.")    
    
    # Create the DataLoader
    # Batch size 64 is from the paper
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Define Losses, reference from the paper
    loss_L1 = nn.L1Loss()
    adversarial_loss = nn.BCELoss()
    
    # Weight for L1 regularization 
    lambda_L1 = 100.0
    
    # The Training Loop
    num_epochs = epochs # The paper trained for 10 epochs
    print("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        generator.train()  # Set model to training mode
        discriminator.train()  # Set discriminator to training mode
        running_loss = 0.0
        
        for i, (l_batch, ab_batch) in enumerate(train_loader):
            # Move batch data to the GPU
            # L: [0, 1], AB: [-1, 1]
            l_batch = l_batch.to(device) # (B, 1, 64, 64)
            ab_batch = ab_batch.to(device) # (B, 2, 64, 64)

            # Real labels = 0.9 instead of 1.0 to stabilize Discriminator
            real_labels = torch.full((l_batch.size(0),), 0.9, device=device)
            fake_labels = torch.full((l_batch.size(0),), 0.0, device=device)

            #  Train Discriminator
            optimizer_discriminator.zero_grad()
            
            # Generate fake images
            color_output = generator(l_batch)
            
            # Real Loss
            # FIX 4: Pass arguments separately: discriminator(grayscale, color)
            outputs_real = discriminator(l_batch, ab_batch)
            d_loss_real = adversarial_loss(outputs_real, real_labels)
            
            # Fake Loss
            # Detach generator output so we don't backprop into G yet
            outputs_fake = discriminator(l_batch, color_output.detach())
            d_loss_fake = adversarial_loss(outputs_fake, fake_labels)
            
            d_loss = (d_loss_real + d_loss_fake) * 0.5
            d_loss.backward()
            optimizer_discriminator.step()

            #  Train Generator
            optimizer_generator.zero_grad()
            
            # Adversarial Loss
            g_labels = torch.ones(l_batch.size(0), device=device)
            
            outputs_fake_for_g = discriminator(l_batch, color_output)
            g_adv_loss = adversarial_loss(outputs_fake_for_g, g_labels)
            
            # L1 Loss (Pixel-wise distance)
            g_l1_loss = loss_L1(color_output, ab_batch)

            # Total = Adv + 100 * L1
            g_total_loss = g_adv_loss + (lambda_L1 * g_l1_loss)
            
            g_total_loss.backward()
            optimizer_generator.step()
            
            running_loss += g_total_loss.item()
            
            if (i + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], "
                      f"Batch [{i+1}/{len(train_loader)}], "
                      f"D Loss: {d_loss.item():.4f}, G Loss: {g_total_loss.item():.4f}")
                
        avg_train_loss = running_loss / len(train_loader)
        print(f"--- Epoch {epoch+1} Summary ---")
        print(f"Average Training Loss: {avg_train_loss:.9f}")
        
        # write logs to log_file
        if log_file:
            log_file_name = f"dcgan_log_{data_type}_{batch_size}_{lr}.csv"
            # create log file if it doesn't exist
            if not os.path.exists(log_file_name):
                with open(log_file_name, 'w') as f:
                    f.write("epoch,avg_train_loss\n")
            with open(log_file_name, 'a') as f:
                # csv format: epoch, avg_train_loss
                f.write(f"{epoch+1},{avg_train_loss:.9f}\n")

        # Checkpointing
        if (epoch + 1) % checkpoint_freq == 0:
            torch.save({
                'epoch': epoch + 1,
                'generator_state': generator.state_dict(),
                'discriminator_state': discriminator.state_dict(),
                'optimizer_generator_state': optimizer_generator.state_dict(),
                'optimizer_discriminator_state': optimizer_discriminator.state_dict(),
                'loss': avg_train_loss
            }, f"dcgan_{data_type}_{batch_size}_{lr}_{epoch+1}.pth")

            print(f"Model checkpoint saved for epoch {epoch+1}.")
    print("Finished Training.")

if __name__ == "__main__":
    # Take the arguments and run
    # example run: python3 dcgan/train.py --epochs 10 --batch-size 64 --lr 0.0002 --device cuda --checkpoint_freq 1 --log_file True --data_type church
    parser = argparse.ArgumentParser(description="DCGAN colorization training")
    parser.add_argument("--epochs", "-e", type=int, default=10, help="number of epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=64, help="training batch size")
    parser.add_argument("--lr", type=float, default=0.0002, help="learning rate")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="checkpoint file to resume from")
    parser.add_argument("--checkpoint_freq", type=int, default=1, help="save checkpoint every N epochs")
    parser.add_argument("--log_file", type=bool, default=False, help="whether to log training progress")
    parser.add_argument("--data_type", type=str, default="church", help="type of dataset to use (church or face)")
    args = parser.parse_args()

    # Expose parsed args to the rest of the module (run can be updated to use them)
    run.cli_args = args

    print(f"Starting with args: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, device={args.device} ,data_type={args.data_type}")
    run(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint=args.checkpoint,
        checkpoint_freq=args.checkpoint_freq,
        log_file=args.log_file,
        data_type=args.data_type,
    )