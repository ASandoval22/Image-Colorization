import os
import sys
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from mdn_model import MDNModel
from vae.vae_model import Encoder, VAEModel, Decoder
from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from decoder_loss import DecoderLoss

total_images, h, w = 126227, 64, 64

def run(epochs=10, batch_size=64, lr=0.01, device="cuda", checkpoint=None, checkpoint_freq=1, log_file=True, vae_model_path=None, num_workers=4, data_type="church"):
    if vae_model_path is None:
        raise ValueError("vae_model_path must be provided to load the pretrained VAE model.")

    # Create the Dataset
    if data_type == "church":
        train_dataset = ChurchDataset(
            l_path='dataset/church_outdoor_train_l.dat',
            ab_path='dataset/church_outdoor_train_ab.dat',
            shape_l=(total_images, 64, 64, 1),
            shape_ab=(total_images, 64, 64, 2)
        )
    else:
        train_dataset = FaceDataset(
            'dataset/face-dataset-training.npz'
        )

    # Load the pretrained VAE model
    
    # --- 1. Model Setup ---
    encoder = Encoder()
    decoder = Decoder()
    vae_model = VAEModel(encoder, decoder) # Loss not needed for testing

    if vae_model_path is not None:
        if os.path.exists(vae_model_path):
            # Use map_location to handle loading GPU models on CPU if needed
            saved_vae_checkpoint = torch.load(vae_model_path, map_location=device)

            vae_model.load_state_dict(saved_vae_checkpoint['model_state'])
            print(f"Loaded model weights from {vae_model_path}")
        else:
            print(f"ERROR: Model file not found at {vae_model_path}")
            return

    vae_model.to(device)

    # Set to eval mode since we're not training the VAE here
    vae_model.eval()

    print(f"VAE model loaded successfully from {vae_model_path}.")

    # Define MDN Model
    model = MDNModel()
    model.to(device)
    print(f"Model created successfully and moved to {device}.")

    # Create the DataLoader
    # Batch size 64 is from the paper
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)

    # define Optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print("Model, optimizer, and dataloader set up successfully.")

    start_epoch = 0
    # Load checkpoint if provided
    if checkpoint is not None:
        print(f"Loading checkpoint from {checkpoint}...")
        checkpoint = torch.load(checkpoint, map_location=device)

        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch']
        print("Checkpoint loaded successfully.")
    
    num_epochs = epochs # The paper trained for 10 epochs
    print("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0
        
        for i, (l_batch, ab_batch) in enumerate(train_loader):
            # Move batch data to the GPU
            l_batch = l_batch.to(device)
            ab_batch = ab_batch.to(device)
            
            optimizer.zero_grad()
            
            # Get 8 means and weights from MDN model
            pred_means, pred_pi = model(l_batch)

            # Pick the gaussian
            # component m = arg min
            # i
            # kz − µi(G, φ)k2 with predicted
            # mean closest to the ground truth code z and only optimize
            # that component per training step.
            min_indices = None
            with torch.no_grad():
                # Get the latent code z from the VAE encoder
                mu, _ = vae_model.encoder(ab_batch)

            # 3. Calculate Min-Approximation Loss
            # Expand target_z to (B, 1, 64) for broadcasting
            target_z_expanded = mu.unsqueeze(1)

            # Calculate squared L2 distance to ALL means: (B, 8)
            # dists^2 = sum((mean - target)^2, dim=2)
            dists_sq = torch.sum((pred_means - target_z_expanded)**2, dim=2)

            # Find index of component with smallest distance
            min_dists_sq, min_indices = torch.min(dists_sq, dim=1) # values=(B,), indices=(B,)

            # Select the pi for the best component
            # Use gather for robust indexing: gather wants same Dim count, so unsqueeze min_indices
            min_pi = pred_pi.gather(1, min_indices.unsqueeze(1)).squeeze(1) # (B,)

            # Calculate Losses (Equation 6)
            # L_mdn = -log(pi_m) + ||z - mu_m||^2 / (2 * sigma^2)
            # fixed sigma = 1, so 2*sigma^2 = 2
            nll_loss = -torch.log(min_pi + 1e-8).mean()
            l2_loss = (min_dists_sq / 2.0).mean()

            total_loss = nll_loss + l2_loss
            
            total_loss.backward()

            # Gradient clipping to avoid exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()
            
            running_loss += total_loss.item()
            
            if (i + 1) % 50 == 0:  # Print stats every 50 batches
                print(f"Epoch [{epoch+1}/{num_epochs}], "
                      f"Batch [{i+1}/{len(train_loader)}], "
                      f"Loss: {total_loss.item():.9f}")
                
        avg_train_loss = running_loss / len(train_loader)
        print(f"--- Epoch {epoch+1} Summary ---")
        print(f"Average Training Loss: {avg_train_loss:.9f}")
        
        # write logs to log_file
        if log_file:
            # create log file if it doesn't exist
            log_file_path = f"{data_type}_mdn_training_log_{batch_size}_{lr}.csv"
            if not os.path.exists(log_file_path):
                with open(log_file_path, 'w') as f:
                    f.write("epoch,avg_train_loss\n")
            with open(log_file_path, 'a') as f:
                f.write(f"{epoch+1},{avg_train_loss:.9f}\n")

        if (epoch + 1) % checkpoint_freq == 0:
            # Checkpointing
            torch.save({
                'epoch': epoch + 1,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'loss': avg_train_loss
            }, f"{data_type}_mdn_{batch_size}_{lr}_{epoch+1}.pth")
            print(f"Model checkpoint saved for epoch {epoch+1}.")

    print("Finished Training.")

if __name__ == "__main__":
    # Take the arguments and run
    # example run: python3 vae/train_mdn.py --epochs 10 --batch-size 64 --lr 0.001 --device cuda --checkpoint_freq 1 --log_file mdn_training_log.csv --vae_model_path face_vae_color_64_0.001_0.04_0.8_0.001.pth --num_workers 4 --data_type face
    parser = argparse.ArgumentParser(description="VAE colorization training")
    parser.add_argument("--epochs", "-e", type=int, default=10, help="number of epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=64, help="training batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="checkpoint file to resume from")
    parser.add_argument("--checkpoint_freq", type=int, default=1, help="save checkpoint every N epochs")
    parser.add_argument("--log_file", type=bool, default=True, help="Whether to log training progress")
    parser.add_argument("--vae_model_path", type=str, default=None, help="pretrained VAE model path")
    parser.add_argument("--num_workers", type=int, default=4, help="number of workers for DataLoader")
    parser.add_argument("--data_type", type=str, default="church", help="Type of dataset (e.g., church, face)")

    args = parser.parse_args()

    # Expose parsed args to the rest of the module (run can be updated to use them)
    run.cli_args = args

    print(f"Starting with args: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, device={args.device}, num_workers={args.num_workers}, data_type={args.data_type}")
    run(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint=args.checkpoint,
        checkpoint_freq=args.checkpoint_freq,
        log_file=args.log_file,
        vae_model_path=args.vae_model_path,
        num_workers=args.num_workers,
        data_type=args.data_type
    )