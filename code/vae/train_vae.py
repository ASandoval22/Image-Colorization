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

from vae.vae_model import Decoder, Encoder, VAEModel
from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from decoder_loss import DecoderLoss

total_images, h, w = 126227, 64, 64

def run(epochs=10, batch_size=64, lr=0.01, device="cuda", checkpoint=None, checkpoint_freq=1, log_file=True, kl_loss_weight=0.1, lambda_mah=0.1, lambda_grad=1e-3, num_workers=4, data_type="church"):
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

    # get p_k and sigma_k for VAE from pca_data
    pca_dir = 'pca_data'
    P_k = torch.from_numpy(
        np.load(os.path.join(pca_dir, f'{data_type}_P_k.npy'))
    ).float().to(device)  # (k, 8192)
    sigma_k = torch.from_numpy(
        np.load(os.path.join(pca_dir, f'{data_type}_sigma_k.npy'))
    ).float().to(device)  # (k,)

    print("P_k shape:", P_k.shape)
    print("sigma_k shape:", sigma_k.shape)

    # Create the VAE model
    encoder = Encoder()
    decoder = Decoder()
    decoder_loss_fn = DecoderLoss(device=device, lambda_mah=lambda_mah, lambda_grad=lambda_grad, data_type=data_type)
    encoder.to(device)
    decoder.to(device)
    decoder_loss_fn.to(device)
    model = VAEModel(encoder, decoder)
    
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
    
    model.to(device)
    print(f"Model created successfully and moved to {device}.")


    # --- E. The Training Loop ---
    num_epochs = epochs # The paper trained for 10 epochs
    print("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0
        
        for i, (l_batch, ab_batch) in enumerate(train_loader):
            # Move batch data to the GPU
            l_batch = l_batch.to(device)
            ab_batch = ab_batch.to(device)
            # L: [0, 1], AB: [-1, 1]
            
            optimizer.zero_grad()
            
            color_output, z_mean, z_logvar = model(ab_batch) # generated_color, z_mean, z_logvar

            # calculate losses
            decoder_loss = decoder_loss_fn(color_output, ab_batch, P_k, sigma_k)

            kl_loss = -0.5 * torch.sum(1 + z_logvar - z_mean.pow(2) - z_logvar.exp(), dim=1)
            kl_loss = torch.mean(kl_loss)
            
            total_loss = decoder_loss + kl_loss_weight * kl_loss

            # backpropagation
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
            log_file_path = f"{data_type}_vae_training_log_{batch_size}_{lr}_{kl_loss_weight}_{lambda_mah}_{lambda_grad}.csv"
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
            }, f"{data_type}_vae_color_{batch_size}_{lr}_{kl_loss_weight}_{lambda_mah}_{lambda_grad}_{epoch+1}.pth")
            print(f"Model checkpoint saved for epoch {epoch+1}.")

    print("Finished Training.")

if __name__ == "__main__":
    # Take the arguments and run
    # example run: python vae/train_vae.py --epochs 10 --batch-size 64 --lr 0.001 --device cuda --checkpoint_freq 1 --log_file True --kl_loss_weight 0.06 --lambda_mah 0.8 --lambda_grad 0.001 --num_workers 4 --data_type face
    parser = argparse.ArgumentParser(description="VAE colorization training")
    parser.add_argument("--epochs", "-e", type=int, default=10, help="number of epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=64, help="training batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="checkpoint file to resume from")
    parser.add_argument("--checkpoint_freq", type=int, default=1, help="save checkpoint every N epochs")
    parser.add_argument("--log_file", type=bool, default=True, help="whether to log training progress")
    parser.add_argument("--kl_loss_weight", type=float, default=0.1, help="weight for KL divergence loss")
    parser.add_argument("--lambda_mah", type=float, default=0.1, help="weight for Mahalanobis loss")
    parser.add_argument("--lambda_grad", type=float, default=1e-3, help="weight for gradient loss")
    parser.add_argument("--num_workers", type=int, default=4, help="number of workers for DataLoader")
    parser.add_argument("--data_type", type=str, default="church", help="type of dataset to use (church or face)")

    args = parser.parse_args()

    # Expose parsed args to the rest of the module (run can be updated to use them)
    run.cli_args = args

    print(f"Starting with args: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, device={args.device}, num_workers={args.num_workers}" f", data_type={args.data_type}")
    run(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint=args.checkpoint,
        checkpoint_freq=args.checkpoint_freq,
        log_file=args.log_file,
        kl_loss_weight=args.kl_loss_weight,
        lambda_mah=args.lambda_mah,
        lambda_grad=args.lambda_grad,
        num_workers=args.num_workers,
        data_type=args.data_type
    )