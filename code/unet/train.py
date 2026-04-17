import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from decoder_loss import DecoderLoss
from data.dataset import ColorizationDataset
from data.dataset import load_dataset
from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from model import UNet
from model_high import UNetHighCapacity
import argparse
import numpy as np

church_total_images, church_h, church_w = 126227, 64, 64

def run(epochs=10, batch_size=64, lr=0.01, device="cuda", checkpoint=None, checkpoint_freq=1, log_file=None, data_type="church", loss_type="custom", model_size="low"):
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

    # Create the UNet model
    if model_size == "high":
        model = UNetHighCapacity()
    else:
        model = UNet()
    model.to(device)
    
    start_epoch = 0
    # Load checkpoint if provided
    optimizer = optim.Adam(model.parameters(), lr=lr)
    if checkpoint is not None:
        print(f"Loading checkpoint from {checkpoint}...")
        checkpoint = torch.load(checkpoint, map_location=device)

        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch']
        print("Checkpoint loaded successfully.")
    
    print(f"Model created successfully and moved to {device}.")    
    
    # Create the DataLoader
    # Batch size 64 is from the paper
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # temp fix: define lambda_mah and lambda_grad here
    lambda_mah = 0.1
    lambda_grad = 1e-3
    # Define Losses and Optimizer, reference from the paper
    if loss_type == "custom":
        print("Using custom DecoderLoss.")
        loss_fn = DecoderLoss(device=device, lambda_mah=lambda_mah, lambda_grad=lambda_grad, data_type=data_type)
    elif loss_type == "mse":
        print("Using MSELoss.")
        loss_fn = nn.MSELoss()
    else:
        loss_fn = nn.L1Loss()
        print("Using MAELoss.")

    pca_dir = 'pca_data'
    P_k = torch.from_numpy(
        np.load(os.path.join(pca_dir, f'{data_type}_P_k.npy'))
    ).float().to(device)  # (k, 8192)
    sigma_k = torch.from_numpy(
        np.load(os.path.join(pca_dir, f'{data_type}_sigma_k.npy'))
    ).float().to(device)  # (k,)


    # The Training Loop
    num_epochs = epochs # The paper trained for 10 epochs
    print("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0
        
        for i, (l_batch, ab_batch) in enumerate(train_loader):
            # Move batch data to the GPU
            l_batch = l_batch.to(device) # (B, 1, 64, 64)
            ab_batch = ab_batch.to(device) # (B, 2, 64, 64)

            # L: [0, 1], AB: [-1, 1]
            # L and AB should be normalized to [0, 1] for the UNet
            # Normalize AB to [0, 1] for MSELoss
            ab_batch = (ab_batch + 1) / 2.0
            
            optimizer.zero_grad()
            
            # Convert l_batch to (B, 3, 64, 64) befor passing to UNet
            l_batch = l_batch.repeat(1, 3, 1, 1)  # (B, 3, 64, 64)
            color_output = model(l_batch)
            
            # loss_color = loss_mse(color_output, ab_batch)
            if loss_type == "custom":
                loss_color = loss_fn(color_output, ab_batch, P_k, sigma_k)
            else:
                loss_color = loss_fn(color_output, ab_batch)
            
            total_loss = loss_color

            total_loss.backward()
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
            log_file_name = f"unet_log_{data_type}_{batch_size}_{lr}.csv"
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
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'loss': avg_train_loss
            }, f"unet_{data_type}_{batch_size}_{lr}_{epoch+1}.pth")

            print(f"Model checkpoint saved for epoch {epoch+1}.")
    print("Finished Training.")

if __name__ == "__main__":
    # Take the arguments and run
    # example run: python unet-cnn/train.py --epochs 10 --batch-size 64 --lr 0.01 --device cuda --checkpoint_freq 1 --log_file True --data_type church
    parser = argparse.ArgumentParser(description="UNet colorization training")
    parser.add_argument("--epochs", "-e", type=int, default=10, help="number of epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=64, help="training batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="checkpoint file to resume from")
    parser.add_argument("--checkpoint_freq", type=int, default=1, help="save checkpoint every N epochs")
    parser.add_argument("--log_file", type=bool, default=False, help="whether to log training progress")
    parser.add_argument("--data_type", type=str, default="church", help="type of dataset to use (church or face)")
    parser.add_argument("--loss_type", type=str, default="custom", help="type of loss function to use (custom, mse, mae)")
    parser.add_argument("--model_size", type=str, default="low", help="size of the UNet model to use (low or high)")
    args = parser.parse_args()

    # Expose parsed args to the rest of the module (run can be updated to use them)
    run.cli_args = args

    print(f"Starting with args: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, device={args.device} ,data_type={args.data_type} , loss_type={args.loss_type}, model_size={args.model_size}")
    run(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint=args.checkpoint,
        checkpoint_freq=args.checkpoint_freq,
        log_file=args.log_file,
        data_type=args.data_type,
        loss_type=args.loss_type,
        model_size=args.model_size
    )