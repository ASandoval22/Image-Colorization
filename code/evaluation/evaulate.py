
import warnings
import numpy as np
import torch
import torchmetrics
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torch.utils.data import DataLoader
import os
import sys
import argparse
from tqdm import tqdm

# Ensure we can import from parent directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.church_dataset import ChurchDataset
from data.face_dataset import FaceDataset
from unet.model_high import UNetHighCapacity
from unet.model import UNet
from vae.vae_model import Encoder, Decoder, VAEModel
from vae.mdn_model import MDNModel
from dcgan.model import Generator64
from skimage import color

# Computes the L1 loss and L2 loss for test datasets, both church and face, on the MDN, UNet, DCGAN models.
# Computes Weigthed pixel loss
def evaluate_models(unet_model_path=None, unet_high_model_path=None, mdn_model_path=None, vae_model_path=None, dcgan_model_path=None , device="cuda", data_type="both"):
    # Load datasets
    # no testing dataset for church in the original repo, so using part of training data as test
    dataset_loader = None
    num_samples = 0
    if data_type == "church":
        church_dataset = ChurchDataset(
            l_path='dataset/church_outdoor_train_l.dat',
            ab_path='dataset/church_outdoor_train_ab.dat',
            shape_l=(15000, 64, 64, 1),
            shape_ab=(15000, 64, 64, 2)
        )
        dataset_loader = DataLoader(church_dataset, batch_size=256, shuffle=False)
        num_samples = 15000
    elif data_type == "face":
        face_dataset = FaceDataset(
            'dataset/face-dataset-testing.npz'
        )
        dataset_loader = DataLoader(face_dataset, batch_size=256, shuffle=False)
        num_samples = len(face_dataset)

    # Load models
    unet = UNet()
    unet_high = UNetHighCapacity()
    mdn_model = MDNModel()
    vae_encoder = Encoder()
    vae_decoder = Decoder()
    vae_model = VAEModel(vae_encoder, vae_decoder)
    dcgan_generator = Generator64()

    if unet_model_path and os.path.exists(unet_model_path):
        unet.load_state_dict(torch.load(unet_model_path, map_location=device)['model_state'])
        unet.to(device)
        unet.eval()
    else:
        print(f"UNet model path invalid: {unet_model_path}")

    if mdn_model_path and os.path.exists(mdn_model_path):
        mdn_model.load_state_dict(torch.load(mdn_model_path, map_location=device)['model_state'])
        mdn_model.to(device)
        mdn_model.eval()
    else:
        print(f"MDN model path invalid: {mdn_model_path}")

    if vae_model_path and os.path.exists(vae_model_path):
        vae_model.load_state_dict(torch.load(vae_model_path, map_location=device)['model_state'])
        vae_model.to(device)
        vae_model.eval()
    else:
        print(f"VAE model path invalid: {vae_model_path}")

    if dcgan_model_path and os.path.exists(dcgan_model_path):
        dcgan_generator.load_state_dict(torch.load(dcgan_model_path, map_location=device)['generator_state'])
        dcgan_generator.to(device)
        dcgan_generator.eval()
    else:
        print(f"DCGAN model path invalid: {dcgan_model_path}")

    if unet_high_model_path and os.path.exists(unet_high_model_path):
        unet_high.load_state_dict(torch.load(unet_high_model_path, map_location=device)['model_state'])
        unet_high.to(device)
        unet_high.eval()
    else:
        print(f"UNetHighCapacity model path invalid: {unet_high_model_path}")

    metrics_acc = {
        'unet': {'l1': 0, 'l2': 0, 'psnr': 0, 'ssim': 0, 'lpips': 0},
        'unet_high': {'l1': 0, 'l2': 0, 'psnr': 0, 'ssim': 0, 'lpips': 0},
        'vae':  {'l1': 0, 'l2': 0, 'psnr': 0, 'ssim': 0, 'lpips': 0},
        'dcgan':{'l1': 0, 'l2': 0, 'psnr': 0, 'ssim': 0, 'lpips': 0}
    }

    # -- Loss Functions and Metrics --
    criterion_l1 = torch.nn.L1Loss()
    criterion_l2 = torch.nn.MSELoss()
    psnr_metric = torchmetrics.PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = torchmetrics.StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(device)

    print(f"Evaluating on {num_samples} samples.")
    with torch.no_grad():
        for L_batch, ab_batch_gt in tqdm(dataset_loader):
            L_batch = L_batch.to(device)
            ab_batch_gt = ab_batch_gt.to(device)

            # --- Helper to calculate all metrics for a specific model output ---
            def calc_metrics(ab_pred, target, L_input, accumulator):
                # Standard Metrics
                accumulator['l1'] += criterion_l1(ab_pred, target).item()
                accumulator['l2'] += criterion_l2(ab_pred, target).item()
                accumulator['psnr'] += psnr_metric(ab_pred, target).item()
                accumulator['ssim'] += ssim_metric(ab_pred, target).item()
                # LPIPS Calculation
                pred_concat = torch.cat([L_input * 2.0 - 1.0, ab_pred], dim=1)
                target_concat = torch.cat([L_input * 2.0 - 1.0, target], dim=1)
                accumulator['lpips'] += lpips_metric(pred_concat, target_concat).item()

            # UNet Evaluation
            if unet_model_path and os.path.exists(unet_model_path):
                L_batch_repeat = L_batch.repeat(1, 3, 1, 1)
                ab_pred_unet = unet(L_batch_repeat)
                calc_metrics(ab_pred_unet, ab_batch_gt, L_batch, metrics_acc['unet'])

            # VAE Evaluation
            if vae_model_path and os.path.exists(vae_model_path):
                means, weights = mdn_model(L_batch)
                top_component = torch.argmax(weights, dim=1)
                z_sampled = means[range(L_batch.size(0)), top_component, :]
                ab_pred_vae = vae_model.decoder(z_sampled)
                calc_metrics(ab_pred_vae, ab_batch_gt, L_batch, metrics_acc['vae'])

            # DCGAN Evaluation
            if dcgan_model_path and os.path.exists(dcgan_model_path):
                ab_pred_dcgan = dcgan_generator(L_batch)
                calc_metrics(ab_pred_dcgan, ab_batch_gt, L_batch, metrics_acc['dcgan'])
            
            # UNetHighCapacity Evaluation
            if unet_high_model_path and os.path.exists(unet_high_model_path):
                L_batch_repeat = L_batch.repeat(1, 3, 1, 1)
                ab_pred_unet_high = unet_high(L_batch_repeat)
                calc_metrics(ab_pred_unet_high, ab_batch_gt, L_batch, metrics_acc['unet_high'])

    # --- Print Results ---
    def print_and_save(model_name, acc, path, file_name):
        if path and os.path.exists(path):
            results = {k: v / num_samples for k, v in acc.items()}
            print(f"{model_name} Evaluation Results: {results}")
            with open(file_name, 'w') as f:
                f.write("Metric,Value\n")
                for key, value in results.items():
                    f.write(f"{key},{value}\n")

    print_and_save("UNet", metrics_acc['unet'], unet_model_path, f"evaluation_results/unet_evaluation_{data_type}_2.csv")
    print_and_save("VAE", metrics_acc['vae'], vae_model_path, f"evaluation_results/vae_evaluation_{data_type}_2.csv")
    print_and_save("DCGAN", metrics_acc['dcgan'], dcgan_model_path, f"evaluation_results/dcgan_evaluation_{data_type}_2.csv")
    print_and_save("UNetHighCapacity", metrics_acc['unet_high'], unet_high_model_path, f"evaluation_results/unet_high_evaluation_{data_type}_2.csv")
    print("Evaluation complete.")
    
    # DCGAN results writing would go here once available
    print("Evaluation complete.")


if __name__ == "__main__":
    # example usage:
    # !python3 evaluation/evaulate.py --u_path models/church_unet_64_0.01.pth --m_path models/church_mdn_64_0.001.pth --v_path models/church_vae_color_64_0.001_0.03_0.5_0.001.pth --d_path models/church_dcgan_64_0.0002.pth --data_type church --device cuda
    # !python3 evaluation/evaulate.py --u_path models/face_unet_64_0.01.pth --m_path models/face_mdn_64_0.001.pth --v_path models/face_vae_color_64_0.001_0.04_0.8_0.001.pth  --d_path models/face_dcgan_64_0.0002.pth --data_type face --device cuda
    # !python3 evaluation/evaulate.py --u_high_path models/face_unet_64_0.01_high.pth --data_type face --device cuda
    parser = argparse.ArgumentParser(description='Evaluate models on test datasets')
    parser.add_argument('--u_path', type=str, default=None, help='Path to the UNet model file')
    parser.add_argument('--u_high_path', type=str, default=None, help='Path to the UNetHighCapacity model file')
    parser.add_argument('--m_path', type=str, default=None, help='Path to the MDN model file')
    parser.add_argument('--v_path', type=str, default=None, help='Path to the VAE model file')
    parser.add_argument('--d_path', type=str, default=None, help='Path to the DCGAN model file (optional)')
    parser.add_argument('--data_type', type=str, default='church', help='Dataset type to evaluate on: church or face')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for evaluation')
    args = parser.parse_args()

    # Call evaluation function
    evaluate_models(unet_model_path=args.u_path,
                    mdn_model_path=args.m_path,
                    vae_model_path=args.v_path,
                    dcgan_model_path=args.d_path,
                    data_type=args.data_type,
                    unet_high_model_path=args.u_high_path,
                    device=args.device)

# Number of Parameters in each model
# UNet Model Parameters:            28,796,878
# UNetHighCapacity Parameters:      171,644,398
# MDN Model Parameters:             125,487,976 (117,852,712 trainable)
# VAE Model Parameters:             32,397,314
# DCGAN Discriminator Parameters:   2,765,633
# DCGAN Generator Parameters:       29,239,938