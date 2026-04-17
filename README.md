# Comparative Analysis of Generative Models for Image Colorization

## 📌 Overview

This project explores deep learning approaches for automatic image colorization—the task of assigning plausible color channels ($ab$) to a grayscale input ($L$). This problem is inherently ill-posed and ambiguous, as a single grayscale image can correspond to multiple valid colorizations.

We implement and compare three distinct generative models to evaluate their reconstruction quality, realism, and ability to model diversity:

1.  **UNet-based CNN** (Deterministic Baseline)
2.  **Variational Autoencoder with Mixture Density Network (VAE-MDN)** (Probabilistic / Proposed Method)
3.  **Deep Convolutional GAN (DCGAN)** (Adversarial)

Experiments were conducted on the **LSUN Church** (geometric/structural) and **CelebFaces** (organic/skin-tone) datasets.

---

## 🏗️ Model Architectures

### 1. UNet-based CNN
* **Type:** Deterministic Autoencoder.
* **Architecture:** A "U"-shaped encoder-decoder network.
    * **Encoder:** Compresses the image into a lower-dimensional feature representation.
    * **Decoder:** Upsamples features back to the original resolution.
    * **Skip Connections:** Directly connect corresponding layers in the encoder and decoder. This allows high-frequency details (edges, textures) to bypass the bottleneck, preventing the output from becoming blurry.
* **Loss Function:** Mean Squared Error (MSE) or Mean Absolute Error (MAE).
* **Limitation:** Because it minimizes pixel-wise error, the model tends to predict the statistical "average" of all possible colors. This results in the **"Gray Bias"** or sepia effect, where outputs are desaturated.

<p align="center">
<img src="assets/Unet_Architecture.png" alt="Diagram" width="550"/>
</p>

### 2. Conditional DCGAN
* **Type:** Adversarial.
* **Generator:** A UNet architecture that generates color images from grayscale inputs.
* **Discriminator:** A patch-based classifier that attempts to distinguish between real photos and the generator's fake outputs.
* **Loss Function:** A combination of **Non-Saturating Adversarial Loss** (to enforce realism) and **L1 Regularization** (to ensure structural fidelity).
* **Behavior:** The adversarial loss successfully breaks the gray bias by forcing the generator to produce vibrant colors to fool the discriminator. However, it is prone to training instability and artifacts.

<p align="center">
<img src="assets/DCGAN_Architecture.png" alt="Diagram" width="550"/>
</p>

### 3. Variational Autoencoder + Mixture Density Network
* **Type:** Probabilistic / Generative.
* **Approach:** We decouple color generation into two stages to solve the "one-to-many" mapping problem.
    1.  **VAE (Color Embedding):** We first learn a low-dimensional latent space ($z$) for color fields. To ensure vividness, we train the VAE decoder with a composite loss:
        * **Mahalanobis Loss:** Normalizes error by color covariance, treating rare and common colors equally.
        * **Histogram Loss:** Reweights loss based on color rarity.
        * **Gradient Loss:** Enforces edge sharpness.
    2.  **MDN (Conditional Modeling):** A Mixture Density Network predicts the parameters ($\pi, \mu, \sigma$) of a Gaussian Mixture Model (GMM) given the grayscale input.
* **Advantage:** By sampling from the predicted GMM, this model can generate **diverse, valid colorizations** for a single input (e.g., changing the time of day or clothing color) while maintaining high perceptual quality.

<p align="center">
<img src="assets/VAE_MDN_Architecture.png" alt="Diagram" width="550"/>
</p>

<p align="center">
<img src="code/images/church_mdn1.png" alt="Diagram" width="550"/>
<img src="code/images/church_mdn2.png" alt="Diagram" width="550"/>
<img src="code/images/face_mdn1.png" alt="Diagram" width="550"/>
<img src="code/images/face_mdn2.png" alt="Diagram" width="550"/>
<p><em>Colorizations from the 8 predicted latent vectors, with their corresponding mixture weights.</em></p>
</p>


---

## 📊 Results
*We evaluated all models using standard reconstruction metrics (L1, L2) and perceptual metrics (LPIPS, SSIM, PSNR).
Lower values are better for L1/L2/LPIPS. Higher values are better for PSNR/SSIM.*

### Quantitative Comparison

<div align="center">
<h3>Performance Comparison Across Architectures</h3>
<table>
    <thead>
        <tr>
            <th>Method</th>
            <th>Params</th>
            <th>L1 ↓</th>
            <th>L2 ↓</th>
            <th>PSNR ↑</th>
            <th>SSIM ↑</th>
            <th>LPIPS ↓</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td colspan="7"><strong>LSUN Church Dataset</strong></td>
        </tr>
        <tr>
            <td>UNet (Baseline)</td>
            <td>29M</td>
            <td>0.00197</td>
            <td>0.00102</td>
            <td>0.0230</td>
            <td>-0.0001</td>
            <td>0.00075</td>
        </tr>
        <tr>
            <td>DCGAN</td>
            <td>32M</td>
            <td>0.00031</td>
            <td>0.00005</td>
            <td>0.0747</td>
            <td>0.0007</td>
            <td>0.00034</td>
        </tr>
        <tr>
            <td><strong>VAE-MDN (Ours)</strong></td>
            <td><strong>158M</strong></td>
            <td><strong>0.00019</strong></td>
            <td><strong>0.00002</strong></td>
            <td><strong>0.0892</strong></td>
            <td><strong>0.0014</strong></td>
            <td><strong>0.00013</strong></td>
        </tr>
        <tr>
            <td colspan="7"><strong>LFW Face Dataset</strong></td>
        </tr>
        <tr>
            <td>UNet (Baseline)</td>
            <td>29M</td>
            <td>0.00180</td>
            <td>0.00086</td>
            <td>0.0258</td>
            <td>0.0008</td>
            <td>0.00065</td>
        </tr>
        <tr>
            <td>UNet (Large)</td>
            <td>172M</td>
            <td>0.00178</td>
            <td>0.00084</td>
            <td>0.0262</td>
            <td>0.0008</td>
            <td>0.00065</td>
        </tr>
        <tr>
            <td>DCGAN</td>
            <td>32M</td>
            <td>0.00025</td>
            <td>0.00004</td>
            <td>0.0791</td>
            <td>0.0017</td>
            <td>0.00023</td>
        </tr>
        <tr>
            <td><strong>VAE-MDN (Ours)</strong></td>
            <td><strong>158M</strong></td>
            <td><strong>0.00020</strong></td>
            <td><strong>0.00002</strong></td>
            <td><strong>0.0865</strong></td>
            <td><strong>0.0022</strong></td>
            <td><strong>0.00014</strong></td>
        </tr>
    </tbody>
</table>

<h3>Performance Comparison Across Loss Functions (Ablation)</h3>
<table>
    <thead>
        <tr>
            <th>Method</th>
            <th>L1 ↓</th>
            <th>L2 ↓</th>
            <th>PSNR ↑</th>
            <th>SSIM ↑</th>
            <th>LPIPS ↓</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td colspan="6"><strong>LSUN Church Dataset</strong></td>
        </tr>
        <tr>
            <td>UNet (MSE Loss)</td>
            <td>0.001974</td>
            <td>0.001024</td>
            <td>0.0230</td>
            <td>-0.0001</td>
            <td>0.000754</td>
        </tr>
        <tr>
            <td>UNet (MAE Loss)</td>
            <td>0.001961</td>
            <td><strong>0.001009</strong></td>
            <td><strong>0.0232</strong></td>
            <td>-0.0001</td>
            <td><strong>0.000749</strong></td>
        </tr>
        <tr>
            <td>UNet (Custom Loss)</td>
            <td><strong>0.001953</strong></td>
            <td>0.001013</td>
            <td>0.0232</td>
            <td>-0.0001</td>
            <td>0.000817</td>
        </tr>
        <tr>
            <td colspan="6"><strong>LFW Face Dataset</strong></td>
        </tr>
        <tr>
            <td>UNet (MSE Loss)</td>
            <td>0.001802</td>
            <td>0.000855</td>
            <td>0.0258</td>
            <td>0.0008</td>
            <td>0.000653</td>
        </tr>
        <tr>
            <td>UNet (MAE Loss)</td>
            <td><strong>0.001777</strong></td>
            <td><strong>0.000832</strong></td>
            <td><strong>0.0263</strong></td>
            <td>0.0008</td>
            <td><strong>0.000654</strong></td>
        </tr>
        <tr>
            <td>UNet (Custom Loss)</td>
            <td>0.001778</td>
            <td>0.000833</td>
            <td>0.0262</td>
            <td><strong>0.0008</strong></td>
            <td>0.000660</td>
        </tr>
    </tbody>
</table>
</div>


<div align="center">
  <h3>Visual Comparison</h3>
  <!-- Replace 'assets/results_grid.png' with your actual filename -->
  <img src="code/images/comparison_church_34.png" alt="Visual Comparison of Colorization Results" width="600"/>
  <img src="code/images/comparison_church_37.png" alt="Visual Comparison of Colorization Results" width="600"/>
  <img src="code/images/comparison_face_25.png" alt="Visual Comparison of Colorization Results" width="600"/>
  <img src="code/images/comparison_face_37.png" alt="Visual Comparison of Colorization Results" width="600"/>
  <p><em>Comparison of generated samples. From left to right: Grayscale Input, Ground Truth, UNet, DCGAN, VAE-MDN.</em></p>
</div>

### Key Findings
1.  **Architecture > Model Size:** We trained a "UNet Large" with ~172M parameters (comparable to VAE-MDN). It failed to improve LPIPS significantly compared to the baseline, proving that simply adding parameters does not solve the ambiguity problem.
2.  **Loss Function Limitations:** An ablation study showed that applying complex losses (Mahalanobis/Histogram) to a deterministic UNet did not yield vivid results. A probabilistic latent space is required to effectively utilize these losses.
3.  **Superiority of VAE-MDN:** The probabilistic method consistently achieved the best performance on structural accuracy and perceptual realism.

---

## 📂 Project Structure

```text
code/
├── unet-cnn/       # PyTorch implementation of the baseline UNet
├── dcgan/          # Implementation of the Conditional DCGAN (Generator + Discriminator)
├── vae/            # Implementation of VAE + Mixture Density Network
├── data/           # Scripts for loading Kaggle datasets (LSUN, CelebA) / DataLoader Wrapper
└── notebooks/      # Jupyter notebooks for training and evaluation
    └── experiment.ipynb