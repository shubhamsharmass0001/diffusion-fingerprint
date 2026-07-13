# Diffusion Fingerprint Reconstruction

## � Overview

Built a forensic AI fingerprint pipeline from scratch.

Most fingerprints found at crime scenes are too damaged for current systems to use. I built a two-stage AI that fixes that.

**Stage 1 — Conditional DDPM** reconstructs damaged fingerprints. Given a smudged, partial, or noisy input, the model generates multiple plausible ridge completions conditioned on the visible evidence. SSIM 0.64 on severely degraded 96×96 prints after 100 epochs.

**Stage 2 — EfficientNet-B0 + ArcFace embedding** matches reconstructions against a 5400-print database and returns ranked suspects with probability scores, GradCAM heatmaps, and a full PDF forensic report.

Built entirely on free Colab T4 GPUs. Code + notebooks on GitHub.

Limitations acknowledged: 96×96 resolution and 10 images/subject cap the matching accuracy. Future work: higher resolution, perceptual loss, and larger datasets.

---

## �📝 What We Tried to Make

In this project, we aimed to reconstruct degraded or noisy fingerprint images using a **Conditional Denoising Diffusion Probabilistic Model (DDPM)** with a U-Net architecture. Fingerprint recognition systems often fail or drop in accuracy when sensor data is corrupted, noisy, or partial. The goal here was to condition a diffusion process on the degraded images so that it could "hallucinate" or intelligently restore the original fingerprint ridges and structures.

We trained the model for 100 epochs, operating on 96x96 resolution images with 1000 diffusion timesteps.

## 📊 Honest Evaluation & Results

To be completely honest, the results are a mixed bag. The model definitely learned the underlying manifold of fingerprint patterns, but it is not perfectly consistent.

Here is our objective performance summary across our evaluation samples:

- **SSIM (Structural Similarity Index):** ~0.641 (Mean) ± 0.275 (Std)
- **PSNR (Peak Signal-to-Noise Ratio):** ~18.20 dB
- **FID (Fréchet Inception Distance):** 65.95

### What worked:

- For some samples, the model works incredibly well, achieving SSIM scores above 0.90. It successfully denoises the images and reconstructs clear macroscopic and microscopic ridge line features.
- The training process was stable, with the final loss confidently converging to `~0.044`.

### What didn't work so well:

- There is a high variance in the reconstructions. While some images are perfectly clear, others fail catastrophically (SSIM dropping to ~0.15).
- In cases where the initial degradation is too severe, the diffusion model tends to generate realistic-looking _but incorrect_ fingerprint minutiae. It invents ridges that weren't originally there, which is a big problem for security-critical biometric applications.

---

## 🖼️ Visualizations

We have documented the reconstruction performance extensively. Below are the key takeaways from the `results` folder.

### 1. Project Summary & Metrics

An overall glance at how the test-set evaluation performed, mapping standard structure and noise limits.
![Summary Card](results/figures/summary_card.png)

### 2. General Reconstruction Gallery

A look at the degraded inputs (conditioned) vs the generated reconstructed versions and the ground truth.
![Reconstruction Gallery](results/figures/reconstruction_gallery.png)

### 3. The Good, The Bad, and The Average

To stay honest about the results, here is a comparison of our best, median, and worst reconstructed samples. The worst instances show where the conditional diffusion process entirely lost the structural context.
![Best, Worst, Median](results/figures/best_worst_median.png)

### 4. Reverse Diffusion Process

A step-by-step visualization of how the Unet refines the noisy latents into the final fingerprint image across the denoising timesteps.
![Reverse Diffusion](results/figures/reverse_diffusion_process.png)

### 5. Training Loss

The loss curve demonstrates that while the UNet effectively learned to estimate the noise (MSE loss decreases nicely), this pixel-level noise prediction does not mathematically guarantee structural accuracy (like SSIM) against heavy degradations.
![Training Loss Curve](results/figures/training_loss_curve.png)

---

## 📁 Repository Structure

- `diffusion_fingerprint_reconstruction.ipynb`: Primary notebook handling the model definition, training loop, and initial inference.
- `stage_2.ipynb`: Secondary experiments and evaluation tracking.
- `results/`: Contains generated metric reports (JSON, CSV), raw evaluation reconstructions (`results/reconstructions/`), and visual analysis charts (`results/figures/`).

## 🚀 Future Improvements

To improve reliability, future efforts should:

1. Use a **perceptual loss** or identity-preserving loss alongside standard MSE to force the model to respect the ground-truth minutiae properties, instead of just making it look "like a fingerprint".
2. Explore ControlNet or stronger cross-attention conditioning mechanisms to prevent hallucinated ridges.
3. Train on a larger and more varied dataset of degradations.
