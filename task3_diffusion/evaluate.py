"""Task 3: Evaluate diffusion on test set. Side-by-side reconstruction + metrics."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import h5py
import gc
import matplotlib.pyplot as plt
from task1_autoencoder.model import LitAutoencoder
from task1_autoencoder.dataset import _load_and_transform
from task3_diffusion.model import LitDiffusion
from config import HDF5_FILE, SEED, VAL_SPLIT, PREPROCESSING, ZSCORE_MEANS, ZSCORE_STDS, ZERO_SUPPRESSION_THRESHOLD, OUTLIER_CLIP_SIGMA

AE_CHECKPOINT = "checkpoints/autoencoder_experiment_6/32-0.0000.ckpt"
DIFF_CHECKPOINT = "checkpoints/diffusion_experiment_8/74-0.000037.ckpt"
LATENT_STATS = "checkpoints/diffusion_experiment_8/latent_stats.pt"
OUTPUT_DIR = "output"
ENCODE_BATCH = 256

class CfgProxy:
    hdf5_file = HDF5_FILE
    preprocessing = PREPROCESSING
    zscore_means = ZSCORE_MEANS
    zscore_stds = ZSCORE_STDS
    zero_suppression_threshold = ZERO_SUPPRESSION_THRESHOLD
    outlier_clip_sigma = OUTLIER_CLIP_SIGMA
    seed = SEED

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cfg = CfgProxy()

    # Same split as training
    with h5py.File(HDF5_FILE, 'r') as f:
        total = len(f['y'])
    rng = np.random.RandomState(SEED)
    all_indices = np.arange(total)
    rng.shuffle(all_indices)
    val_size = int(total * VAL_SPLIT)
    test_indices = np.sort(all_indices[val_size:2 * val_size])
    print(f"Test set: {len(test_indices)} events")

    # Load autoencoder
    print("Loading autoencoder...")
    ae = LitAutoencoder.load_from_checkpoint(AE_CHECKPOINT)
    ae.eval()
    ae.freeze()
    encoder = ae.encoder
    decoder = ae.decoder
    ae_device = next(encoder.parameters()).device

    # Load diffusion model
    print("Loading diffusion model...")
    diff_model = LitDiffusion.load_from_checkpoint(DIFF_CHECKPOINT)
    diff_model.eval()
    diff_device = next(diff_model.parameters()).device

    # Load latent stats
    stats = torch.load(LATENT_STATS, weights_only=True)
    latent_mean = stats['mean']
    latent_std = stats['std']

    # Load test images
    print("Loading test images...")
    test_images, _ = _load_and_transform(HDF5_FILE, test_indices, cfg)

    # Encode test images in batches
    print("Encoding to latent space...")
    z_chunks = []
    with torch.no_grad():
        for i in range(0, len(test_images), ENCODE_BATCH):
            batch = test_images[i:i+ENCODE_BATCH].to(ae_device)
            z_chunks.append(encoder(batch).cpu())
    z_raw = torch.cat(z_chunks, dim=0)
    del z_chunks

    # AE-only reconstruction
    print("AE-only reconstruction...")
    ae_recon_chunks = []
    with torch.no_grad():
        for i in range(0, len(z_raw), ENCODE_BATCH):
            ae_recon_chunks.append(decoder(z_raw[i:i+ENCODE_BATCH].to(ae_device)).cpu())
    x_ae = torch.cat(ae_recon_chunks, dim=0)
    del ae_recon_chunks

    # Normalize latents
    z_norm = (z_raw - latent_mean) / latent_std

    # Fixed noise for deterministic evaluation
    eval_noise = torch.randn_like(z_norm)

    # Diffusion reconstruction at multiple t values
    orig_crop = test_images[:, :, :125, :125]
    ae_crop = x_ae[:, :, :125, :125]
    mse_ae = torch.nn.functional.mse_loss(ae_crop, orig_crop).item()

    print(f"\nTest set results (125x125):")
    print(f"  AE-only MSE: {mse_ae:.6f}")

    def eps_to_z0(model, z_t, t):
        eps_pred = model.model(z_t, t)
        alpha_bar_t = model.alphas_cumprod[t].unsqueeze(1)
        return (z_t - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)

    def decode_batched(z):
        chunks = []
        for i in range(0, len(z), ENCODE_BATCH):
            chunks.append(decoder(z[i:i+ENCODE_BATCH].to(ae_device)).cpu())
        return torch.cat(chunks, dim=0)

    best_method = None
    best_ratio_200 = float('inf')

    with torch.no_grad():
        for method in ["direct_z0", "ddim"]:
            print(f"\n  Method: {method}")
            for t_noise in [50, 200, 500]:
                t = torch.full((z_norm.shape[0],), t_noise - 1, device=diff_device, dtype=torch.long)
                z_t, _ = diff_model.forward_diffuse(
                    z_norm.to(diff_device), t, noise=eval_noise.to(diff_device)
                )

                if method == "direct_z0":
                    z0_hat_norm = eps_to_z0(diff_model, z_t, t).cpu()
                elif method == "ddim":
                    for step in reversed(range(t_noise)):
                        t_batch = torch.full((z_t.shape[0],), step, device=diff_device, dtype=torch.long)
                        z_t = diff_model.ddim_reverse_step(z_t, t_batch)
                    z0_hat_norm = z_t.cpu()

                z0_hat = z0_hat_norm * latent_std + latent_mean
                x_diff = decode_batched(z0_hat)
                diff_crop = x_diff[:, :, :125, :125]
                mse_diff = torch.nn.functional.mse_loss(diff_crop, orig_crop).item()
                ratio = mse_diff / max(mse_ae, 1e-10)
                print(f"    t={t_noise:3d}: MSE={mse_diff:.6f}, ratio={ratio:.3f}x")

                if t_noise == 200 and ratio < best_ratio_200:
                    best_ratio_200 = ratio
                    best_method = method

    print(f"\n  Best method at t=200: {best_method} (ratio={best_ratio_200:.3f}x)")

    # Side-by-side reconstruction plots (all 3 channels)
    print("\nSaving reconstruction plots...")
    n_show = 4
    channel_names = ['ECAL', 'HCAL', 'Tracks']

    with torch.no_grad():
        # Use best method for plots
        viz_noise = torch.randn(n_show, z_norm.shape[1])
        t_viz = torch.full((n_show,), 199, device=diff_device, dtype=torch.long)
        z_t_viz, _ = diff_model.forward_diffuse(
            z_norm[:n_show].to(diff_device), t_viz, noise=viz_noise.to(diff_device)
        )

        if best_method == "direct_z0":
            z0_hat_norm = eps_to_z0(diff_model, z_t_viz, t_viz).cpu()
        else:
            z_t_loop = z_t_viz
            for step in reversed(range(200)):
                t_batch = torch.full((n_show,), step, device=diff_device, dtype=torch.long)
                z_t_loop = diff_model.ddim_reverse_step(z_t_loop, t_batch)
            z0_hat_norm = z_t_loop.cpu()

        z0_hat = z0_hat_norm * latent_std + latent_mean
        x_ae_show = decoder(z_raw[:n_show].to(ae_device)).cpu()
        x_diff_show = decoder(z0_hat.to(ae_device)).cpu()

    for ch, ch_name in enumerate(channel_names):
        fig, axes = plt.subplots(n_show, 4, figsize=(16, 4 * n_show))
        fig.suptitle(f'{ch_name} — Test Set Diffusion Reconstruction (t=200)', fontsize=14, fontweight='bold')

        for i in range(n_show):
            orig = test_images[i, ch, :125, :125].numpy()
            ae_recon = x_ae_show[i, ch, :125, :125].numpy()
            diff_recon = x_diff_show[i, ch, :125, :125].numpy()
            diff_img = np.abs(orig - diff_recon)
            vmax = max(orig.max(), ae_recon.max(), diff_recon.max(), 1e-8)

            axes[i, 0].imshow(orig, vmin=0, vmax=vmax, cmap='hot')
            axes[i, 0].set_title("Original" if i == 0 else "")
            axes[i, 0].axis('off')

            axes[i, 1].imshow(ae_recon, vmin=0, vmax=vmax, cmap='hot')
            axes[i, 1].set_title("AE Only" if i == 0 else "")
            axes[i, 1].axis('off')

            axes[i, 2].imshow(diff_recon, vmin=0, vmax=vmax, cmap='hot')
            axes[i, 2].set_title(f"Diffusion {best_method}" if i == 0 else "")
            axes[i, 2].axis('off')

            axes[i, 3].imshow(diff_img, vmin=0, cmap='hot')
            axes[i, 3].set_title("|Orig - Diff|" if i == 0 else "")
            axes[i, 3].axis('off')

        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"task3_reconstruction_{ch_name.lower()}.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    print("\nDone.")
