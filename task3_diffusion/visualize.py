"""
Regenerate diffusion reconstruction plots from a saved checkpoint.
No retraining needed.

Usage: python -m task3_diffusion.visualize
"""

import os
import sys
import numpy as np
import torch
import h5py
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import HDF5_FILE, SEED, VAL_SPLIT
from task1_autoencoder.model import LitAutoencoder
from task1_autoencoder.dataset import _load_and_transform
from task3_diffusion.model import LitDiffusion

# ================================================================
# Config
# ================================================================
AE_CHECKPOINT = "checkpoints/autoencoder/32-0.0000.ckpt"
DIFF_CHECKPOINT = "checkpoints/diffusion/best.ckpt"
LATENT_STATS = "checkpoints/diffusion/latent_stats.pt"
ENCODE_BATCH = 256
N_SHOW = 4
T_NOISE = 200
BEST_METHOD = "direct_z0"

if __name__ == "__main__":
    torch.manual_seed(SEED)

    # Load autoencoder
    print("Loading autoencoder...")
    autoencoder = LitAutoencoder.load_from_checkpoint(AE_CHECKPOINT)
    autoencoder.eval()
    autoencoder.freeze()
    encoder = autoencoder.encoder
    decoder = autoencoder.decoder
    ae_device = next(encoder.parameters()).device

    # Load diffusion model
    print("Loading diffusion model...")
    diff_model = LitDiffusion.load_from_checkpoint(DIFF_CHECKPOINT)
    diff_model.eval()
    diff_device = next(diff_model.parameters()).device

    # Load latent normalization stats
    stats = torch.load(LATENT_STATS, weights_only=True)
    latent_mean = stats["mean"]
    latent_std = stats["std"]

    # Load val images (same split as training)
    with h5py.File(HDF5_FILE, "r") as f:
        total = len(f["y"])
    rng = np.random.RandomState(SEED)
    all_indices = np.arange(total)
    rng.shuffle(all_indices)
    val_size = int(total * VAL_SPLIT)
    val_indices = np.sort(all_indices[:val_size])

    print(f"Loading {N_SHOW} val images...")
    val_images, _ = _load_and_transform(HDF5_FILE, val_indices[:N_SHOW])

    # Encode, normalize, reconstruct
    with torch.no_grad():
        z_raw = encoder(val_images.to(ae_device)).cpu()
        z_norm = (z_raw - latent_mean) / latent_std

        viz_noise = torch.randn_like(z_norm)
        t_viz = torch.full((N_SHOW,), T_NOISE - 1, device=diff_device, dtype=torch.long)
        z_t, _ = diff_model.forward_diffuse(
            z_norm.to(diff_device), t_viz, noise=viz_noise.to(diff_device)
        )

        if BEST_METHOD == "direct_z0":
            z_0_hat_norm = diff_model.eps_to_z0(z_t, t_viz).cpu()
        else:  # ddim
            z_t_loop = z_t
            for step in reversed(range(T_NOISE)):
                t_batch = torch.full((N_SHOW,), step, device=diff_device, dtype=torch.long)
                z_t_loop = diff_model.ddim_reverse_step(z_t_loop, t_batch)
            z_0_hat_norm = z_t_loop.cpu()

        z_0_hat = z_0_hat_norm * latent_std + latent_mean
        x_ae = decoder(z_raw.to(ae_device)).cpu()
        x_diff = decoder(z_0_hat.to(ae_device)).cpu()

    # Plot all 3 channels
    channel_names = ["ECAL", "HCAL", "Tracks"]
    os.makedirs("output", exist_ok=True)

    for ch, ch_name in enumerate(channel_names):
        fig, axes = plt.subplots(N_SHOW, 4, figsize=(16, 4 * N_SHOW))
        fig.suptitle(f"{ch_name} channel", fontsize=14, fontweight="bold")

        for i in range(N_SHOW):
            orig = val_images[i, ch, :125, :125].numpy()
            ae_recon = x_ae[i, ch, :125, :125].numpy()
            diff_recon = x_diff[i, ch, :125, :125].numpy()
            diff_img = np.abs(orig - diff_recon)

            vmax = max(orig.max(), ae_recon.max(), diff_recon.max(), 1e-8)

            axes[i, 0].imshow(orig, vmin=0, vmax=vmax, cmap="hot")
            axes[i, 0].set_title("Original" if i == 0 else "")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(ae_recon, vmin=0, vmax=vmax, cmap="hot")
            axes[i, 1].set_title("AE Only" if i == 0 else "")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(diff_recon, vmin=0, vmax=vmax, cmap="hot")
            axes[i, 2].set_title(f"Diffusion {BEST_METHOD} (t={T_NOISE})" if i == 0 else "")
            axes[i, 2].axis("off")

            axes[i, 3].imshow(diff_img, vmin=0, cmap="hot")
            axes[i, 3].set_title("|Orig - Diff|" if i == 0 else "")
            axes[i, 3].axis("off")

        plt.tight_layout()
        out_path = f"output/diffusion_reconstruction_{ch_name.lower()}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out_path}")

    print("Done.")
