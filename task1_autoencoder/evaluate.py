"""Task 1: Evaluate autoencoder on test set. Produces reconstruction plots and MSE."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import h5py
import gc
import matplotlib.pyplot as plt
from task1_autoencoder.model import LitAutoencoder
from task1_autoencoder.dataset import _load_and_transform
from config import HDF5_FILE, SEED, VAL_SPLIT, PREPROCESSING, ZSCORE_MEANS, ZSCORE_STDS, ZERO_SUPPRESSION_THRESHOLD, OUTLIER_CLIP_SIGMA

AE_CHECKPOINT = "checkpoints/autoencoder_experiment_6/32-0.0000.ckpt"
OUTPUT_DIR = "output"

class CfgProxy:
    """Mimics the Config class for _load_and_transform."""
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
    device = next(ae.parameters()).device
    print(f"  Device: {device}")

    # Load test images
    print("Loading test images...")
    test_images, test_labels = _load_and_transform(HDF5_FILE, test_indices, cfg)

    # Reconstruct in batches
    print("Reconstructing...")
    recons = []
    BATCH = 256
    with torch.no_grad():
        for i in range(0, len(test_images), BATCH):
            batch = test_images[i:i+BATCH].to(device)
            recons.append(ae(batch).cpu())
    recons = torch.cat(recons, dim=0)

    # MSE on 125x125 (original image size, exclude padding)
    orig_crop = test_images[:, :, :125, :125]
    recon_crop = recons[:, :, :125, :125]
    mse_total = torch.nn.functional.mse_loss(recon_crop, orig_crop).item()

    channel_names = ['ECAL', 'HCAL', 'Tracks']
    print(f"\nTest set MSE (125x125): {mse_total:.6f}")
    for c, name in enumerate(channel_names):
        mse_ch = torch.nn.functional.mse_loss(recon_crop[:, c], orig_crop[:, c]).item()
        print(f"  {name}: {mse_ch:.6f}")

    # Reconstruction plots: 4 events, all 3 channels
    print("\nSaving reconstruction plots...")
    n_show = 4
    for ch, ch_name in enumerate(channel_names):
        fig, axes = plt.subplots(n_show, 3, figsize=(12, 4 * n_show))
        fig.suptitle(f'{ch_name} — Test Set Reconstruction', fontsize=14, fontweight='bold')

        for i in range(n_show):
            orig = test_images[i, ch, :125, :125].numpy()
            recon = recons[i, ch, :125, :125].numpy()
            diff = np.abs(orig - recon)
            vmax = max(orig.max(), recon.max(), 1e-8)

            axes[i, 0].imshow(orig, vmin=0, vmax=vmax, cmap='hot')
            axes[i, 0].set_title("Original" if i == 0 else "")
            axes[i, 0].axis('off')

            axes[i, 1].imshow(recon, vmin=0, vmax=vmax, cmap='hot')
            axes[i, 1].set_title("Reconstructed" if i == 0 else "")
            axes[i, 1].axis('off')

            axes[i, 2].imshow(diff, vmin=0, cmap='hot')
            axes[i, 2].set_title("|Difference|" if i == 0 else "")
            axes[i, 2].axis('off')

        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"task1_reconstruction_{ch_name.lower()}.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")

    print("\nDone.")
