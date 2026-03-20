"""
Task 3: Train latent diffusion model for jet image reconstruction.

Pipeline:
  1. Load trained autoencoder (Task 1)
  2. Encode training/val images -> 256D latent vectors
  3. Normalize latents to ~N(0,1) per dimension (required by cosine schedule)
  4. Train MLP denoiser on latent vectors
  5. Evaluate: encode -> noise(t) -> predict epsilon -> z0 -> decode -> compare

Training recipe (DDPM + TabDDPM):
  - Adam, lr=2e-4, no schedule, no weight decay (DDPM paper, arXiv:2006.11239)
  - Batch size: 256 (TabDDPM, arXiv:2209.15421)
  - Cosine noise schedule, T=1000 (Nichol & Dhariwal 2021)
  - Min-SNR weighted loss, gamma=5 (arXiv:2204.00227)
  - Residual MLP: 4 blocks, hidden_dim=1024, per-block timestep conditioning

Usage: python -m task3_diffusion.train
"""

import os
import sys
import gc
import numpy as np
import torch
import h5py
from torch.utils.data import TensorDataset, DataLoader
from pytorch_lightning import Trainer, seed_everything, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import HDF5_FILE, SEED, VAL_SPLIT
from task1_autoencoder.model import LitAutoencoder
from task1_autoencoder.dataset import _load_and_transform
from task3_diffusion.model import LitDiffusion

# ================================================================
# Config
# ================================================================
AE_CHECKPOINT = "checkpoints/autoencoder/32-0.0000.ckpt"
BATCH_SIZE = 256
LEARNING_RATE = 2e-4
MAX_EPOCHS = 500
LATENT_DIM = 256
HIDDEN_DIM = 1024
N_BLOCKS = 4
T = 1000
SNR_GAMMA = 5.0
EXPERIMENT_NAME = "diffusion"
ENCODE_BATCH = 256


class ImageSpaceValMetric(Callback):
    """Computes image-space reconstruction MSE at t=200 and t=500.

    Uses single-pass eps->z0 conversion. Monitors val/img_mse_mixed
    (average of t=200 and t=500) for checkpoint selection and early stopping.
    Fixed noise for deterministic metrics across epochs.
    """

    def __init__(self, val_images, val_z0_norm, latent_mean, latent_std,
                 decoder, ae_device):
        super().__init__()
        self.val_images = val_images
        self.val_z0_norm = val_z0_norm
        self.latent_mean = latent_mean
        self.latent_std = latent_std
        self.decoder = decoder
        self.ae_device = ae_device
        self.fixed_noise = torch.randn_like(val_z0_norm)

    def _reconstruct_and_mse(self, pl_module, t_noise, diff_device):
        t = torch.full((self.val_z0_norm.shape[0],), t_noise - 1,
                       device=diff_device, dtype=torch.long)
        z_t, _ = pl_module.forward_diffuse(
            self.val_z0_norm.to(diff_device), t,
            noise=self.fixed_noise.to(diff_device),
        )
        z0_hat_norm = pl_module.eps_to_z0(z_t, t).cpu()
        z0_hat = z0_hat_norm * self.latent_std + self.latent_mean

        x_diff_chunks = []
        for i in range(0, len(z0_hat), 64):
            x_diff_chunks.append(
                self.decoder(z0_hat[i : i + 64].to(self.ae_device)).cpu()
            )
        x_diff = torch.cat(x_diff_chunks, dim=0)

        orig_crop = self.val_images[:, :, :125, :125]
        diff_crop = x_diff[:, :, :125, :125]
        return torch.nn.functional.mse_loss(diff_crop, orig_crop).item()

    def on_validation_epoch_end(self, trainer, pl_module):
        pl_module.eval()
        with torch.no_grad():
            diff_device = next(pl_module.parameters()).device
            mse_200 = self._reconstruct_and_mse(pl_module, 200, diff_device)
            mse_500 = self._reconstruct_and_mse(pl_module, 500, diff_device)
            mse_mixed = (mse_200 + mse_500) / 2

        pl_module.log("val/img_mse_t200", mse_200)
        pl_module.log("val/img_mse_t500", mse_500)
        pl_module.log("val/img_mse_mixed", mse_mixed, prog_bar=True)


if __name__ == "__main__":
    seed_everything(SEED)

    # ================================================================
    # Load trained autoencoder
    # ================================================================
    print(f"Loading autoencoder from {AE_CHECKPOINT}...")
    autoencoder = LitAutoencoder.load_from_checkpoint(AE_CHECKPOINT)
    autoencoder.eval()
    autoencoder.freeze()
    encoder = autoencoder.encoder
    decoder = autoencoder.decoder
    ae_device = next(encoder.parameters()).device

    # ================================================================
    # Load data (same splits and preprocessing as Task 1)
    # ================================================================
    with h5py.File(HDF5_FILE, "r") as f:
        total = len(f["y"])

    rng = np.random.RandomState(SEED)
    all_indices = np.arange(total)
    rng.shuffle(all_indices)

    val_size = int(total * VAL_SPLIT)
    val_indices = np.sort(all_indices[:val_size])
    train_indices = np.sort(all_indices[2 * val_size :])
    del all_indices

    # ================================================================
    # Encode training data -> latent vectors (in chunks for memory)
    # ================================================================
    print(f"\nEncoding training data to {LATENT_DIM}D latent vectors...")
    NUM_CHUNKS = 5
    chunk_size = len(train_indices) // NUM_CHUNKS
    all_train_latents = []

    for i in range(NUM_CHUNKS):
        start = i * chunk_size
        end = len(train_indices) if i == NUM_CHUNKS - 1 else start + chunk_size
        chunk_indices = train_indices[start:end]

        print(f"  Chunk {i}/{NUM_CHUNKS}: encoding {len(chunk_indices)} events...")
        images, _ = _load_and_transform(HDF5_FILE, chunk_indices)

        chunk_latents = []
        with torch.no_grad():
            for b_start in range(0, len(images), ENCODE_BATCH):
                b_end = min(b_start + ENCODE_BATCH, len(images))
                chunk_latents.append(encoder(images[b_start:b_end].to(ae_device)).cpu())
        all_train_latents.append(torch.cat(chunk_latents, dim=0))
        del images, chunk_latents
        gc.collect()

    train_latents = torch.cat(all_train_latents, dim=0)
    del all_train_latents
    gc.collect()
    print(f"  Training latents: {train_latents.shape}, {train_latents.nbytes / 1e6:.1f} MB")

    # ================================================================
    # Encode validation data
    # ================================================================
    print(f"\nEncoding validation data...")
    val_images, _ = _load_and_transform(HDF5_FILE, val_indices)
    val_latent_chunks = []
    with torch.no_grad():
        for b_start in range(0, len(val_images), ENCODE_BATCH):
            b_end = min(b_start + ENCODE_BATCH, len(val_images))
            val_latent_chunks.append(encoder(val_images[b_start:b_end].to(ae_device)).cpu())
    val_latents = torch.cat(val_latent_chunks, dim=0)
    del val_images, val_latent_chunks
    gc.collect()

    # ================================================================
    # Normalize latents to ~N(0,1) per dimension
    # Required: cosine schedule assumes data is roughly unit-scaled.
    # ================================================================
    latent_mean = train_latents.mean(dim=0)
    latent_std = torch.clamp(train_latents.std(dim=0), min=1e-8)

    train_latents = (train_latents - latent_mean) / latent_std
    val_latents = (val_latents - latent_mean) / latent_std

    print(f"\nLatent stats after normalization:")
    print(f"  Mean: {train_latents.mean():.4f} (target ~0)")
    print(f"  Std:  {train_latents.std():.4f} (target ~1)")

    os.makedirs(os.path.join("checkpoints", EXPERIMENT_NAME), exist_ok=True)
    torch.save(
        {"mean": latent_mean, "std": latent_std},
        os.path.join("checkpoints", EXPERIMENT_NAME, "latent_stats.pt"),
    )

    # ================================================================
    # Create dataloaders
    # ================================================================
    def collate_latents(batch):
        return torch.stack([item[0] for item in batch])

    train_loader = DataLoader(
        TensorDataset(train_latents), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, collate_fn=collate_latents,
    )
    val_loader = DataLoader(
        TensorDataset(val_latents), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, collate_fn=collate_latents,
    )

    # ================================================================
    # Model + overfit test
    # ================================================================
    model = LitDiffusion(
        latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM, n_blocks=N_BLOCKS,
        T=T, learning_rate=LEARNING_RATE, snr_gamma=SNR_GAMMA,
    )
    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")

    overfit_batch = next(iter(train_loader))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train()

    fixed_t = torch.randint(0, T, (overfit_batch.shape[0],))
    fixed_noise = torch.randn_like(overfit_batch)
    z_t_fixed, _ = model.forward_diffuse(overfit_batch, fixed_t, noise=fixed_noise)

    print(f"\nOverfit test (1 batch, fixed t and noise, 100 steps):")
    for step in range(100):
        optimizer.zero_grad()
        eps_pred = model.model(z_t_fixed, fixed_t)
        per_sample = ((eps_pred - fixed_noise) ** 2).mean(dim=1)
        weights = model.min_snr_weights[fixed_t]
        loss = (per_sample * weights).mean()
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == 99:
            print(f"  step {step:3d}: loss = {loss.item():.6f}")

    if loss.item() > 0.5:
        print("  WARNING: loss still above 0.5 after 100 steps.")
    else:
        print("  PASS: model can fit one batch.")

    # Re-initialize for real training
    model = LitDiffusion(
        latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM, n_blocks=N_BLOCKS,
        T=T, learning_rate=LEARNING_RATE, snr_gamma=SNR_GAMMA,
    )
    del overfit_batch, optimizer
    gc.collect()

    # ================================================================
    # Prepare image-space validation metric
    # ================================================================
    print("\nPreparing 256 val samples for image-space validation...")
    val_images_for_metric, _ = _load_and_transform(HDF5_FILE, val_indices[:256])
    val_z0_for_metric = []
    with torch.no_grad():
        for b_start in range(0, 256, ENCODE_BATCH):
            b_end = min(b_start + ENCODE_BATCH, 256)
            val_z0_for_metric.append(
                encoder(val_images_for_metric[b_start:b_end].to(ae_device)).cpu()
            )
    val_z0_for_metric = torch.cat(val_z0_for_metric, dim=0)
    val_z0_norm_for_metric = (val_z0_for_metric - latent_mean) / latent_std

    img_metric_cb = ImageSpaceValMetric(
        val_images=val_images_for_metric,
        val_z0_norm=val_z0_norm_for_metric,
        latent_mean=latent_mean,
        latent_std=latent_std,
        decoder=decoder,
        ae_device=ae_device,
    )

    # ================================================================
    # Training
    # ================================================================
    logger = TensorBoardLogger(save_dir="./runs", name=EXPERIMENT_NAME)

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join("checkpoints", EXPERIMENT_NAME),
            filename="{epoch:02d}-{val/img_mse_mixed:.6f}",
            monitor="val/img_mse_mixed",
            mode="min",
            save_top_k=1,
            auto_insert_metric_name=False,
        ),
        EarlyStopping(
            monitor="val/img_mse_mixed",
            mode="min",
            patience=5,
            min_delta=1e-7,
            verbose=True,
        ),
        img_metric_cb,
    ]

    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        logger=logger,
        callbacks=callbacks,
        check_val_every_n_epoch=5,
        enable_progress_bar=True,
    )

    print(f"\nStarting training: {EXPERIMENT_NAME}")
    print(f"  Latent dim: {LATENT_DIM}, Hidden: {HIDDEN_DIM}, Blocks: {N_BLOCKS}")
    print(f"  T={T}, cosine schedule, Adam lr={LEARNING_RATE}")
    print(f"  Min-SNR gamma={SNR_GAMMA}, batch_size={BATCH_SIZE}")
    trainer.fit(model, train_loader, val_loader)

    print(f"\nTraining complete.")
    print(f"Best val/img_mse_mixed: {trainer.checkpoint_callback.best_model_score:.6f}")

    # ================================================================
    # Evaluation
    # ================================================================
    best_ckpt = trainer.checkpoint_callback.best_model_path
    print(f"Loading best checkpoint: {best_ckpt}")
    model = LitDiffusion.load_from_checkpoint(best_ckpt)
    model.eval()

    import matplotlib.pyplot as plt

    print("\nLoading full val set for reconstruction comparison...")
    val_images_eval, _ = _load_and_transform(HDF5_FILE, val_indices)

    diff_device = next(model.parameters()).device

    with torch.no_grad():
        z_0_raw_chunks = []
        x_ae_chunks = []
        for b_start in range(0, len(val_images_eval), ENCODE_BATCH):
            b_end = min(b_start + ENCODE_BATCH, len(val_images_eval))
            batch_gpu = val_images_eval[b_start:b_end].to(ae_device)
            z_chunk = encoder(batch_gpu).cpu()
            x_ae_chunks.append(decoder(z_chunk.to(ae_device)).cpu())
            z_0_raw_chunks.append(z_chunk)
        z_0_raw = torch.cat(z_0_raw_chunks, dim=0)
        x_ae = torch.cat(x_ae_chunks, dim=0)
        del z_0_raw_chunks, x_ae_chunks

        z_0_norm = (z_0_raw - latent_mean) / latent_std

        orig_crop = val_images_eval[:, :, :125, :125]
        ae_crop = x_ae[:, :, :125, :125]
        mse_ae = torch.nn.functional.mse_loss(ae_crop, orig_crop).item()
        print(f"\n  AE-only MSE (125x125): {mse_ae:.6f}")

        def decode_batched(z, batch_size=256):
            chunks = []
            for b_start in range(0, len(z), batch_size):
                b_end = min(b_start + batch_size, len(z))
                chunks.append(decoder(z[b_start:b_end].to(ae_device)).cpu())
            return torch.cat(chunks, dim=0)

        eval_noise = torch.randn_like(z_0_norm)

        for method_name in ["direct_z0", "ddim"]:
            print(f"\n  Method: {method_name}")
            for t_noise in [50, 200, 500]:
                t = torch.full((z_0_norm.shape[0],), t_noise - 1,
                               device=diff_device, dtype=torch.long)
                z_t, _ = model.forward_diffuse(
                    z_0_norm.to(diff_device), t, noise=eval_noise.to(diff_device)
                )

                if method_name == "direct_z0":
                    z_0_hat_norm = model.eps_to_z0(z_t, t).cpu()
                else:
                    for step in reversed(range(t_noise)):
                        t_batch = torch.full((z_t.shape[0],), step,
                                             device=diff_device, dtype=torch.long)
                        z_t = model.ddim_reverse_step(z_t, t_batch)
                    z_0_hat_norm = z_t.cpu()

                z_0_hat = z_0_hat_norm * latent_std + latent_mean
                x_diff = decode_batched(z_0_hat)
                diff_crop = x_diff[:, :, :125, :125]
                mse_diff = torch.nn.functional.mse_loss(diff_crop, orig_crop).item()
                ratio = mse_diff / max(mse_ae, 1e-10)
                print(f"    t={t_noise:3d}: MSE={mse_diff:.6f}, ratio={ratio:.3f}x AE")

    del val_images_eval
    gc.collect()
    print("\nDone.")
