"""
Task 2: Train GNN for quark/gluon jet classification.

ParticleNet-Lite-inspired architecture with sharded training.
Validates every NUM_SHARDS epochs (one full data cycle).

Training recipe (adapted from ParticleNet paper, arXiv:1902.08570):
  - AdamW, lr=1.25e-3 (sqrt-scaled from paper's 5e-3 at batch 1024 to batch 64)
  - Weight decay: 1e-4
  - ReduceLROnPlateau on val/auc, patience=2 full cycles
  - Gradient clipping: 1.0

Usage: python -m task2_gnn.train
"""

import os
import sys
import gc
import numpy as np
import h5py
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import HDF5_FILE, SEED, VAL_SPLIT
from task2_gnn.dataset import JetGraphDataset, compute_feature_stats, N_COORDS, N_FEATURES
from task2_gnn.dataset import COORD_NAMES, FEATURE_NAMES
from task2_gnn.model import LitGNN

# ================================================================
# Config
# ================================================================
BATCH_SIZE = 64
LEARNING_RATE = 1.25e-3  # sqrt-scaled from paper's 5e-3 at batch 1024
MAX_EPOCHS = 50
K = 7
NUM_SHARDS = 5
EXPERIMENT_NAME = "gnn"


def load_train_shard(hdf5_file, train_idx, y_all, shard_num, num_shards, k,
                     coord_mean=None, coord_std=None,
                     feat_mean=None, feat_std=None):
    """Load one shard of training data into memory."""
    shard_size = len(train_idx) // num_shards
    start = shard_num * shard_size
    end = len(train_idx) if shard_num == num_shards - 1 else start + shard_size
    shard_indices = train_idx[start:end]

    sorted_order = np.argsort(shard_indices)
    sorted_hdf5_indices = shard_indices[sorted_order]

    with h5py.File(hdf5_file, "r") as f:
        X_shard_sorted = f["X_jets"][sorted_hdf5_indices]

    unsort_order = np.argsort(sorted_order)
    X_shard = X_shard_sorted[unsort_order]
    del X_shard_sorted

    y_shard = y_all[shard_indices]
    dataset = JetGraphDataset(
        X_shard, y_shard, k=k,
        coord_mean=coord_mean, coord_std=coord_std,
        feat_mean=feat_mean, feat_std=feat_std,
    )
    return dataset, len(shard_indices)


if __name__ == "__main__":
    seed_everything(SEED)

    # ================================================================
    # Load labels + compute splits
    # ================================================================
    with h5py.File(HDF5_FILE, "r") as f:
        total = len(f["y"])
        y_all = f["y"][:]

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(total)

    val_size = int(total * VAL_SPLIT)
    train_size = total - 2 * val_size

    train_idx = indices[:train_size]
    val_idx = indices[train_size : train_size + val_size]

    print(f"Split: train={train_size}, val={val_size}, test={val_size}")
    print(f"Shards: {NUM_SHARDS}, ~{train_size // NUM_SHARDS} events/shard")

    # ================================================================
    # Compute z-score stats from training data
    # ================================================================
    STATS_SAMPLE_SIZE = 10000
    print(f"\nComputing normalization stats from {STATS_SAMPLE_SIZE} training events...")

    stats_rng = np.random.default_rng(SEED)
    stats_sample_idx = stats_rng.choice(train_idx, size=STATS_SAMPLE_SIZE, replace=False)

    sorted_order = np.argsort(stats_sample_idx)
    with h5py.File(HDF5_FILE, "r") as f:
        X_stats = f["X_jets"][stats_sample_idx[sorted_order]]
    X_stats = X_stats[np.argsort(sorted_order)]

    coord_mean, coord_std, feat_mean, feat_std = compute_feature_stats(X_stats)
    del X_stats
    gc.collect()

    print(f"  Coord stats ({N_COORDS}D):")
    for i, name in enumerate(COORD_NAMES):
        print(f"    {name}: mean={coord_mean[i]:.6f}, std={coord_std[i]:.6f}")
    print(f"  Feature stats ({N_FEATURES}D):")
    for i, name in enumerate(FEATURE_NAMES):
        print(f"    {name}: mean={feat_mean[i]:.6f}, std={feat_std[i]:.6f}")

    # ================================================================
    # Load val set
    # ================================================================
    print("\nLoading val set...")
    sorted_val_order = np.argsort(val_idx)
    with h5py.File(HDF5_FILE, "r") as f:
        X_val_sorted = f["X_jets"][val_idx[sorted_val_order]]
    X_val = X_val_sorted[np.argsort(sorted_val_order)]
    del X_val_sorted
    y_val = y_all[val_idx]

    val_dataset = JetGraphDataset(
        X_val, y_val, k=K,
        coord_mean=coord_mean, coord_std=coord_std,
        feat_mean=feat_mean, feat_std=feat_std,
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ================================================================
    # Overfit one batch
    # ================================================================
    print("\nLoading first training shard for overfit test...")
    train_dataset, n_events = load_train_shard(
        HDF5_FILE, train_idx, y_all, 0, NUM_SHARDS, K,
        coord_mean=coord_mean, coord_std=coord_std,
        feat_mean=feat_mean, feat_std=feat_std,
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = LitGNN(
        n_features=N_FEATURES, learning_rate=LEARNING_RATE, k=K,
        hdf5_file=HDF5_FILE, train_idx=train_idx, y_all=y_all,
        num_shards=NUM_SHARDS, batch_size=BATCH_SIZE,
        coord_mean=coord_mean, coord_std=coord_std,
        feat_mean=feat_mean, feat_std=feat_std,
    )
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    overfit_batch = next(iter(train_loader))
    overfit_optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    model.train()

    print("\nOverfit test (1 batch, 50 steps):")
    print(f"  Expected initial loss: ~0.693 (ln(2) for balanced binary CE)")
    for step in range(50):
        overfit_optimizer.zero_grad()
        out = model(overfit_batch)
        loss = model.loss_fn(out, overfit_batch.y.squeeze())
        loss.backward()
        overfit_optimizer.step()
        if step % 10 == 0 or step == 49:
            print(f"  step {step:3d}: loss = {loss.item():.6f}")

    if loss.item() > 0.1:
        print("  WARNING: loss did not reach near-zero.")
    else:
        print("  PASS: model can memorize one batch.")

    del train_dataset, train_loader, overfit_batch, X_val
    gc.collect()

    # Re-initialize model (overfit test polluted weights)
    model = LitGNN(
        n_features=N_FEATURES, learning_rate=LEARNING_RATE, k=K,
        hdf5_file=HDF5_FILE, train_idx=train_idx, y_all=y_all,
        num_shards=NUM_SHARDS, batch_size=BATCH_SIZE,
        coord_mean=coord_mean, coord_std=coord_std,
        feat_mean=feat_mean, feat_std=feat_std,
    )

    # ================================================================
    # Training
    # ================================================================
    logger = TensorBoardLogger(save_dir="./runs", name=EXPERIMENT_NAME)

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join("checkpoints", EXPERIMENT_NAME),
            filename="{epoch:02d}-{val/auc:.4f}",
            monitor="val/auc",
            mode="max",
            save_top_k=1,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="cpu",
        logger=logger,
        callbacks=callbacks,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=NUM_SHARDS,
        enable_progress_bar=True,
        gradient_clip_val=1.0,
        reload_dataloaders_every_n_epochs=1,
    )

    print(f"\nStarting training: {EXPERIMENT_NAME}")
    print(f"  k={K}, batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, epochs={MAX_EPOCHS}")
    print(f"  shards={NUM_SHARDS}, val every {NUM_SHARDS} epochs")
    trainer.fit(model, val_dataloaders=val_loader)

    print(f"\nTraining complete.")
    print(f"Best AUC: {trainer.checkpoint_callback.best_model_score:.4f}")
