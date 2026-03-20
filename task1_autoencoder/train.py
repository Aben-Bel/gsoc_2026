"""
Task 1: Train convolutional autoencoder on quark/gluon jet images.

Supports sharded training for memory-constrained systems (8GB RAM).
Shard rotation callback swaps training data each epoch.

Usage: python -m task1_autoencoder.train
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pytorch_lightning import Trainer, seed_everything, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from config import HDF5_FILE, SEED
from task1_autoencoder.model import LitAutoencoder
from task1_autoencoder.dataset import JetDataModule

# ================================================================
# Config
# ================================================================
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 35
BOTTLENECK_SIZE = 256
SEPARATE_DECODERS = True
PREPROCESSING = "standard"
NUM_SHARDS = 5
EXPERIMENT_NAME = "autoencoder"


class ShardRotationCallback(Callback):
    """Rotates training shard at the start of each epoch."""

    def __init__(self, datamodule):
        self.datamodule = datamodule

    def on_train_epoch_start(self, trainer, pl_module):
        if self.datamodule.sharded:
            self.datamodule._load_train_shard(trainer.current_epoch)


if __name__ == "__main__":
    seed_everything(SEED)

    dm = JetDataModule(
        hdf5_file=HDF5_FILE,
        batch_size=BATCH_SIZE,
        sharded=True,
        num_shards=NUM_SHARDS,
        preprocessing=PREPROCESSING,
    )

    model = LitAutoencoder(
        bottleneck_size=BOTTLENECK_SIZE,
        learning_rate=LEARNING_RATE,
        separate_decoders=SEPARATE_DECODERS,
        preprocessing=PREPROCESSING,
    )

    logger = TensorBoardLogger(save_dir="./runs", name=EXPERIMENT_NAME)

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join("checkpoints", EXPERIMENT_NAME),
            filename="{epoch:02d}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    if dm.sharded:
        callbacks.append(ShardRotationCallback(dm))

    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        devices="auto",
        logger=logger,
        callbacks=callbacks,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=1,
        enable_progress_bar=True,
        gradient_clip_val=1.0,
    )

    # Pre-training sanity check
    dm.setup()
    sample_batch, _ = next(iter(dm.train_dataloader()))

    print(f"\n--- Preprocessing: {PREPROCESSING} ---")
    print(f"  Batch value range: [{sample_batch.min():.4f}, {sample_batch.max():.4f}]")
    print(f"  Batch mean: {sample_batch.mean():.6f}")

    channel_names = ["ECAL", "HCAL", "Tracks"]
    print(f"\n--- Per-Channel Loss Balance ---")
    channel_contributions = []
    for c, name in enumerate(channel_names):
        ch = sample_batch[:, c]
        sq_err_if_zero = (ch ** 2).mean().item()
        channel_contributions.append(sq_err_if_zero)
        print(f"  {name}: all-zero MSE={sq_err_if_zero:.8f}")

    total = sum(channel_contributions)
    for c, name in enumerate(channel_names):
        pct = channel_contributions[c] / total * 100
        status = "OK" if 10 < pct < 60 else "WARNING"
        print(f"  {name}: {pct:.1f}% of total loss  [{status}]")

    del sample_batch

    print(f"\nStarting training: {EXPERIMENT_NAME}")
    print(f"  batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, epochs={MAX_EPOCHS}")
    trainer.fit(model, datamodule=dm)

    print("Training complete. Running final validation...")
    trainer.validate(model, datamodule=dm)
