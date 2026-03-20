"""
Dataset and DataModule for jet image autoencoder training.

Supports sharded training for large datasets that don't fit in RAM:
  - Rotates training data each epoch across N shards
  - Validation set stays fixed in memory
  - Test set loaded on demand for final evaluation

Preprocessing pipelines:
  "standard": zero suppression -> per-channel z-score -> outlier clip -> per-sample min-max [0,1]
  "manual":   log1p -> divide by per-channel nonzero mean
"""

import gc
import numpy as np
import torch
import h5py
from pytorch_lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    HDF5_FILE, SEED, VAL_SPLIT, PREPROCESSING,
    ZSCORE_MEANS, ZSCORE_STDS, ZERO_SUPPRESSION_THRESHOLD, OUTLIER_CLIP_SIGMA,
)


def _load_and_transform(hdf5_file, indices, preprocessing="standard",
                         channel_norm_factors=None):
    """Load events by indices, apply preprocessing, return (images_tensor, labels_tensor).

    Images are zero-padded from 125x125 to 128x128 for clean powers-of-2 spatial dims.
    """
    with h5py.File(hdf5_file, "r") as f:
        X = f["X_jets"][indices]
        y = torch.tensor(f["y"][indices])

    if preprocessing == "standard":
        X[X < ZERO_SUPPRESSION_THRESHOLD] = 0
        for c in range(3):
            X[:, :, :, c] = (X[:, :, :, c] - ZSCORE_MEANS[c]) / ZSCORE_STDS[c]
        X = np.clip(X, -OUTLIER_CLIP_SIGMA, OUTLIER_CLIP_SIGMA)
        for i in range(len(X)):
            smin, smax = X[i].min(), X[i].max()
            if smax > smin:
                X[i] = (X[i] - smin) / (smax - smin)
    else:  # "manual"
        np.log1p(X, out=X)
        if channel_norm_factors:
            for c, factor in enumerate(channel_norm_factors):
                X[:, :, :, c] /= factor

    # HWC -> CHW, pad 125->128
    X = np.ascontiguousarray(np.transpose(X, (0, 3, 1, 2)))
    gc.collect()

    images = torch.from_numpy(X)
    images = torch.nn.functional.pad(images, (0, 3, 0, 3), mode="constant", value=0)
    del X
    gc.collect()

    mem_gb = images.element_size() * images.nelement() / 1e9
    print(f"  Loaded {len(images)} events, shape: {images.shape}, memory: {mem_gb:.2f} GB")
    return images, y


class InMemoryDataset(Dataset):
    """Simple wrapper for pre-loaded tensors."""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class JetDataset(Dataset):
    """Lazy-loading or preloaded jet image dataset.

    Modes:
      fast_mode + max_events: preload random subset into memory
      fast_mode only:         preload all events
      neither:                read from disk per sample (slow)
    """

    def __init__(self, hdf5_file, fast_mode=False, max_events=None, seed=42):
        self.hdf5_file = hdf5_file
        self.fast_mode = fast_mode
        self.images = None
        self.labels = None

        with h5py.File(hdf5_file, "r") as f:
            self.total = len(f["y"])

        if fast_mode and max_events and max_events < self.total:
            rng = np.random.RandomState(seed)
            self.indices = np.sort(rng.choice(self.total, size=max_events, replace=False))
            self._preload()
        elif fast_mode:
            self.indices = np.arange(self.total)
            self._preload()

    def _preload(self):
        if self.images is not None:
            del self.images, self.labels
            gc.collect()

        with h5py.File(self.hdf5_file, "r") as f:
            X = f["X_jets"][self.indices]
            self.labels = torch.tensor(f["y"][self.indices])

        np.log1p(X, out=X)
        X = np.ascontiguousarray(np.transpose(X, (0, 3, 1, 2)))
        gc.collect()

        images = torch.from_numpy(X)
        del X
        gc.collect()

        self.images = torch.nn.functional.pad(images, (0, 3, 0, 3), mode="constant", value=0)
        del images
        gc.collect()

    def __len__(self):
        if self.fast_mode and self.images is not None:
            return len(self.images)
        return self.total

    def __getitem__(self, idx):
        if self.fast_mode and self.images is not None:
            return self.images[idx], self.labels[idx]

        # Lazy loading fallback
        with h5py.File(self.hdf5_file, "r") as f:
            x = f["X_jets"][idx]
            y = f["y"][idx]

        if PREPROCESSING == "standard":
            x[x < ZERO_SUPPRESSION_THRESHOLD] = 0
            for c in range(3):
                x[:, :, c] = (x[:, :, c] - ZSCORE_MEANS[c]) / ZSCORE_STDS[c]
            x = np.clip(x, -OUTLIER_CLIP_SIGMA, OUTLIER_CLIP_SIGMA)
            smin, smax = x.min(), x.max()
            if smax > smin:
                x = (x - smin) / (smax - smin)
        else:
            x = np.log1p(x)

        x = np.transpose(x, (2, 0, 1)).copy()
        x = torch.tensor(x, dtype=torch.float32)
        x = torch.nn.functional.pad(x, (0, 3, 0, 3), mode="constant", value=0)
        y = torch.tensor(y, dtype=torch.float32)
        return x, y


class JetDataModule(LightningDataModule):
    """DataModule with optional shard rotation for memory-constrained training.

    With sharded=True: rotates training shards each epoch, val stays fixed.
    Without: standard random_split approach.
    """

    def __init__(self, hdf5_file=HDF5_FILE, batch_size=32, num_workers=0,
                 sharded=True, num_shards=5, preprocessing="standard",
                 channel_norm_factors=None, fast_mode=True,
                 fast_mode_events=28000, seed=SEED, val_split=VAL_SPLIT,
                 resume_checkpoint=None):
        super().__init__()
        self.hdf5_file = hdf5_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sharded = sharded
        self.num_shards = num_shards
        self.preprocessing = preprocessing
        self.channel_norm_factors = channel_norm_factors
        self.fast_mode = fast_mode
        self.fast_mode_events = fast_mode_events
        self.seed = seed
        self.val_split = val_split

        self.val_dataset = None
        self.test_dataset = None
        self.train_dataset = None
        self.test_indices = None

    def setup(self, stage=None):
        if self.sharded:
            self._setup_sharded()
        else:
            self._setup_standard()

    def _setup_sharded(self):
        with h5py.File(self.hdf5_file, "r") as f:
            total = len(f["y"])

        rng = np.random.RandomState(self.seed)
        all_indices = np.arange(total)
        rng.shuffle(all_indices)

        val_size = int(total * self.val_split)
        val_indices = np.sort(all_indices[:val_size])
        self.test_indices = np.sort(all_indices[val_size : val_size + val_size])
        train_pool = np.sort(all_indices[2 * val_size :])
        del all_indices
        gc.collect()

        print(f"Loading fixed val ({val_size}) set...")
        val_images, val_y = _load_and_transform(
            self.hdf5_file, val_indices, self.preprocessing, self.channel_norm_factors
        )
        self.val_dataset = InMemoryDataset(val_images, val_y)
        del val_images, val_y, val_indices
        gc.collect()

        self.train_shards = np.array_split(train_pool, self.num_shards)
        self.train_indices_pool = train_pool
        del train_pool
        gc.collect()

        print(f"Training pool: {len(self.train_indices_pool)} events in {self.num_shards} shards")
        self._load_train_shard(0)

    def _load_train_shard(self, epoch):
        shard_idx = epoch % self.num_shards
        indices = self.train_shards[shard_idx]
        print(f"Loading train shard {shard_idx}/{self.num_shards} ({len(indices)} events)")

        if self.train_dataset is not None:
            del self.train_dataset
            self.train_dataset = None
            gc.collect()

        images, y = _load_and_transform(
            self.hdf5_file, indices, self.preprocessing, self.channel_norm_factors
        )
        self.train_dataset = InMemoryDataset(images, y)

    def load_test_set(self):
        if self.test_dataset is not None:
            return
        if self.test_indices is None:
            raise RuntimeError("Test indices not set. Run setup() first.")

        print(f"Loading test set ({len(self.test_indices)} events)...")
        if self.train_dataset is not None:
            del self.train_dataset
            self.train_dataset = None
            gc.collect()

        test_images, test_y = _load_and_transform(
            self.hdf5_file, self.test_indices, self.preprocessing, self.channel_norm_factors
        )
        self.test_dataset = InMemoryDataset(test_images, test_y)
        del test_images, test_y
        gc.collect()

    def _setup_standard(self):
        from torch.utils.data import random_split

        dataset = JetDataset(
            hdf5_file=self.hdf5_file,
            fast_mode=self.fast_mode,
            max_events=self.fast_mode_events if self.fast_mode else None,
            seed=self.seed,
        )
        total_size = len(dataset)
        torch.manual_seed(self.seed)
        val_size = int(total_size * self.val_split)
        test_size = val_size
        train_size = total_size - val_size - test_size
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )
        print(f"Split: train={train_size}, val={val_size}, test={test_size}")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size,
            shuffle=True, num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers,
        )

    def test_dataloader(self):
        if self.test_dataset is None:
            self.load_test_set()
        return DataLoader(
            self.test_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers,
        )
