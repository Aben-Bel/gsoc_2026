"""
GNN Dataset: converts jet images to point clouds for quark/gluon classification.

Pipeline:
  1. Zero suppression (threshold=1e-3)
  2. Non-zero pixels become graph nodes
  3. Coordinates (for kNN): jet-relative (dx, dy) from intensity-weighted centroid
  4. Features (for message passing): r, log1p channels, log1p total, channel fractions
  5. Both coords and features are z-score normalized (stats from training set)
  6. No pre-computed edges -- model computes kNN dynamically on coords

Coordinate/feature separation follows ParticleNet (Qu & Gouskos, 2020):
  - Coords define kNN neighborhoods (spatial for block 1, learned for block 2+)
  - Features flow through message MLPs
"""

import numpy as np
import torch
from torch_geometric.data import Dataset, Data

# Feature layout
COORD_NAMES = ["dx", "dy"]
FEATURE_NAMES = [
    "r", "log1p_ecal", "log1p_hcal", "log1p_tracks",
    "log1p_total", "frac_ecal", "frac_hcal", "frac_tracks",
]
N_COORDS = len(COORD_NAMES)
N_FEATURES = len(FEATURE_NAMES)


class JetGraphDataset(Dataset):
    """Converts jet images to PyG Data objects (point clouds)."""

    def __init__(self, images, labels, k=7, threshold=1e-3,
                 coord_mean=None, coord_std=None,
                 feat_mean=None, feat_std=None):
        super().__init__()
        self.images = images
        self.labels = labels
        self.k = k
        self.threshold = threshold
        self.coord_mean = coord_mean
        self.coord_std = coord_std
        self.feat_mean = feat_mean
        self.feat_std = feat_std

    def len(self):
        return len(self.labels)

    def get(self, idx):
        img = self.images[idx]
        label = int(self.labels[idx])

        # Zero suppression
        channel_sum = np.abs(img).sum(axis=2)
        mask = channel_sum > self.threshold
        rows, cols = np.where(mask)

        if len(rows) == 0:
            rows = np.array([62])
            cols = np.array([62])

        # Intensity-weighted centroid
        weights = channel_sum[rows, cols]
        total_weight = weights.sum()
        if total_weight > 0:
            centroid_row = (rows * weights).sum() / total_weight
            centroid_col = (cols * weights).sum() / total_weight
        else:
            centroid_row, centroid_col = 62.0, 62.0

        dx = (cols - centroid_col) / 125.0
        dy = (rows - centroid_row) / 125.0
        r = np.sqrt(dx ** 2 + dy ** 2)

        coords = np.stack([dx, dy], axis=1).astype(np.float32)

        # Channel features
        ecal = img[rows, cols, 0]
        hcal = img[rows, cols, 1]
        tracks = img[rows, cols, 2]
        total = ecal + hcal + tracks
        safe_total = np.maximum(total, 1e-8)

        features = np.stack([
            r,
            np.log1p(ecal), np.log1p(hcal), np.log1p(tracks), np.log1p(total),
            ecal / safe_total, hcal / safe_total, tracks / safe_total,
        ], axis=1).astype(np.float32)

        # Z-score normalize
        if self.coord_mean is not None:
            coords = (coords - self.coord_mean) / self.coord_std
        if self.feat_mean is not None:
            features = (features - self.feat_mean) / self.feat_std

        pos = np.stack([rows, cols], axis=1).astype(np.float32)

        return Data(
            coords=torch.tensor(coords, dtype=torch.float32),
            x=torch.tensor(features, dtype=torch.float32),
            pos=torch.tensor(pos, dtype=torch.float32),
            y=torch.tensor([label], dtype=torch.long),
        )


def compute_feature_stats(images, threshold=1e-3, max_events=50000):
    """Compute per-feature mean/std from training images for z-score normalization."""
    n = min(len(images), max_events)
    all_coords = []
    all_feats = []

    for i in range(n):
        img = images[i]
        channel_sum = np.abs(img).sum(axis=2)
        mask = channel_sum > threshold
        rows, cols = np.where(mask)

        if len(rows) == 0:
            continue

        weights = channel_sum[rows, cols]
        total_weight = weights.sum()
        if total_weight > 0:
            centroid_row = (rows * weights).sum() / total_weight
            centroid_col = (cols * weights).sum() / total_weight
        else:
            centroid_row, centroid_col = 62.0, 62.0

        dx = (cols - centroid_col) / 125.0
        dy = (rows - centroid_row) / 125.0
        r = np.sqrt(dx ** 2 + dy ** 2)

        all_coords.append(np.stack([dx, dy], axis=1))

        ecal = img[rows, cols, 0]
        hcal = img[rows, cols, 1]
        tracks = img[rows, cols, 2]
        total = ecal + hcal + tracks
        safe_total = np.maximum(total, 1e-8)

        all_feats.append(np.stack([
            r, np.log1p(ecal), np.log1p(hcal), np.log1p(tracks), np.log1p(total),
            ecal / safe_total, hcal / safe_total, tracks / safe_total,
        ], axis=1))

    all_coords = np.concatenate(all_coords, axis=0)
    all_feats = np.concatenate(all_feats, axis=0)

    coord_mean = all_coords.mean(axis=0).astype(np.float32)
    coord_std = np.maximum(all_coords.std(axis=0), 1e-8).astype(np.float32)
    feat_mean = all_feats.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(all_feats.std(axis=0), 1e-8).astype(np.float32)

    return coord_mean, coord_std, feat_mean, feat_std
