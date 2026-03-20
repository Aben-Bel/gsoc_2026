"""Task 2: Evaluate GNN on test set. Produces AUC, ROC curve, and confusion matrix."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import h5py
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from torch_geometric.loader import DataLoader

from task2_gnn.model import LitGNN
from task2_gnn.dataset import JetGraphDataset, compute_feature_stats
from config import HDF5_FILE, SEED, VAL_SPLIT

GNN_CHECKPOINT = "checkpoints/gnn_experiment_5/34-0.8010.ckpt"
OUTPUT_DIR = "output"
K = 7
BATCH_SIZE = 64

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Same split as training
    with h5py.File(HDF5_FILE, 'r') as f:
        total = len(f['y'])
        y_all = f['y'][:]

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(total)
    val_size = int(total * VAL_SPLIT)
    train_idx = indices[2 * val_size:]
    test_idx = indices[val_size:2 * val_size]
    print(f"Test set: {len(test_idx)} events")

    # Compute normalization stats from training set (same as training)
    print("Computing feature stats from training sample...")
    stats_rng = np.random.default_rng(SEED)
    stats_sample = stats_rng.choice(train_idx, size=10000, replace=False)
    sorted_order = np.argsort(stats_sample)
    sorted_hdf5 = stats_sample[sorted_order]
    with h5py.File(HDF5_FILE, 'r') as f:
        X_stats = f['X_jets'][sorted_hdf5]
    X_stats = X_stats[np.argsort(sorted_order)]
    coord_mean, coord_std, feat_mean, feat_std = compute_feature_stats(X_stats)
    del X_stats

    # Load test images
    print("Loading test images...")
    test_sorted = np.argsort(test_idx)
    test_hdf5 = test_idx[test_sorted]
    with h5py.File(HDF5_FILE, 'r') as f:
        X_test = f['X_jets'][test_hdf5]
    X_test = X_test[np.argsort(test_sorted)]
    y_test = y_all[test_idx]

    test_dataset = JetGraphDataset(
        X_test, y_test, k=K,
        coord_mean=coord_mean, coord_std=coord_std,
        feat_mean=feat_mean, feat_std=feat_std,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Load model
    print("Loading GNN...")
    model = LitGNN.load_from_checkpoint(GNN_CHECKPOINT, map_location="cpu")
    model.eval()
    model.freeze()

    # Predict
    print("Running inference...")
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            out = model(batch)
            probs = torch.softmax(out, dim=1)[:, 1]
            all_preds.append(probs.cpu())
            all_labels.append(batch.y.squeeze().cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # AUC
    auc = roc_auc_score(all_labels, all_preds)
    print(f"\nTest AUC: {auc:.4f}")
    print(f"  Quark fraction: {all_labels.mean():.4f}")
    print(f"  N events: {len(all_labels)}")

    # ROC curve
    fpr, tpr, _ = roc_curve(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(fpr, tpr, linewidth=2, label=f"GNN (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], 'k--', label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Task 2: GNN Quark/Gluon Classification — Test Set", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    path = os.path.join(OUTPUT_DIR, "task2_roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    print("\nDone.")
