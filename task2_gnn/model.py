"""
Task 2: GNN for quark/gluon jet classification -- ParticleNet-Lite-inspired architecture.

Adapted from the CMS ParticleNet paper (Qu & Gouskos, 2020, arXiv:1902.08570)
for image-derived point clouds on CPU.

Architecture:
  1. Input projection: raw 8D features -> 32D
  2. 3 EdgeConv blocks with shortcuts and LayerNorm:
     - Block 1: kNN on spatial coords (dx, dy), messages from 32D projected features -> 32D
     - Block 2: kNN on block 1 output (learned space) -> 32D
     - Block 3: kNN on block 2 output (learned space) -> 64D
  3. Fusion: cat(block1, block2, block3) = 128D -> project to 128D
  4. Global mean+max pooling -> 256D
  5. Classifier MLP: 256 -> 128 -> 2

Key differences from full ParticleNet:
  - Image-derived pixel features, not particle-level physics features
  - k=7 (Lite), not k=16
  - Smaller channels (32, 32, 64), not (64, 128, 256)
  - LayerNorm instead of BatchNorm (avoids shard rotation distribution shift)
  - ~68K parameters
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch_geometric.nn import EdgeConv, global_mean_pool, global_max_pool
from torch_cluster import knn_graph
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt


class ParticleNetEdgeConv(nn.Module):
    """EdgeConv block with shortcut connection and LayerNorm.

    kNN computed on coords, messages computed from features.
    """

    def __init__(self, in_channels, out_channels, k=7):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.LeakyReLU(),
            nn.Linear(out_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.LeakyReLU(),
        )
        self.conv = EdgeConv(nn=self.mlp, aggr="max")

        if in_channels != out_channels:
            self.shortcut = nn.Linear(in_channels, out_channels)
        else:
            self.shortcut = nn.Identity()

    def forward(self, coords, features, batch):
        edge_index = knn_graph(coords, k=self.k, batch=batch, loop=False)
        out = self.conv(features, edge_index)
        out = out + self.shortcut(features)
        return out


class LitGNN(pl.LightningModule):
    def __init__(self, n_features=8, learning_rate=1.25e-3, k=7,
                 hdf5_file=None, train_idx=None, y_all=None,
                 num_shards=5, batch_size=64,
                 coord_mean=None, coord_std=None,
                 feat_mean=None, feat_std=None):
        super().__init__()
        self.save_hyperparameters(ignore=[
            "train_idx", "y_all",
            "coord_mean", "coord_std", "feat_mean", "feat_std",
        ])
        self.learning_rate = learning_rate
        self.k = k

        # Shard loading state
        self.hdf5_file = hdf5_file
        self.train_idx = train_idx
        self.y_all = y_all
        self.num_shards = num_shards
        self.batch_size = batch_size
        self.coord_mean = coord_mean
        self.coord_std = coord_std
        self.feat_mean = feat_mean
        self.feat_std = feat_std

        # Input projection: raw features -> 32D
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.LayerNorm(32),
            nn.LeakyReLU(),
        )

        # 3 EdgeConv blocks
        self.block1 = ParticleNetEdgeConv(32, 32, k=k)
        self.block2 = ParticleNetEdgeConv(32, 32, k=k)
        self.block3 = ParticleNetEdgeConv(32, 64, k=k)

        # Fusion: cat(block1, block2, block3) = 128 -> 128
        self.fusion = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(),
        )

        # Classifier: 256 = 128 (mean pool) + 128 (max pool)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2),
        )

        self.loss_fn = nn.CrossEntropyLoss()
        self.val_preds = []
        self.val_labels = []

    def forward(self, data):
        coords = data.coords
        x = data.x
        batch = data.batch

        x = self.input_proj(x)

        # Block 1: spatial kNN
        out1 = self.block1(coords, x, batch)
        # Block 2-3: kNN in learned space
        out2 = self.block2(out1, out1, batch)
        out3 = self.block3(out2, out2, batch)

        # Multi-scale fusion
        fused = self.fusion(torch.cat([out1, out2, out3], dim=1))

        # Global pooling
        x_mean = global_mean_pool(fused, batch)
        x_max = global_max_pool(fused, batch)
        pooled = torch.cat([x_mean, x_max], dim=1)

        return self.classifier(pooled)

    def training_step(self, batch, batch_idx):
        out = self.forward(batch)
        loss = self.loss_fn(out, batch.y.squeeze())
        self.log("train/loss", loss, prog_bar=True, batch_size=batch.num_graphs)
        return loss

    def validation_step(self, batch, batch_idx):
        out = self.forward(batch)
        loss = self.loss_fn(out, batch.y.squeeze())
        self.log("val/loss", loss, prog_bar=True, batch_size=batch.num_graphs)

        probs = torch.softmax(out, dim=1)[:, 1]
        self.val_preds.append(probs.detach().cpu())
        self.val_labels.append(batch.y.squeeze().detach().cpu())
        return loss

    def on_validation_epoch_end(self):
        if len(self.val_preds) == 0:
            return

        all_preds = torch.cat(self.val_preds).numpy()
        all_labels = torch.cat(self.val_labels).numpy()

        try:
            auc = roc_auc_score(all_labels, all_preds)
            self.log("val/auc", auc, prog_bar=True)

            if self.logger:
                fpr, tpr, _ = roc_curve(all_labels, all_preds)
                fig, ax = plt.subplots()
                ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
                ax.plot([0, 1], [0, 1], "k--", label="Random")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title(f"ROC Curve (epoch {self.current_epoch})")
                ax.legend()
                self.logger.experiment.add_figure("val/roc_curve", fig, self.current_epoch)
                plt.close(fig)
        except ValueError:
            pass

        self.val_preds.clear()
        self.val_labels.clear()

    def train_dataloader(self):
        import gc
        from torch_geometric.loader import DataLoader
        from task2_gnn.train import load_train_shard

        if hasattr(self, "_train_dataset"):
            del self._train_dataset
            gc.collect()

        shard_num = self.current_epoch % self.num_shards
        self._train_dataset, n_events = load_train_shard(
            self.hdf5_file, self.train_idx, self.y_all,
            shard_num, self.num_shards, self.k,
            coord_mean=self.coord_mean, coord_std=self.coord_std,
            feat_mean=self.feat_mean, feat_std=self.feat_std,
        )
        print(f"  [Shard {shard_num}/{self.num_shards}] Loaded {n_events} training events")
        return DataLoader(self._train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)

    def configure_optimizers(self):
        # AdamW, wd=1e-4 (ParticleNet paper)
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )
        # ReduceLROnPlateau with shard-aware patience:
        #   check_val_every_n_epoch=5 (1 full shard cycle)
        #   patience=2 checks = 2 full cycles = 10 epochs
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/auc",
                "interval": "epoch",
                "frequency": self.num_shards,
                "strict": False,
            },
        }
