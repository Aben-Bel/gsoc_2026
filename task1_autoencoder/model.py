"""
Task 1: Convolutional autoencoder for quark/gluon jet image reconstruction.

Architecture:
  Encoder: 3->32->64->128->256 conv layers (stride=2), flatten, linear to bottleneck.
  Decoder (shared): reverse of encoder with ConvTranspose2d.
  Decoder (separate): shared trunk + 3 independent channel heads (ECAL, HCAL, Tracks).

Preprocessing modes:
  "standard": Sigmoid output, standard per-channel MSE (targets in [0, 1])
  "manual":   ReLU output, weighted MSE (targets in [0, inf) after log1p)
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl


class Encoder(nn.Module):
    """Conv encoder: spatial 128->64->32->16->8, channels 3->32->64->128->256."""

    def __init__(self, bottleneck_size=256):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(),
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(256 * 8 * 8, bottleneck_size)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.flatten(x)
        return self.fc(x)


def _get_output_activation(preprocessing):
    """Return final activation based on preprocessing pipeline.

    'standard': Sigmoid (targets in [0, 1] after min-max scaling).
    'manual':   ReLU (targets in [0, inf) after log1p normalization).
    """
    if preprocessing == "standard":
        return nn.Sigmoid()
    return nn.ReLU()


class Decoder(nn.Module):
    """Single shared decoder for all 3 channels."""

    def __init__(self, bottleneck_size=256, preprocessing="manual"):
        super().__init__()
        self.fc = nn.Linear(bottleneck_size, 256 * 8 * 8)
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
        )
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
        )
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
        )
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            _get_output_activation(preprocessing),
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 256, 8, 8)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x = self.deconv3(x)
        return self.deconv4(x)


class ChannelHead(nn.Module):
    """One decoder head for a single channel. (batch, 32, 64, 64) -> (batch, 1, 128, 128)."""

    def __init__(self, preprocessing="manual"):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            _get_output_activation(preprocessing),
        )

    def forward(self, x):
        return self.deconv(x)


class SeparateDecoder(nn.Module):
    """Shared trunk + 3 independent channel heads.

    Flow:
        bottleneck -> Linear -> reshape (256, 8, 8)
        -> trunk: 256->128 (8->16), 128->64 (16->32), 64->32 (32->64)
        -> ECAL head: 32->1 (64->128)
        -> HCAL head: 32->1 (64->128)
        -> Tracks head: 32->1 (64->128)
        -> concatenate -> (3, 128, 128)
    """

    def __init__(self, bottleneck_size=256, preprocessing="manual"):
        super().__init__()
        self.fc = nn.Linear(bottleneck_size, 256 * 8 * 8)
        self.trunk = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
        )
        self.ecal_head = ChannelHead(preprocessing)
        self.hcal_head = ChannelHead(preprocessing)
        self.tracks_head = ChannelHead(preprocessing)

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 256, 8, 8)
        x = self.trunk(x)
        ecal = self.ecal_head(x)
        hcal = self.hcal_head(x)
        tracks = self.tracks_head(x)
        return torch.cat([ecal, hcal, tracks], dim=1)


class LitAutoencoder(pl.LightningModule):
    def __init__(self, bottleneck_size=256, learning_rate=1e-3, weight_nonzero=64,
                 separate_decoders=False, preprocessing="manual"):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = Encoder(bottleneck_size)
        if separate_decoders:
            self.decoder = SeparateDecoder(bottleneck_size, preprocessing)
        else:
            self.decoder = Decoder(bottleneck_size, preprocessing)
        self.learning_rate = learning_rate

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

    def weighted_mse_loss(self, pred, target):
        """Per-channel MSE loss. Weighted for 'manual' preprocessing to handle sparsity."""
        preprocessing = self.hparams.preprocessing
        channel_losses = []
        for c in range(pred.shape[1]):
            squared_errors = (pred[:, c] - target[:, c]) ** 2
            if preprocessing == "manual":
                w = float(self.hparams.weight_nonzero)
                weights = torch.where(target[:, c] > 1e-6, w, 1.0)
                channel_losses.append((squared_errors * weights).mean())
            else:
                channel_losses.append(squared_errors.mean())
        return sum(channel_losses) / len(channel_losses)

    def training_step(self, batch, batch_idx):
        images, _ = batch
        reconstructions = self.forward(images)
        loss = self.weighted_mse_loss(reconstructions, images)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, _ = batch
        reconstructions = self.forward(images)
        loss = self.weighted_mse_loss(reconstructions, images)
        self.log("val/loss", loss, prog_bar=True)

        if batch_idx == 0 and self.logger:
            n = min(4, images.size(0))
            channel_names = ["ECAL", "HCAL", "Tracks"]
            for c, name in enumerate(channel_names):
                orig = images[:n, c : c + 1]
                recon = reconstructions[:n, c : c + 1]
                vmax = orig.max()
                if vmax > 0:
                    orig = orig / vmax
                    recon = recon.clamp(0, vmax) / vmax
                comparison = torch.cat([orig, recon], dim=0)
                grid = torch.nn.functional.pad(comparison, (1, 1, 1, 1), value=0.5)
                self.logger.experiment.add_images(
                    f"val/{name}_orig_vs_recon", grid, self.current_epoch
                )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
        }
