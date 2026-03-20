# Learning the Latent Structure with Diffusion Models

ML4SCI GSoC Evaluation Test -- GENIE Project

## Dataset

Quark-gluon jet images from the CMS Open Data Portal.
- 139,306 events, 125x125x3 (ECAL, HCAL, Tracks)
- Binary classification: quark (1) vs gluon (0)
- Split: 80% train, 10% val, 10% test

## Results

| Task | Metric | Value |
|------|--------|-------|
| 1. Autoencoder | Val MSE | ~0.0000 |
| 2. GNN Classifier | Val AUC | 0.799 |
| 3. Diffusion Reconstruction | MSE ratio vs AE (t=200) | 1.041x |
| 3. Diffusion Reconstruction | MSE ratio vs AE (t=500) | 1.216x |

## Task 1: Autoencoder

Convolutional autoencoder with 256D bottleneck.
- Encoder: 4 conv layers (3->32->64->128->256), stride 2, BatchNorm, LeakyReLU
- Decoder: shared trunk + 3 independent channel heads (ECAL, HCAL, Tracks)
- Preprocessing: zero suppression, z-score, outlier clip, min-max to [0,1]
- Training: AdamW 1e-3, ReduceLROnPlateau, sharded loading (5 shards)

```bash
cd task1_autoencoder && python train.py
```

## Task 2: GNN Classifier

ParticleNet-Lite-inspired dynamic graph CNN on image-derived point clouds.
- Jet images converted to point clouds: non-zero pixels become nodes
- Coordinates (dx, dy) for kNN, 8 features (r, log energies, channel fractions) for messages
- 3 EdgeConv blocks with shortcuts, fusion, LayerNorm
- ReduceLROnPlateau with shard-cycle-aware validation (every 5 epochs)

```bash
cd task2_gnn && python train.py
```

## Task 3: Diffusion Reconstruction

Latent diffusion model operating on autoencoder's 256D bottleneck.
- Pipeline: image -> encoder -> z0 -> add noise -> z_t -> predict epsilon -> convert to z0_hat -> decoder -> reconstructed image
- Residual MLP with per-block timestep conditioning (14.3M params)
- Min-SNR weighted epsilon loss (gamma=5)
- Cosine noise schedule, T=1000
- Checkpoint selection by mixed t=200/t=500 image-space MSE

```bash
cd task3_diffusion && python train.py
```

## Setup

```bash
pip install -r requirements.txt
# torch_cluster and torch_scatter may need:
pip install torch_cluster torch_scatter --no-build-isolation
```

Place dataset at `data/quark-gluon_data-set_n139306.hdf5`.
