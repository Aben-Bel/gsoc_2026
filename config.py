"""Shared configuration for all tasks."""

HDF5_FILE = "data/quark-gluon_data-set_n139306.hdf5"
SEED = 42
VAL_SPLIT = 0.1

# Autoencoder preprocessing (standard 4-step pipeline)
PREPROCESSING = "standard"
ZSCORE_MEANS = [0.00007841, 0.00004639, 0.00002395]
ZSCORE_STDS = [0.00387576, 0.00210728, 0.00050966]
ZERO_SUPPRESSION_THRESHOLD = 1e-3
OUTLIER_CLIP_SIGMA = 500
