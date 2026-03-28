# Galaxy MNIST VAE

A Variational Autoencoder (VAE) trained on the [Galaxy MNIST](https://huggingface.co/datasets/matthieulel/galaxy_mnist) dataset — 8,000 96×96 RGB images of galaxies across 4 morphological classes (smooth/round, smooth/cigar-shaped, edge-on disk, unbarred spiral).

## Architecture

- **Encoder**: 4 strided Conv2d layers (3→32→64→128→256 channels, each halving spatial resolution) + two linear heads for `mu` and `log_var`
- **Decoder**: linear projection back to 256×6×6, then 4 transposed Conv2d layers upsampling to 3×96×96, sigmoid output
- **Loss**: L1 reconstruction loss + beta-weighted KL divergence (`KL_BETA = 0.05`)

## Training

```bash
python main.py
```

Key hyperparameters in `train_vae()`:

| Parameter | Default | Description |
|---|---|---|
| `latent_dim` | 256 | Latent space dimensionality |
| `n_epochs` | 150 | Training epochs |
| `learning_rate` | 5e-4 | Initial Adam LR |
| `decay` | 0.98 | Exponential LR decay factor |
| `decay_freq` | 5 | Epochs between LR decay steps |

Checkpoints are saved every `n_save` epochs under `galaxy_mnist_checkpoints/`.

## Evaluation

Open `test vae.ipynb` to:
- Plot training/validation loss curves
- Inspect the model architecture
- Compare original images vs. reconstructions
- Visualize the latent space with scatter plots and t-SNE

## Requirements

Python ≥ 3.13. Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```
