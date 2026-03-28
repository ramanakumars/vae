import os

import torch
from tqdm.notebook import tqdm
from torch.utils.data import DataLoader

from .vae import VAE

KL_BETA = 0.05  # weight applied to the KL term relative to the reconstruction loss


def vae_loss(
    recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor
) -> torch.Tensor:
    """Compute the VAE loss: L1 reconstruction loss + beta-weighted KL divergence.

    The KL term is the closed-form divergence between the approximate posterior
    ``N(mu, exp(log_var))`` and the standard normal prior ``N(0, I)``.

    Args:
        recon: Reconstructed image, shape ``(B, C, H, W)``.
        x: Original image, shape ``(B, C, H, W)``.
        mu: Encoder mean, shape ``(B, latent_dim)``.
        log_var: Encoder log-variance, shape ``(B, latent_dim)``.

    Returns:
        Scalar loss value.
    """
    recon_loss = torch.abs(recon - x).sum()
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + KL_BETA * kl_loss


def train_vae(
    model: VAE,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    n_epochs: int = 150,
    learning_rate: float = 5e-4,
    decay: float = 0.98,
    decay_freq: int = 5,
    n_save: int | None = None,
    checkpoint_path: str = "checkpoints/",
) -> VAE:
    """Train a VAE with Adam and exponential learning rate decay.

    Args:
        model: VAE instance to train (must already be on the target device).
        train_dataloader: DataLoader yielding batches with a ``'pixel_values'`` key.
        val_dataloader: DataLoader for validation, same format as ``train_dataloader``.
        n_epochs: Total number of training epochs.
        learning_rate: Initial Adam learning rate.
        decay: Multiplicative LR decay factor (``gamma``) applied every ``decay_freq`` epochs.
        decay_freq: How often (in epochs) to step the LR scheduler.
        n_save: If set, save a checkpoint every ``n_save`` epochs.
        checkpoint_path: Directory in which checkpoints are written.

    Returns:
        Tuple of ``(model, train_loss, val_loss)`` where the loss lists contain one
        cumulative loss value per epoch.
    """
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=decay)

    train_loss = []
    val_loss = []

    for epoch in tqdm(
        range(1, n_epochs + 1), position=0, leave=True, desc="Epoch", dynamic_ncols=True
    ):
        model.train()
        train_loss_i = 0.0
        with tqdm(
            train_dataloader,
            desc="Training",
            position=1,
            leave=False,
            dynamic_ncols=True,
        ) as pbar:
            for x in pbar:
                pixel_values = x['pixel_values'].to(device)
                optimizer.zero_grad()
                recon, mu, log_var = model(pixel_values)
                loss = vae_loss(recon, pixel_values, mu, log_var)
                loss.backward()
                optimizer.step()
                train_loss_i += loss.item()
                pbar.set_postfix_str(f"Loss: {train_loss_i:.3e}")

        model.eval()
        val_loss_i = 0.0
        with torch.no_grad():
            for x in tqdm(
                val_dataloader,
                desc="Validating",
                position=1,
                leave=False,
                dynamic_ncols=True,
            ):
                pixel_values = x['pixel_values'].to(device)
                recon, mu, log_var = model(pixel_values)
                val_loss_i += vae_loss(recon, pixel_values, mu, log_var).item()

        train_loss.append(train_loss_i)
        val_loss.append(val_loss_i)

        if epoch % decay_freq == 0:
            scheduler.step()

        if n_save is not None and epoch % n_save == 0:
            os.makedirs(checkpoint_path, exist_ok=True)
            ckpt_file = os.path.join(checkpoint_path, f"vae_epoch_{epoch}.pt")
            torch.save(model.state_dict(), ckpt_file)

    return model, train_loss, val_loss
