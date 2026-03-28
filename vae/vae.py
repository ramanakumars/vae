import torch
import torch.nn as nn

from vae.models import CNNDecoder, CNNEncoder


class VAE(nn.Module):
    """Variational Autoencoder with a CNN encoder/decoder pair.

    Args:
        latent_dim: Dimensionality of the latent space ``z``.
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.encoder = CNNEncoder(latent_dim)
        self.decoder = CNNDecoder(latent_dim)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Sample ``z`` from ``N(mu, exp(log_var))`` using the reparameterization trick.

        Multiplying a unit Gaussian sample by the std keeps the operation differentiable
        with respect to ``mu`` and ``log_var``.

        Args:
            mu: Mean of the approximate posterior, shape ``(B, latent_dim)``.
            log_var: Log-variance of the approximate posterior, shape ``(B, latent_dim)``.

        Returns:
            Sampled latent vector of shape ``(B, latent_dim)``.
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, sample, and decode in one pass.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Tuple of ``(recon, mu, log_var)`` where ``recon`` is the reconstructed image
            of shape ``(B, 3, H, W)``, and ``mu`` / ``log_var`` are the encoder outputs
            of shape ``(B, latent_dim)`` needed for the KL loss term.
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decoder(z)
        return recon, mu, log_var

