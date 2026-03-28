import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    """Convolutional encoder that maps an input image to the parameters of a diagonal Gaussian.

    Four strided conv layers (each halving spatial resolution) reduce a 3×96×96 image to a
    256×6×6 feature map, which is flattened and projected to ``mu`` and ``log_var`` vectors of
    size ``latent_dim``.
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.InstanceNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(256 * 6 * 6, latent_dim)
        self.fc_log_var = nn.Linear(256 * 6 * 6, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mu, log_var)`` for the input batch.

        Args:
            x: Image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Tuple of ``(mu, log_var)``, each of shape ``(B, latent_dim)``.
        """
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_log_var(h)


class CNNDecoder(nn.Module):
    """Convolutional decoder that maps a latent vector back to a reconstructed image.

    A linear layer projects the latent vector to a 256×6×6 feature map, which is then
    upsampled through four transposed conv layers back to 3×96×96. A final sigmoid
    activation constrains pixel values to ``[0, 1]``.
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 6 * 6)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.InstanceNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 4, kernel_size=4, stride=2, padding=1),  # 32 -> 64
            nn.Conv2d(4, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a batch of latent vectors to reconstructed images.

        Args:
            z: Latent tensor of shape ``(B, latent_dim)``.

        Returns:
            Reconstructed image tensor of shape ``(B, 3, 96, 96)`` with values in ``[0, 1]``.
        """
        h = self.fc(z).view(-1, 256, 6, 6)
        return self.deconv(h)
