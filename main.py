import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms

from vae.train import train_vae
from vae.vae import VAE

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint_path = 'galaxy_mnist_checkpoints/'

batch_size = 128

image_transforms = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize((96, 96)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
    ]
)


print(f"Running on {device}")


def transforms(examples):
    return {
        'pixel_values': [image_transforms(image) for image in examples.pop("image")]
    }


def train_galaxy_mnist():
    train_dataset = load_dataset('matthieulel/galaxy_mnist', split='train').with_format(
        'torch', device=device
    )
    test_dataset = load_dataset('matthieulel/galaxy_mnist', split='test').with_format(
        'torch', device=device
    )

    train_dataset.set_transform(transforms)
    test_dataset.set_transform(transforms)

    train_data = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=12,
    )  # **dloader_kwargs)
    val_data = DataLoader(
        test_dataset, batch_size=batch_size, pin_memory=True, num_workers=12
    )  # **dloader_kwargs)

    vae = VAE(latent_dim=64).to(device)

    _, train_loss, val_loss = train_vae(
        vae, train_data, val_data, n_save=10, checkpoint_path=checkpoint_path
    )

    np.savez("train_loss.npz", train_loss=train_loss, val_loss=val_loss)


if __name__ == "__main__":
    train_galaxy_mnist()
