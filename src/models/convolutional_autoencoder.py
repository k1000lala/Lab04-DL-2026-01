"""Autoencoder convolucional simetrico para reconstruccion de rostros a 64x64.

PARCHE LAB04: el encoder original usaba AdaptiveAvgPool2d((8,8)) que descartaba
la resolucion espacial y el decoder solo emitia 32x32, sin importar image_size.
Esta version usa 3 bloques stride-2 simetricos: 64->32->16->8 en el encoder y
8->16->32->64 en el decoder, de modo que la reconstruccion coincide con la
entrada (64x64) y conserva estructura espacial suficiente para rostros coherentes.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvolutionalAutoencoder(nn.Module):
    """Encoder-decoder convolucional con espacio latente lineal (64x64)."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 128) -> None:
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),           # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),          # 16 -> 8
            nn.ReLU(),
        )
        self.flatten = nn.Flatten()
        self.to_latent = nn.Linear(128 * 8 * 8, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 128 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),         # 8 -> 16
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),          # 16 -> 32
            nn.ReLU(),
            nn.ConvTranspose2d(32, in_channels, 4, stride=2, padding=1), # 32 -> 64
            nn.Tanh(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.flatten(self.encoder_conv(images)))

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        features = self.from_latent(latent).view(latent.size(0), 128, 8, 8)
        return self.decoder(features)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(images))

    def reconstruct_with_noise(self, images: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        latent = self.encode(images)
        if noise_std > 0:
            latent = latent + torch.randn_like(latent) * noise_std
        return self.decode(latent)
