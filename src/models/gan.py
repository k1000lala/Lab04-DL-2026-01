"""DCGAN para uso didactico, corregido a 64x64.

PARCHE LAB04: el generador original emitia 128x128 (6 bloques ConvTranspose2d),
pero las imagenes reales ahora son 64x64 (preprocessing.image_size=[64,64]).
El discriminador usa AdaptiveAvgPool2d((1,1)), de modo que aceptaba ambos
tamanos sin error, pero comparaba reales 64x64 contra falsas 128x128: el
gradiente del generador era inutil y solo producia ruido. Aqui el generador
se reduce a 5 bloques (1->4->8->16->32->64) para que la salida coincida con
las imagenes reales.
"""

from __future__ import annotations

from torch import nn


class DCGANGenerator(nn.Module):
    """Genera imagenes 64x64 desde ruido latente."""

    def __init__(self, latent_dim: int = 100, out_channels: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, 4, 1, 0, bias=False),  # 1 -> 4
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),         # 4 -> 8
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),          # 8 -> 16
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),           # 16 -> 32
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, out_channels, 4, 2, 1, bias=False), # 32 -> 64
            nn.Tanh(),
        )

    def forward(self, noise):
        return self.net(noise)


class DCGANDiscriminator(nn.Module):
    """Distingue imagenes reales de generadas."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(512, 1, 1, 1, 0, bias=False),
        )

    def forward(self, images):
        return self.net(images).view(-1)
