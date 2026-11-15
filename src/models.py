"""Convolutional (beta-)VAE and a plain autoencoder baseline for 64x64 images."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn


class Encoder(nn.Module):
	"""Maps a 64x64 image to the mean and log variance of q(z | x)."""

	def __init__(self, in_ch: int = 3, latent_dim: int = 32) -> None:
		super().__init__()
		chs = [in_ch, 32, 64, 128, 256]  # 64 -> 32 -> 16 -> 8 -> 4
		layers: list[nn.Module] = []
		for a, b in zip(chs[:-1], chs[1:]):
			layers += [nn.Conv2d(a, b, 4, 2, 1), nn.ReLU()]
		self.backbone = nn.Sequential(*layers, nn.Flatten())
		self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
		self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

	def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
		h = self.backbone(x)
		return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)


class Decoder(nn.Module):
	"""Maps a latent vector back to a 64x64 image (linear output layer)."""

	def __init__(self, out_ch: int = 3, latent_dim: int = 32) -> None:
		super().__init__()
		self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
		chs = [256, 128, 64, 32, out_ch]  # 4 -> 8 -> 16 -> 32 -> 64
		layers: list[nn.Module] = []
		for a, b in zip(chs[:-1], chs[1:]):
			layers += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.ReLU()]
		layers.pop()  # no activation after the last layer
		self.net = nn.Sequential(*layers)

	def forward(self, z: Tensor) -> Tensor:
		return self.net(self.fc(z).view(-1, 256, 4, 4))


class VAE(nn.Module):
	"""Convolutional beta-VAE with a Gaussian (squared-error) decoder.

	Loss = sum of squared errors per image + beta * KL, averaged over the batch,
	so reconstruction and KL are on the same (per-sample, summed) scale.
	"""

	def __init__(self, in_ch: int = 3, latent_dim: int = 32, beta: float = 1.0) -> None:
		super().__init__()
		if beta < 0:
			raise ValueError("beta must be non-negative")
		self.in_ch, self.latent_dim, self.beta = in_ch, latent_dim, beta
		self.encoder = Encoder(in_ch, latent_dim)
		self.decoder = Decoder(in_ch, latent_dim)

	@staticmethod
	def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
		return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

	def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
		return self.encoder(x)

	def decode(self, z: Tensor) -> Tensor:
		return self.decoder(z)

	def forward(self, x: Tensor) -> Dict[str, Tensor]:
		mu, logvar = self.encode(x)
		z = self.reparameterize(mu, logvar)
		return {"reconstruction": self.decode(z), "z": z, "mu": mu, "logvar": logvar}

	def loss(self, x: Tensor, output: Dict[str, Tensor]) -> Dict[str, Tensor]:
		recon = (output["reconstruction"] - x).pow(2).flatten(1).sum(dim=1).mean()
		kl_per_dim = -0.5 * (1 + output["logvar"] - output["mu"].pow(2) - output["logvar"].exp())
		kl = kl_per_dim.sum(dim=1).mean()
		return {
			"loss": recon + self.beta * kl,
			"reconstruction": recon,
			"kl": kl,
			"kl_per_dim": kl_per_dim.mean(dim=0).detach(),
		}


class Autoencoder(VAE):
	"""Deterministic baseline: same architecture, z = mu, no KL term."""

	def __init__(self, in_ch: int = 3, latent_dim: int = 32) -> None:
		super().__init__(in_ch, latent_dim, beta=0.0)

	def forward(self, x: Tensor) -> Dict[str, Tensor]:
		mu, logvar = self.encode(x)
		return {"reconstruction": self.decode(mu), "z": mu, "mu": mu, "logvar": logvar}

	def loss(self, x: Tensor, output: Dict[str, Tensor]) -> Dict[str, Tensor]:
		recon = (output["reconstruction"] - x).pow(2).flatten(1).sum(dim=1).mean()
		zeros = torch.zeros(self.latent_dim, device=x.device)
		return {"loss": recon, "reconstruction": recon, "kl": torch.zeros((), device=x.device),
				"kl_per_dim": zeros}


BetaVAE = VAE  # backwards-compatible name


def build_model(kind: str, in_ch: int, latent_dim: int, beta: float = 1.0) -> VAE:
	if kind == "vae":
		return VAE(in_ch, latent_dim, beta)
	if kind == "ae":
		return Autoencoder(in_ch, latent_dim)
	raise ValueError(f"unknown model kind {kind!r}")
