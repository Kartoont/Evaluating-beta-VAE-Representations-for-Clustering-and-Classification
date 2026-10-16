"""Train a small fully connected autoencoder on MNIST.

The encoder maps each 28x28 image to a low-dimensional latent vector.  The
decoder reconstructs the image from that vector.  The saved encoder can later
be reused for clustering or classification experiments.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class Autoencoder(nn.Module):
    """A fully connected autoencoder for 28x28 grayscale images."""

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent).view(-1, 1, 28, 28)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(images))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_reconstructions(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    output_path: Path,
    count: int = 8,
) -> None:
    count = min(count, len(originals))
    figure, axes = plt.subplots(2, count, figsize=(1.8 * count, 4))
    for index in range(count):
        axes[0, index].imshow(originals[index, 0].cpu(), cmap="gray")
        axes[1, index].imshow(reconstructions[index, 0].cpu(), cmap="gray")
        axes[0, index].axis("off")
        axes[1, index].axis("off")
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstructed")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def train_one_epoch(
    model: Autoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for images, _ in loader:
        images = images.to(device)
        optimizer.zero_grad()
        reconstructions = model(images)
        loss = nn.functional.mse_loss(reconstructions, images)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
        total_examples += len(images)
    return total_loss / total_examples


@torch.no_grad()
def evaluate(
    model: Autoencoder,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    first_images = None
    first_reconstructions = None
    for images, _ in loader:
        images = images.to(device)
        reconstructions = model(images)
        total_loss += nn.functional.mse_loss(
            reconstructions, images, reduction="sum"
        ).item()
        total_examples += images.numel()
        if first_images is None:
            first_images = images[:8].cpu()
            first_reconstructions = reconstructions[:8].cpu()
    if first_images is None or first_reconstructions is None:
        raise RuntimeError("The evaluation data loader is empty.")
    return total_loss / total_examples, first_images, first_reconstructions


def save_latent_representations(
    model: Autoencoder,
    loader: DataLoader,
    device: torch.device,
    output_path: Path,
) -> None:
    model.eval()
    representations = []
    labels = []
    with torch.no_grad():
        for images, batch_labels in loader:
            representations.append(model.encode(images.to(device)).cpu())
            labels.append(batch_labels)
    torch.save(
        {"representations": torch.cat(representations), "labels": torch.cat(labels)},
        output_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.latent_dim < 1:
        raise ValueError("epochs, batch-size, and latent-dim must be positive.")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.ToTensor()
    train_data = datasets.MNIST(
        root=args.data_dir, train=True, download=True, transform=transform
    )
    test_data = datasets.MNIST(
        root=args.data_dir, train=False, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = Autoencoder(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        test_loss, originals, reconstructions = evaluate(model, test_loader, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train MSE: {train_loss:.6f} | test MSE: {test_loss:.6f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "latent_dim": args.latent_dim,
            "seed": args.seed,
        },
        args.output_dir / "mnist_autoencoder.pt",
    )
    plot_reconstructions(
        originals,
        reconstructions,
        args.output_dir / "reconstructions.png",
    )
    save_latent_representations(
        model,
        test_loader,
        device,
        args.output_dir / "mnist_test_latents.pt",
    )
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
