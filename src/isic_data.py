"""ISIC 2019 datasets backed by the preprocessed file written by ``prepare_isic.py``.

The whole 64x64 dataset (~310 MB as uint8) is held in memory, so no JPEG decoding
happens during training. The train/val/test split is stored in the file (stratified
by class, grouped by lesion) and is the same for every model and seed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

PathLike = Union[str, Path]
SPLITS = {"train": 0, "val": 1, "test": 2}


class ISIC2019(Dataset):
	"""Returns (image float32 CHW in [0, 1], class index)."""

	def __init__(self, images: np.ndarray, labels: np.ndarray, classes: list[str]) -> None:
		self.images = torch.from_numpy(images)  # uint8, N x H x W x C
		self.labels = torch.from_numpy(labels).long()
		self.classes = classes

	def __len__(self) -> int:
		return len(self.labels)

	def __getitem__(self, index: int):
		x = self.images[index].permute(2, 0, 1).float().div_(255.0)
		return x, self.labels[index]


def get_isic_datasets(file: PathLike) -> Tuple[ISIC2019, ISIC2019, ISIC2019]:
	"""Return the train, validation and test datasets from the preprocessed file."""
	file = Path(file)
	if not file.exists():
		raise FileNotFoundError(f"{file} not found; create it with src/prepare_isic.py")
	data = np.load(file)
	images, labels, split = data["images"], data["labels"], data["split"]
	classes = [str(c) for c in data["classes"]]
	return tuple(ISIC2019(images[split == i], labels[split == i], classes) for i in SPLITS.values())


__all__ = ["ISIC2019", "get_isic_datasets"]
