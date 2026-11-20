"""Dataset helpers for the project.

At present this module focuses on CelebA.  CelebA's official partition file is
used verbatim, so no random split (and consequently no data leakage) is
introduced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PathLike = Union[str, Path]
IMAGE_SIZE = 64


class CelebA(Dataset):
	"""CelebA split selected from ``list_eval_partition.txt``.

	Parameters
	----------
	root:
		CelebA directory.  It may either contain ``img_align_celeba`` and
		``list_eval_partition.txt`` directly, or be the directory containing
		those files in the usual CelebA layout.
	split:
		One of ``"train"``, ``"val"`` or ``"test"`` (or 0, 1 or 2).
	image_size:
		Images are resized to 64x64.  The argument is retained for API
		compatibility and must remain 64.
	transform:
		Optional callable applied after resizing.  If omitted, a float tensor
		in CHW format with values in [0, 1] is returned.
	attr_file:
		Optional ``list_attr_celeba.txt``.  When supplied, the sample target
		is a tensor containing the 40 CelebA attributes in {-1, 1}.
	"""

	_SPLITS = {"train": 0, "val": 1, "test": 2, 0: 0, 1: 1, 2: 2}

	def __init__(
		self,
		root: PathLike,
		split: Union[str, int],
		image_size: int = 64,
		transform: Optional[Callable] = None,
		attr_file: Optional[PathLike] = None,
	) -> None:
		self.root = Path(root)
		self.split = split
		self.image_size = int(image_size)
		self.transform = transform
		if self.image_size <= 0:
			raise ValueError("image_size must be positive")
		if self.image_size != IMAGE_SIZE:
			raise ValueError("image_size must be 64")
		if split not in self._SPLITS:
			raise ValueError("split must be 'train', 'val', or 'test'")

		self.image_dir = self._find(self.root, "img_align_celeba")
		self.partition_file = self._find(self.root, "list_eval_partition.txt")
		self.attr_file = (
			Path(attr_file) if attr_file is not None else self._optional_find(self.root, "list_attr_celeba.txt")
		)

		self.samples = self._read_partition()
		self.attributes = self._read_attributes() if self.attr_file else {}

	@staticmethod
	def _find(root: Path, name: str) -> Path:
		project_data = Path(__file__).resolve().parent.parent / "data" / "CelebA"
		candidates = [
			root / name,
			root / "CelebA" / name,
			root / "Anno" / name,
			project_data / name,
		]
		for candidate in candidates:
			if candidate.exists():
				return candidate
		raise FileNotFoundError(f"Could not find {name!r} below {root}")

	@staticmethod
	def _optional_find(root: Path, name: str) -> Optional[Path]:
		try:
			return CelebA._find(root, name)
		except FileNotFoundError:
			return None

	def _read_partition(self):
		selected = self._SPLITS[self.split]
		samples = []
		with self.partition_file.open(encoding="utf-8") as file:
			for line_number, line in enumerate(file, 1):
				fields = line.split()
				if len(fields) != 2:
					raise ValueError(f"Malformed partition entry on line {line_number}")
				filename, partition = fields
				if int(partition) == selected:
					samples.append(filename)
		if not samples:
			raise ValueError(f"No CelebA images found for split {self.split!r}")
		return samples

	def _read_attributes(self) -> Dict[str, torch.Tensor]:
		with self.attr_file.open(encoding="utf-8") as file:
			file.readline()  # number of images
			names = file.readline().split()
			attributes = {}
			for line in file:
				fields = line.split()
				if len(fields) != len(names) + 1:
					continue
				attributes[fields[0]] = torch.tensor([int(value) for value in fields[1:]], dtype=torch.int8)
		return attributes

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, index: int):
		filename = self.samples[index]
		with Image.open(self.image_dir / filename) as image:
            image = image.convert("RGB").crop((15, 35, 163, 183)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

		if self.transform is not None:
			image = self.transform(image)
		else:
			image = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0

		if self.attributes:
			return image, self.attributes[filename]
		return image


def get_celeba_datasets(
	root: PathLike,
	image_size: int = IMAGE_SIZE,
	transform: Optional[Callable] = None,
	attr_file: Optional[PathLike] = None,
) -> Tuple[CelebA, CelebA, CelebA]:
	"""Return the official CelebA train, validation and test datasets."""
	return tuple(
		CelebA(root, split, image_size=image_size, transform=transform, attr_file=attr_file)
		for split in ("train", "val", "test")
	)


__all__ = ["CelebA", "get_celeba_datasets"]

# Print first 5 resized images from the CelebA dataset for each split (train, val, test)
if __name__ == "__main__":
	import matplotlib.pyplot as plt

	root_dir = "../data/CelebA"  # Replace with the actual path to the CelebA dataset
	datasets = get_celeba_datasets(root_dir)

	for split_name, dataset in zip(["train", "val", "test"], datasets):
		print(f"Displaying first 5 images from {split_name} split:")
		plt.figure(figsize=(15, 3))
		for i in range(5):
			image, _ = dataset[i] if dataset.attributes else (dataset[i], None)
			plt.subplot(1, 5, i + 1)
			plt.imshow(image.permute(1, 2, 0).numpy())
			plt.axis('off')
		plt.show()
