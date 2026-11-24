"""One-time preprocessing of ISIC 2019 into a single compact file.

Reads the images straight from a directory, a .zip or a .tar(.gz) (nothing has to be
extracted), centre-crops each image to a square, resizes it to 64x64 and writes:

    images      uint8  (N, 64, 64, 3)
    labels      int64  (N,)            index into `classes`
    split       int8   (N,)            0 = train, 1 = val, 2 = test
    names       str    (N,)            ISIC image ids
    lesion_ids  str    (N,)            lesion id (or the image id if none is known)
    classes     str    (8,)            class names

The split is stratified by class and *grouped by lesion*: all images of a lesion end
up in the same split. It depends only on --split_seed, so it is identical for every
model and every training seed.

Needs only numpy + Pillow (no torch). Example::

    python src/prepare_isic.py --images $VSC_DATA/ISIC_2019_Training_Input.zip \
        --labels $VSC_DATA/ISIC_2019_Training_GroundTruth.csv \
        --metadata $VSC_DATA/ISIC_2019_Training_Metadata.csv \
        --out $VSC_DATA/isic2019_64.npz
"""

from __future__ import annotations

import argparse
import csv
import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 64


def iter_images(src: Path):
	"""Yield (image_id, jpeg_bytes) from a directory, zip or tar(.gz)."""
	if src.is_dir():
		for p in sorted(src.rglob("*")):
			if p.suffix.lower() in (".jpg", ".jpeg"):
				yield p.stem, p.read_bytes()
	elif zipfile.is_zipfile(src):
		with zipfile.ZipFile(src) as z:
			for n in sorted(z.namelist()):
				if n.lower().endswith((".jpg", ".jpeg")):
					yield Path(n).stem, z.read(n)
	else:
		with tarfile.open(src) as t:
			for m in t:
				if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg")):
					yield Path(m.name).stem, t.extractfile(m).read()


def preprocess(data: bytes) -> np.ndarray:
	"""Centre-crop to a square, then resize to 64x64 (bilinear)."""
	img = Image.open(io.BytesIO(data))
	try:
		img.draft("RGB", (4 * SIZE, 4 * SIZE))  # fast JPEG decoding of huge images; stays >= 256 px
	except Exception:
		pass
	img = img.convert("RGB")
	w, h = img.size
	s = min(w, h)
	left, top = (w - s) // 2, (h - s) // 2
	img = img.crop((left, top, left + s, top + s)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
	return np.asarray(img, dtype=np.uint8)


def read_labels(path: Path) -> tuple[list[str], dict[str, int]]:
	"""Ground-truth csv (image, MEL, NV, ..., UNK) -> class names and {image: class index}."""
	with path.open(newline="") as f:
		reader = csv.DictReader(f)
		classes = [c for c in reader.fieldnames if c not in ("image", "UNK")]
		labels, skipped = {}, 0
		for row in reader:
			vals = [float(row[c]) for c in classes]
			if max(vals) < 0.5:  # no known class (UNK) -> not usable
				skipped += 1
				continue
			labels[row["image"]] = int(np.argmax(vals))
	print(f"classes: {classes} | labelled images: {len(labels)} | skipped (no class): {skipped}")
	return classes, labels


def read_lesion_ids(path: Path | None) -> dict[str, str]:
	if path is None:
		return {}
	with path.open(newline="") as f:
		return {r["image"]: (r.get("lesion_id") or "").strip() for r in csv.DictReader(f)}


def grouped_stratified_split(labels: np.ndarray, groups: np.ndarray, fractions=(0.70, 0.15, 0.15),
							 seed: int = 0) -> np.ndarray:
	"""Class-stratified split in which every group (lesion) stays in a single split."""
	rng = np.random.default_rng(seed)
	_, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
	sizes = np.bincount(inverse)
	group_class = labels[first]  # a lesion takes the class of its first image
	bounds = np.cumsum(fractions)[:-1]
	group_split = np.full(len(first), -1, dtype=np.int8)
	for c in np.unique(labels):
		idx = np.flatnonzero(group_class == c)
		rng.shuffle(idx)
		cum = np.cumsum(sizes[idx]) / sizes[idx].sum()  # cumulative share of this class's images
		group_split[idx] = np.minimum(np.searchsorted(bounds, cum - 1e-12, side="left"), 2)
	assert (group_split >= 0).all()
	return group_split[inverse]


def main() -> None:
	p = argparse.ArgumentParser()
	p.add_argument("--images", type=Path, required=True, help="directory, .zip or .tar(.gz) with the training jpgs")
	p.add_argument("--labels", type=Path, required=True, help="ISIC_2019_Training_GroundTruth.csv")
	p.add_argument("--metadata", type=Path, default=None, help="ISIC_2019_Training_Metadata.csv (lesion ids)")
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--split_seed", type=int, default=0)
	p.add_argument("--allow_no_lesion_ids", action="store_true",
				   help="proceed without metadata (every image its own group -> possible leakage!)")
	a = p.parse_args()
	if a.metadata is None and not a.allow_no_lesion_ids:
		raise SystemExit("Provide --metadata (lesion ids) to avoid leakage, or pass --allow_no_lesion_ids.")

	classes, label_of = read_labels(a.labels)
	lesion_of = read_lesion_ids(a.metadata)

	images: dict[str, np.ndarray] = {}
	for i, (name, data) in enumerate(iter_images(a.images)):
		if name in label_of:
			images[name] = preprocess(data)
		if (i + 1) % 2000 == 0:
			print(f"  processed {i + 1} files", flush=True)
	names = sorted(images)
	missing = len(label_of) - len(names)
	print(f"images found for {len(names)} / {len(label_of)} labelled ids (missing: {missing})")
	if not names:
		raise SystemExit("No images matched the ground-truth ids; check --images and --labels.")

	x = np.stack([images[n] for n in names])
	y = np.array([label_of[n] for n in names], dtype=np.int64)
	lesion = np.array([lesion_of.get(n) or n for n in names])  # missing lesion id -> its own group
	split = grouped_stratified_split(y, lesion, seed=a.split_seed)

	parts = [set(lesion[split == i]) for i in (0, 1, 2)]  # sanity: no lesion in two splits
	assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), "a lesion spans several splits"

	print("\nsplit sizes:", {n: int((split == i).sum()) for i, n in enumerate(("train", "val", "test"))})
	print(f"{'class':>6} {'train':>7} {'val':>6} {'test':>6}")
	for ci, cname in enumerate(classes):
		print(f"{cname:>6} " + " ".join(f"{int(((y == ci) & (split == s)).sum()):>6}" for s in (0, 1, 2)))

	a.out.parent.mkdir(parents=True, exist_ok=True)
	np.savez_compressed(a.out, images=x, labels=y, split=split, names=np.array(names),
						lesion_ids=lesion, classes=np.array(classes))
	print(f"\nwrote {a.out} ({a.out.stat().st_size / 1e6:.0f} MB), images {x.shape}")


if __name__ == "__main__":
	main()
