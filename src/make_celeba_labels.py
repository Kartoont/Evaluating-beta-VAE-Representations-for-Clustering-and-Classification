"""Build the CelebA label file that belongs to the saved latents (numpy only, no torch).

The latents of every run are stored in the order of the lines of list_eval_partition.txt
(per split), which is the same for all runs. So one label file is enough for all models.

Writes, per split s in {train, val, test}:
    s_files   (N,)     image file names, in latent order
    s_attrs   (N, 40)  all CelebA attributes as 0/1
    s_joint   (N,)     joint class of the selected attributes (first attribute = most significant bit)
and: attr_names (40,), selected (k,), joint_names (2**k,)

Example::

    python src/make_celeba_labels.py --partition $VSC_DATA/list_eval_partition.txt \
        --attrs $VSC_DATA/list_attr_celeba.txt --out $VSC_DATA/celeba_labels.npz
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def read_partition(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"Malformed partition entry on line {line_number}")
            out[SPLITS[int(fields[1])]].append(fields[0])
    return out


def read_attributes(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with path.open(encoding="utf-8") as f:
        f.readline()  # number of images
        names = f.readline().split()
        rows = {}
        for line in f:
            fields = line.split()
            if len(fields) == len(names) + 1:
                rows[fields[0]] = (
                    np.array(fields[1:], dtype=np.int8) + 1
                ) // 2  # {-1, 1} -> {0, 1}
    return names, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--partition", type=Path, required=True)
    p.add_argument(
        "--attrs",
        type=Path,
        required=True,
        help="list_attr_celeba.txt (whitespace separated)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selected", nargs="+", default=["Male", "Smiling", "Eyeglasses"])
    a = p.parse_args()

    names, rows = read_attributes(a.attrs)
    missing_names = [s for s in a.selected if s not in names]
    if missing_names:
        raise SystemExit(f"Unknown attributes {missing_names}; available: {names}")
    sel_idx = [names.index(s) for s in a.selected]
    weights = 2 ** np.arange(len(sel_idx) - 1, -1, -1)
    joint_names = [
        "+".join(f"{n}={b}" for n, b in zip(a.selected, bits))
        for bits in itertools.product((0, 1), repeat=len(sel_idx))
    ]

    out = {
        "attr_names": np.array(names),
        "selected": np.array(a.selected),
        "joint_names": np.array(joint_names),
    }
    for split, files in read_partition(a.partition).items():
        absent = [f for f in files if f not in rows]
        if absent:
            raise SystemExit(
                f"{len(absent)} images of split {split} have no attributes, e.g. {absent[:3]}"
            )
        attrs = np.stack([rows[f] for f in files])
        joint = (attrs[:, sel_idx] * weights).sum(axis=1)
        out[f"{split}_files"], out[f"{split}_attrs"], out[f"{split}_joint"] = (
            np.array(files),
            attrs.astype(np.uint8),
            joint,
        )
        rates = {n: f"{attrs[:, i].mean():.3f}" for n, i in zip(a.selected, sel_idx)}
        print(f"{split}: {len(files)} images | positive rate {rates}")
        if split == "train":
            counts = np.bincount(joint, minlength=len(joint_names))
            print("  joint classes (train):")
            for name, c in zip(joint_names, counts):
                print(f"    {name:<40} {c:>7}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
