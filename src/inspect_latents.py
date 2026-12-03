"""Check the saved latents of all runs under a runs folder (numpy only, no torch).

    python src/inspect_latents.py $VSC_DATA/runs/celeba
    python src/inspect_latents.py $VSC_DATA/runs/isic --labels-expected

Prints one row per run and flags missing files, NaNs, inconsistent split sizes and
runs whose latents have no labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--labels-expected",
        action="store_true",
        help="flag runs whose latents carry no labels",
    )
    a = p.parse_args()

    runs = sorted(d for d in a.root.iterdir() if d.is_dir())
    print(f"{len(runs)} run folders in {a.root}\n")
    print(
        f"{'run':<24} {'n_train':>8} {'n_val':>7} {'n_test':>7} {'dim':>4} {'labels':>7} {'active':>7} {'recon':>9} {'kl':>8}  problems"
    )
    sizes, problems_total = set(), 0
    for d in runs:
        problems = []
        n, dim, labels = {}, None, True
        for s in ("train", "val", "test"):
            f = d / f"latents_{s}.npz"
            if not f.exists():
                problems.append(f"missing {f.name}")
                continue
            z = np.load(f)
            mu = z["mu"]
            n[s], dim = len(mu), mu.shape[1]
            labels &= "labels" in z.files
            if not np.isfinite(mu).all():
                problems.append(f"NaN/inf in {s}")
        if not (d / "model.pt").exists():
            problems.append("no model.pt (unfinished?)")
        if a.labels_expected and not labels:
            problems.append("no labels")
        sizes.add(tuple(n.get(s) for s in ("train", "val", "test")))
        m = (
            json.loads((d / "metrics.json").read_text())["test"]
            if (d / "metrics.json").exists()
            else {}
        )
        print(
            f"{d.name:<24} {n.get('train', '-'):>8} {n.get('val', '-'):>7} {n.get('test', '-'):>7} {dim or '-':>4} "
            f"{str(labels):>7} {m.get('active_dims', '-'):>7} {m.get('reconstruction', float('nan')):>9.2f} "
            f"{m.get('kl', float('nan')):>8.2f}  {'; '.join(problems)}"
        )
        problems_total += len(problems)

    print()
    if len(sizes) > 1:
        print(
            f"WARNING: runs disagree on split sizes: {sizes}  (labels cannot be shared across runs)"
        )
    print(
        "OK"
        if problems_total == 0 and len(sizes) <= 1
        else f"{problems_total} problem(s) found"
    )


if __name__ == "__main__":
    main()
