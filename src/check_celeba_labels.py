"""Check that celeba_labels.npz is correct and lines up with the saved latents.

    python src/check_celeba_labels.py --labels celeba_labels.npz \
        --run runs/celeba/vae_beta1_seed0 --images <folder with img_align_celeba jpgs>

1. structure : sizes match the latents of the run, values are 0/1, joint classes in range
2. alignment : a linear probe on mu predicts the real labels well, but a probe trained on
               shuffled labels stays at chance (AUROC ~ 0.5). If the order of the labels
               and the latents did not match, the real probe would also be at chance.
3. images    : (optional) saves a figure with random training images and their labels, so
               you can compare Male / Smiling / Eyeglasses with what you see.
Needs numpy and scikit-learn (matplotlib + Pillow only for --images).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SPLITS = ("train", "val", "test")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument(
        "--run",
        type=Path,
        required=True,
        help="one run folder containing latents_*.npz",
    )
    p.add_argument(
        "--images",
        type=Path,
        default=None,
        help="folder with the CelebA jpgs (optional)",
    )
    p.add_argument(
        "--n_train", type=int, default=30000, help="training images used for the probe"
    )
    p.add_argument("--n_show", type=int, default=8)
    a = p.parse_args()

    lab = np.load(a.labels)
    names = [str(n) for n in lab["attr_names"]]
    selected = [str(s) for s in lab["selected"]]
    ok = True

    print("== 1. structure ==")
    mu = {}
    for s in SPLITS:
        mu[s] = np.load(a.run / f"latents_{s}.npz")["mu"]
        attrs, joint = lab[f"{s}_attrs"], lab[f"{s}_joint"]
        good = (
            len(mu[s]) == len(attrs) == len(joint) == len(lab[f"{s}_files"])
            and set(np.unique(attrs)) <= {0, 1}
            and joint.min() >= 0
            and joint.max() < len(lab["joint_names"])
            and attrs.shape[1] == len(names) == 40
        )
        ok &= bool(good)
        print(
            f"{s:<6} latents {mu[s].shape} | labels {attrs.shape} | joint 0..{joint.max()} | {'ok' if good else 'MISMATCH'}"
        )

    print("\n== 2. alignment (probe on real vs shuffled labels, test AUROC) ==")
    rng = np.random.default_rng(0)
    idx = rng.choice(
        len(mu["train"]), size=min(a.n_train, len(mu["train"])), replace=False
    )
    scaler = StandardScaler().fit(mu["train"][idx])
    x_tr, x_te = scaler.transform(mu["train"][idx]), scaler.transform(mu["test"])
    for name in selected:
        col = names.index(name)
        y_tr, y_te = lab["train_attrs"][idx, col], lab["test_attrs"][:, col]
        real = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            x_tr, y_tr
        )
        shuf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            x_tr, rng.permutation(y_tr)
        )
        auc_real = roc_auc_score(y_te, real.predict_proba(x_te)[:, 1])
        auc_shuf = roc_auc_score(y_te, shuf.predict_proba(x_te)[:, 1])
        verdict = auc_real > 0.65 and abs(auc_shuf - 0.5) < 0.05
        ok &= bool(verdict)
        print(
            f"{name:<12} real AUROC {auc_real:.3f} | shuffled {auc_shuf:.3f} | {'ok' if verdict else 'CHECK'}"
        )

    if a.images is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image

        print("\n== 3. images ==")
        files = lab["train_files"]
        pick = rng.choice(len(files), size=a.n_show, replace=False)
        fig, axes = plt.subplots(1, a.n_show, figsize=(2.4 * a.n_show, 3.2))
        for ax, i in zip(np.atleast_1d(axes), pick):
            ax.imshow(Image.open(a.images / str(files[i])).convert("RGB"))
            ax.axis("off")
            ax.set_title(
                "\n".join(
                    f"{n}={int(lab['train_attrs'][i, names.index(n)])}"
                    for n in selected
                ),
                fontsize=8,
            )
            print(
                files[i],
                {n: int(lab["train_attrs"][i, names.index(n)]) for n in selected},
            )
        fig.tight_layout()
        fig.savefig("celeba_label_check.png", dpi=120)
        print("saved celeba_label_check.png - compare the labels with the faces")

    print(
        "\nRESULT:",
        (
            "labels look correct"
            if ok
            else "something is off, see the CHECK / MISMATCH lines"
        ),
    )


if __name__ == "__main__":
    main()
