"""MNIST sanity check: does the pipeline behave like a beta-VAE should?

Run (login node first with --download if compute nodes have no internet)::

	python src/sanity_mnist.py --download --epochs 10

Trains one small sweep, then checks the expected trends and writes:
  runs/sanity_mnist/summary.png    metrics vs beta
  runs/sanity_mnist/pca.png        PCA of the latent means per beta (like the slide)
  runs/sanity_mnist/recon_*.png    original / reconstruction / sample rows per beta
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless (HPC)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from train import build_parser, run


def main() -> None:
	p = argparse.ArgumentParser()
	p.add_argument("--betas", type=float, nargs="+", default=[0.1, 1.0, 4.0, 10.0])
	p.add_argument("--epochs", type=int, default=10)
	p.add_argument("--latent_dim", type=int, default=16)
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--data_root", type=Path, default=Path("data"))
	p.add_argument("--download", action="store_true")
	p.add_argument("--num_workers", type=int, default=2)
	p.add_argument("--out", type=Path, default=Path("runs/sanity_mnist"))
	a = p.parse_args()
	a.out.mkdir(parents=True, exist_ok=True)

	rows = []
	for beta in a.betas:
		argv = ["--dataset", "mnist", "--beta", str(beta), "--seed", str(a.seed), "--epochs", str(a.epochs),
				"--latent_dim", str(a.latent_dim), "--data_root", str(a.data_root),
				"--num_workers", str(a.num_workers), "--output_dir", str(a.out / f"beta{beta:g}")]
		if a.download:
			argv.append("--download")
		print(f"\n=== beta = {beta} ===", flush=True)
		res = run(build_parser().parse_args(argv))
		tr, te = (np.load(res["out_dir"] / f"latents_{s}.npz") for s in ("train", "test"))
		scaler = StandardScaler().fit(tr["mu"])
		probe = LogisticRegression(max_iter=500).fit(scaler.transform(tr["mu"][:20000]), tr["labels"][:20000])
		acc = probe.score(scaler.transform(te["mu"]), te["labels"])
		m = res["metrics"]["test"]
		hist = res["history"]
		rows.append(dict(beta=beta, recon=m["reconstruction"], kl=m["kl"], active=m["active_dims"], probe_acc=acc,
						 first_loss=hist[0]["train_loss"], last_loss=hist[-1]["train_loss"],
						 mu=te["mu"], labels=te["labels"], out_dir=res["out_dir"]))
		(res["out_dir"] / "recon.png").replace(a.out / f"recon_beta{beta:g}.png") if (res["out_dir"] / "recon.png").exists() else None

	# ---- table ----
	print(f"\n{'beta':>6} {'recon':>9} {'KL':>8} {'active':>7} {'probe acc':>10}")
	for r in rows:
		print(f"{r['beta']:>6g} {r['recon']:>9.2f} {r['kl']:>8.2f} {r['active']:>7d} {r['probe_acc']:>10.3f}")

	# ---- plots ----
	fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
	betas = [r["beta"] for r in rows]
	for ax, key, title in zip(axes, ("recon", "kl", "active", "probe_acc"),
							  ("Test reconstruction (sum sq. err.)", "Test KL", "Active dims", "Linear probe acc. (digits)")):
		ax.plot(betas, [r[key] for r in rows], "o-")
		ax.set_xscale("log"); ax.set_xlabel("beta"); ax.set_title(title)
	fig.tight_layout(); fig.savefig(a.out / "summary.png", dpi=150); plt.close(fig)

	fig, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 4))
	for ax, r in zip(np.atleast_1d(axes), rows):
		pca = PCA(2).fit(r["mu"])
		z = pca.transform(r["mu"])
		ax.scatter(z[:, 0], z[:, 1], c=r["labels"], cmap="tab10", s=2)
		ax.set_title(f"beta={r['beta']:g}  (PCA var {pca.explained_variance_ratio_.sum():.1%})")
	fig.tight_layout(); fig.savefig(a.out / "pca.png", dpi=150); plt.close(fig)

	# ---- automatic checks ----
	checks = []
	rows_sorted = sorted(rows, key=lambda r: r["beta"])
	checks.append(("training loss decreases", all(r["last_loss"] < r["first_loss"] for r in rows)))
	checks.append(("recon error increases with beta (lowest < highest)", rows_sorted[0]["recon"] < rows_sorted[-1]["recon"]))
	checks.append(("KL decreases with beta (lowest > highest)", rows_sorted[0]["kl"] > rows_sorted[-1]["kl"]))
	checks.append(("active dims do not increase with beta", rows_sorted[0]["active"] >= rows_sorted[-1]["active"]))
	checks.append(("probe accuracy far above chance (>0.5) for every beta", all(r["probe_acc"] > 0.5 for r in rows)))
	checks.append(("no beta collapsed completely (active dims > 0)", all(r["active"] > 0 for r in rows)))
	print()
	for name, ok in checks:
		print(f"[{'PASS' if ok else 'FAIL'}] {name}")
	print(f"\nOutputs in {a.out}/ (summary.png, pca.png, recon_beta*.png)")
	if not all(ok for _, ok in checks):
		raise SystemExit(1)


if __name__ == "__main__":
	main()
