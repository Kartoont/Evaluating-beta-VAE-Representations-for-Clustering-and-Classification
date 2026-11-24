"""Train a (beta-)VAE or plain autoencoder on MNIST, CelebA, ISIC 2019, or random data.

Examples::

	python src/train.py --dataset mnist --beta 4 --seed 0 --epochs 20
	python src/train.py --dataset celeba --data_root data/CelebA --beta 4 --seed 0
	python src/train.py --dataset celeba --data_root data/CelebA --model ae --seed 0
	python src/train.py --dataset isic --isic_file $VSC_DATA/isic2019_64.npz --beta 4 --seed 0

Every run writes to ``<output_dir>`` (default ``runs/<dataset>/<model>_beta<b>_seed<s>``):
config.json, history.csv, metrics.json, model.pt, recon.png and the encoded
posterior means (latents_{train,val,test}.npz) so probes/clustering can be rerun
without retraining.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

print("CUDA available:", torch.cuda.is_available())
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split

from models import build_model

SPLIT_SEED = 0  # the train/val split never depends on --seed
ACTIVE_THRESHOLD = 0.01  # a latent dim is "active" if Var_x[mu_i(x)] exceeds this


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description="Train a beta-VAE.")
	p.add_argument("--dataset", choices=("mnist", "celeba", "isic", "random"), default="mnist")
	p.add_argument("--data_root", type=Path, default=Path("data"))
	p.add_argument("--download", action="store_true", help="download MNIST (needs internet)")
	p.add_argument("--isic_file", type=Path, default=None, help="preprocessed ISIC file from prepare_isic.py")
	p.add_argument("--model", choices=("vae", "ae"), default="vae")
	p.add_argument("--beta", type=float, default=1.0)
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--latent_dim", type=int, default=32)
	p.add_argument("--epochs", type=int, default=20)
	p.add_argument("--batch_size", type=int, default=128)
	p.add_argument("--learning_rate", type=float, default=1e-3)
	p.add_argument("--num_workers", type=int, default=4)
	p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
	p.add_argument("--output_dir", type=Path, default=None)
	return p


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True


def get_data(args: argparse.Namespace) -> tuple[Dataset, Dataset, Dataset, int]:
	"""Return (train, val, test, in_channels). Splits are fixed across seeds and betas."""
	if args.dataset == "mnist":
		from torchvision import datasets, transforms
		tf = transforms.Compose([transforms.Resize(64), transforms.ToTensor()])
		full = datasets.MNIST(args.data_root, train=True, download=args.download, transform=tf)
		test = datasets.MNIST(args.data_root, train=False, download=args.download, transform=tf)
		train, val = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(SPLIT_SEED))
		return train, val, test, 1
	if args.dataset == "celeba":
		from dataset import get_celeba_datasets
		train, val, test = get_celeba_datasets(args.data_root)  # official identity-disjoint split
		return train, val, test, 3
	if args.dataset == "isic":
		from isic_data import get_isic_datasets
		if args.isic_file is None:
			raise ValueError("--isic_file is required for --dataset isic")
		train, val, test = get_isic_datasets(args.isic_file)  # lesion-grouped split stored in the file
		return train, val, test, 3
	g = torch.Generator().manual_seed(SPLIT_SEED)  # random data: smoke test only
	make = lambda n: TensorDataset(torch.rand(n, 3, 64, 64, generator=g), torch.zeros(n, dtype=torch.long))
	return make(256), make(64), make(64), 3


def unpack(batch):
	if isinstance(batch, (list, tuple)):
		return batch[0], batch[1]
	return batch, None


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
	"""Mean losses over a loader, plus the posterior means (for active dims / probing)."""
	model.eval()
	n, sums, kl_dim, mus, ys = 0, {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}, 0.0, [], []
	for batch in loader:
		x, y = unpack(batch)
		x = x.to(device)
		out = model(x)
		losses = model.loss(x, out)
		b = x.size(0)
		n += b
		for k in sums:
			sums[k] += losses[k].item() * b
		kl_dim = kl_dim + losses["kl_per_dim"] * b
		mus.append(out["mu"].cpu())
		if y is not None:
			ys.append(y.cpu())
	mu = torch.cat(mus)
	res = {k: v / n for k, v in sums.items()}
	res["kl_per_dim"] = (kl_dim / n).cpu()
	res["active_dims"] = int((mu.var(dim=0) > ACTIVE_THRESHOLD).sum())
	res["mu"] = mu.numpy()
	res["labels"] = torch.cat(ys).numpy() if ys else None
	return res


def run(args: argparse.Namespace) -> dict:
	set_seed(args.seed)
	device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
						  else ("cpu" if args.device == "auto" else args.device))
	out_dir = args.output_dir or Path("runs") / args.dataset / (
		f"ae_seed{args.seed}" if args.model == "ae" else f"vae_beta{args.beta:g}_seed{args.seed}")
	out_dir.mkdir(parents=True, exist_ok=True)

	train_ds, val_ds, test_ds, in_ch = get_data(args)
	g = torch.Generator().manual_seed(args.seed)  # shuffling order depends on the run seed
	kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
	train_loader = DataLoader(train_ds, shuffle=True, generator=g, **kw)
	eval_loaders = {name: DataLoader(ds, shuffle=False, **kw)
					for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds))}

	model = build_model(args.model, in_ch, args.latent_dim, args.beta).to(device)
	opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

	history = []
	for epoch in range(1, args.epochs + 1):
		model.train()
		n, tot = 0, {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}
		for batch in train_loader:
			x, _ = unpack(batch)
			x = x.to(device)
			losses = model.loss(x, model(x))
			opt.zero_grad()
			losses["loss"].backward()
			opt.step()
			b = x.size(0)
			n += b
			for k in tot:
				tot[k] += losses[k].item() * b
		val = evaluate(model, eval_loaders["val"], device)
		row = {"epoch": epoch, **{f"train_{k}": v / n for k, v in tot.items()},
			   "val_loss": val["loss"], "val_reconstruction": val["reconstruction"],
			   "val_kl": val["kl"], "val_active_dims": val["active_dims"]}
		history.append(row)
		print(f"epoch {epoch:03d}/{args.epochs:03d} train_loss={row['train_loss']:.3f} "
			  f"val_recon={row['val_reconstruction']:.3f} val_kl={row['val_kl']:.3f} "
			  f"active={row['val_active_dims']}", flush=True)

	# ---- final outputs ----
	metrics = {}
	for name, loader in eval_loaders.items():
		res = evaluate(model, loader, device)
		np.savez_compressed(out_dir / f"latents_{name}.npz", mu=res["mu"],
							**({"labels": res["labels"]} if res["labels"] is not None else {}))
		metrics[name] = {"loss": res["loss"], "reconstruction": res["reconstruction"], "kl": res["kl"],
						 "active_dims": res["active_dims"], "kl_per_dim": res["kl_per_dim"].tolist()}
	(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
	(out_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
	with (out_dir / "history.csv").open("w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=list(history[0]))
		w.writeheader()
		w.writerows(history)
	torch.save({"model": model.state_dict(), "args": vars(args), "in_ch": in_ch}, out_dir / "model.pt")
	save_recon_grid(model, test_ds, device, out_dir / "recon.png")
	return {"history": history, "metrics": metrics, "out_dir": out_dir}


@torch.no_grad()
def save_recon_grid(model, dataset, device, path: Path, n: int = 8) -> None:
	"""Row 1: originals, row 2: reconstructions (from mu), row 3: samples from the prior."""
	try:
		from torchvision.utils import save_image
	except ImportError:
		return
	model.eval()
	x = torch.stack([unpack(dataset[i])[0] for i in range(n)]).to(device)
	mu, _ = model.encode(x)
	samples = model.decode(torch.randn(n, model.latent_dim, device=device))
	grid = torch.cat([x, model.decode(mu), samples]).clamp(0, 1)
	save_image(grid, path, nrow=n)


def main() -> None:
	args = build_parser().parse_args()
	if args.beta < 0 or args.latent_dim < 1 or args.epochs < 1 or args.batch_size < 1:
		raise ValueError("beta must be non-negative; latent_dim, epochs and batch_size must be positive")
	run(args)


if __name__ == "__main__":
	main()
