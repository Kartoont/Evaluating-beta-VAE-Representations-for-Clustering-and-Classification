"""Fast checks (seconds, CPU, no dataset needed). Run: python src/smoke_test.py"""

import os
import sys

# Add the specific directory to the search path
sys.path.append(os.path.relpath("../src"))

import torch
from models import VAE, Autoencoder


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        raise SystemExit(1)


torch.manual_seed(0)
x = torch.rand(16, 3, 64, 64)

# 1. shapes
m = VAE(in_ch=3, latent_dim=32, beta=4.0)
out = m(x)
check(
    "output shapes",
    out["reconstruction"].shape == x.shape and out["mu"].shape == (16, 32),
)

# 2. loss scale: reconstruction is a per-image SUM, so it should be ~ O(pixels), not O(1)
losses = m.loss(x, out)
check(
    "loss is per-sample sum",
    losses["reconstruction"].item() > 100,
    f"(recon={losses['reconstruction'].item():.1f}, kl={losses['kl'].item():.2f})",
)

# 3. KL is zero when the posterior equals the prior
fake = {
    "reconstruction": out["reconstruction"],
    "mu": torch.zeros(16, 32),
    "logvar": torch.zeros(16, 32),
}
check("KL(N(0,1)||N(0,1)) = 0", abs(m.loss(x, fake)["kl"].item()) < 1e-6)

# 4. a model can overfit one batch (gradients flow through encoder and decoder)
for cls, kwargs in ((VAE, dict(beta=1.0)), (Autoencoder, {})):
    torch.manual_seed(0)
    model = cls(in_ch=3, latent_dim=32, **kwargs)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for step in range(150):
        l = model.loss(x, model(x))["loss"]
        opt.zero_grad()
        l.backward()
        opt.step()
        first = first or l.item()
    check(
        f"{cls.__name__} overfits a batch",
        l.item() < 0.5 * first,
        f"({first:.0f} -> {l.item():.0f})",
    )
    check(
        f"{cls.__name__} all encoder/decoder params get gradients",
        all(
            p.grad is not None
            for n, p in model.named_parameters()
            if "fc_logvar" not in n
        ),
    )

# 5. AE is deterministic, VAE is not
ae = Autoencoder()
check("AE deterministic", torch.equal(ae(x)["reconstruction"], ae(x)["reconstruction"]))
check("VAE stochastic", not torch.equal(m(x)["reconstruction"], m(x)["reconstruction"]))


# 6. same seed -> same weights and same first loss
def first_loss(seed):
    torch.manual_seed(seed)
    model = VAE(beta=2.0)
    return model.loss(x, model(x))["loss"].item()


check("seeding reproducible", first_loss(1) == first_loss(1))

print("all smoke tests passed")
