# MNIST autoencoder

This experiment trains a small fully connected autoencoder on MNIST. The
encoder compresses each 28x28 image into a `latent_dim`-dimensional vector and
the decoder reconstructs the image from that vector.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train

The first run downloads MNIST into `data/`:

```bash
python mnist_autoencoder.py
```

Useful options:

```bash
python mnist_autoencoder.py --epochs 20 --latent-dim 2
```

The script automatically uses a CUDA GPU when available. It writes:

- `outputs/mnist_autoencoder.pt`: trained model checkpoint
- `outputs/reconstructions.png`: original and reconstructed test images
- `outputs/mnist_test_latents.pt`: latent vectors and labels for later analysis

The labels in `mnist_test_latents.pt` are not used to train the autoencoder.
They are saved only so that clustering and classification can be evaluated
after training.
