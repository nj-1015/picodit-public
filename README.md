# PicoDiT

A miniature Diffusion Transformer for MNIST inpainting, built from scratch in JAX.

**1.26M parameters. Single file. Trains in under 10 minutes.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nj-1015/PicoDiT-public/blob/main/PicoDiT_Demo.ipynb)

![PicoDiT inpainting results — reconstructing masked MNIST digits](assets/visual_comparison.png)

PicoDiT erases the center 12x12 pixels of a 28x28 handwritten digit and reconstructs them from the surrounding context. The columns above show: ground truth, masked input (noise-filled center), and model output at 1, 2, 5, 10, and 20 inference steps.

## Denoising in slow motion

![Slow-motion denoising with error residual heatmaps](assets/slow_motion_comparison.gif)

Each frame is one solver step. The error heatmaps (yellow = high error) shrink as the reconstruction converges.

## Try it now

**[Run the Colab notebook](https://colab.research.google.com/github/nj-1015/PicoDiT-public/blob/main/PicoDiT_Demo.ipynb)** — loads a pretrained checkpoint and runs inference on MNIST test digits. No training required, no local setup needed.

## Why this exists

Stable Diffusion 3, Flux, and Sora all use Diffusion Transformers (DiT) with AdaLN-Zero conditioning. PicoDiT implements the same architecture at a tiny scale — small enough to read every line of code, fast enough to iterate in minutes. It's an educational tool for understanding how modern image generators work from the inside.

## Architecture

| Component | Specification |
|-----------|--------------|
| Input | 28x28 grayscale, 12x12 center masked |
| Patchification | 4x4 patches via strided conv -> 49 tokens |
| Hidden dim | 128 |
| Transformer blocks | 4 (self-attention + MLP) |
| Attention heads | 4 (32 dims/head) |
| Conditioning | AdaLN-Zero (timestep modulates LayerNorm) |
| Output | 28x28 velocity field |
| Parameters | 1.26M |
| Training | MSE loss, AdamW, cosine LR decay |
| Inference | Euler ODE integration |

## Trajectory straightening (Rectified Flow)

PicoDiT trains in two phases using Rectified Flow:

1. **1-RF**: Train on random (noise, image) pairs
2. **2-RF (Reflow)**: Generate ODE-coupled pairs from the 1-RF model, then train a fresh model on these straighter trajectories

The result: 2-RF reduces trajectory curvature by 3.5x, enabling higher-quality few-step inference.

![2-RF straightens ODE trajectories](assets/deviation_from_straight.png)

## Quick start

### Requirements

- Linux or WSL2 (JAX GPU support)
- NVIDIA GPU with CUDA 12+
- Python 3.10+

### Setup

```bash
python -m venv venv
source venv/bin/activate
pip install jax[cuda12] flax optax matplotlib numpy pillow tqdm scikit-learn
```

### Run

```bash
python picodit.py fixed
```

This downloads MNIST, trains both models, generates all evaluation plots, and saves everything to `outputs/` and `checkpoints/`. Total runtime: ~8 minutes on an RTX 5070 Ti.

## Project structure

```
picodit.py                  # Full implementation: model, training, evaluation, visualization
grad_accum_experiment.py    # Gradient accumulation equivalence proof
PicoDiT_Demo.ipynb          # Colab notebook: load checkpoint and run inference
assets/                     # Images for README
checkpoints/                # Pretrained model weights (1-RF + 2-RF)
```

## Key results

| Metric | 1-RF | 2-RF |
|--------|------|------|
| MSE vs ground truth (50 steps) | 0.0176 | 0.0180 |
| Peak trajectory deviation | 0.57 | 0.16 |
| Velocity cosine similarity | ~0.98 | ~0.999 |

2-RF trades a negligible quality ceiling for 3.5x straighter trajectories and more stable few-step inference.

## Built with

- [JAX](https://github.com/jax-ml/jax) — Accelerated numerical computing
- [Flax](https://github.com/google/flax) (Linen API) — Neural network modules
- [Optax](https://github.com/google-deepmind/optax) — Gradient transformations and optimizers

## License

MIT
