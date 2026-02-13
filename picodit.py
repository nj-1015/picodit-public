"""
PicoDiT: 2-Rectified Flow MNIST Inpainting (JAX/Flax)
======================================================
A miniature Diffusion Transformer trained with Rectified Flow for
repairing masked MNIST images. Demonstrates trajectory straightening
via Reflow (1-RF -> 2-RF).

Run in WSL2:
    source ~/picodit_venv/bin/activate
    cd /mnt/c/Projects/PicoDiT
    python3 picodit.py
"""

import gzip
import math
import os
import struct
import sys
import urllib.request
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import flax.linen as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax.training import train_state
from sklearn.decomposition import PCA
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

# Architecture
PATCH_SIZE = 4
HIDDEN_DIM = 128
DEPTH = 4
NUM_HEADS = 4
MLP_RATIO = 4.0
IMG_SIZE = 28
IN_CHANNELS = 1
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2  # 49

# Training
BATCH_SIZE = 256
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-4
LR_MIN = 1e-5

# Masking mode: "fixed" (center 12x12) or "random" (1-3 random rects)
MASK_MODE = sys.argv[1] if len(sys.argv) > 1 else "random"
assert MASK_MODE in ("fixed", "random"), f"Usage: python picodit.py [fixed|random]"

# Fixed mask config
FIXED_MASK_SIZE = 12
FIXED_MASK_OFFSET = (IMG_SIZE - FIXED_MASK_SIZE) // 2  # 8

# Random mask config
MASK_MIN_SIZE = 8
MASK_MAX_SIZE = 20
MASK_MIN_RECTS = 1
MASK_MAX_RECTS = 3

# Reflow
REFLOW_ODE_STEPS = 50

# Paths (mode-specific subdirectories)
CHECKPOINT_DIR = Path("checkpoints") / MASK_MODE
DATA_DIR = Path("data") / MASK_MODE
OUTPUT_DIR = Path("outputs") / MASK_MODE
MNIST_DIR = Path("mnist_data")


# ============================================================
# MODEL CLASSES
# ============================================================

class PatchEmbed(nn.Module):
    """Patchify image into a sequence of embeddings via Conv."""
    embed_dim: int = HIDDEN_DIM
    patch_size: int = PATCH_SIZE

    @nn.compact
    def __call__(self, x):
        # x: (B, H, W, C) -> (B, num_patches, embed_dim)
        x = nn.Conv(
            features=self.embed_dim,
            kernel_size=(self.patch_size, self.patch_size),
            strides=(self.patch_size, self.patch_size),
            padding="VALID",
            kernel_init=nn.initializers.truncated_normal(stddev=0.02),
            bias_init=nn.initializers.zeros,
        )(x)  # (B, H/P, W/P, embed_dim)
        B, H, W, D = x.shape
        x = x.reshape(B, H * W, D)  # (B, num_patches, embed_dim)
        return x


class TimestepEmbedder(nn.Module):
    """Embed scalar timestep t via sinusoidal encoding + MLP."""
    embed_dim: int = HIDDEN_DIM
    freq_dim: int = 128

    @nn.compact
    def __call__(self, t):
        # t: (B,) scalar timesteps in [0, 1]
        half = self.freq_dim // 2
        freqs = jnp.exp(
            -math.log(10000.0) * jnp.arange(half) / half
        )
        args = t[:, None] * freqs[None, :]  # (B, half)
        emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)  # (B, freq_dim)
        emb = nn.Dense(self.embed_dim, kernel_init=nn.initializers.truncated_normal(0.02))(emb)
        emb = nn.silu(emb)
        emb = nn.Dense(self.embed_dim, kernel_init=nn.initializers.truncated_normal(0.02))(emb)
        return emb  # (B, embed_dim)


class DiTBlock(nn.Module):
    """Transformer block with Adaptive Layer Norm (AdaLN) conditioning."""
    dim: int = HIDDEN_DIM
    num_heads: int = NUM_HEADS
    mlp_ratio: float = MLP_RATIO

    @nn.compact
    def __call__(self, x, c):
        # x: (B, N, D), c: (B, D)
        dim = self.dim
        mlp_dim = int(dim * self.mlp_ratio)

        # AdaLN modulation: 6 * dim parameters from conditioning
        mod = nn.silu(c)
        mod = nn.Dense(
            6 * dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(mod)  # (B, 6*D)
        mod = mod[:, None, :]  # (B, 1, 6*D)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = jnp.split(mod, 6, axis=-1)

        # Pre-attention: AdaLN -> Self-Attention -> Gate
        h = nn.LayerNorm(use_bias=False, use_scale=False)(x)
        h = h * (1 + gamma1) + beta1
        h = nn.SelfAttention(
            num_heads=self.num_heads,
            qkv_features=dim,
            kernel_init=nn.initializers.truncated_normal(0.02),
            bias_init=nn.initializers.zeros,
            deterministic=True,
        )(h)
        x = x + alpha1 * h

        # Pre-MLP: AdaLN -> MLP -> Gate
        h = nn.LayerNorm(use_bias=False, use_scale=False)(x)
        h = h * (1 + gamma2) + beta2
        h = nn.Dense(mlp_dim, kernel_init=nn.initializers.truncated_normal(0.02))(h)
        h = nn.gelu(h)
        h = nn.Dense(dim, kernel_init=nn.initializers.truncated_normal(0.02))(h)
        x = x + alpha2 * h

        return x


class FinalLayer(nn.Module):
    """Final AdaLN + linear projection to pixel space."""
    dim: int = HIDDEN_DIM
    patch_size: int = PATCH_SIZE
    out_channels: int = IN_CHANNELS

    @nn.compact
    def __call__(self, x, c):
        dim = self.dim
        out_dim = self.patch_size * self.patch_size * self.out_channels

        # AdaLN modulation: 2 * dim parameters
        mod = nn.silu(c)
        mod = nn.Dense(
            2 * dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(mod)
        mod = mod[:, None, :]
        gamma, beta = jnp.split(mod, 2, axis=-1)

        x = nn.LayerNorm(use_bias=False, use_scale=False)(x)
        x = x * (1 + gamma) + beta
        x = nn.Dense(
            out_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(x)
        return x


class PicoDiT(nn.Module):
    """Miniature Diffusion Transformer for MNIST."""
    img_size: int = IMG_SIZE
    patch_size: int = PATCH_SIZE
    in_channels: int = IN_CHANNELS
    dim: int = HIDDEN_DIM
    depth: int = DEPTH
    num_heads: int = NUM_HEADS
    mlp_ratio: float = MLP_RATIO

    @nn.compact
    def __call__(self, x_img, t):
        """
        x_img: (B, H, W, C) image  [channels-last for JAX]
        t: (B,) timestep in [0, 1]
        Returns: (B, H, W, C) predicted velocity
        """
        num_patches = (self.img_size // self.patch_size) ** 2
        p = self.patch_size
        c = self.in_channels
        grid_h = grid_w = self.img_size // p

        # Patch embed + positional embedding
        x = PatchEmbed(self.dim, self.patch_size)(x_img)  # (B, N, D)
        pos_embed = self.param(
            "pos_embed",
            nn.initializers.truncated_normal(stddev=0.02),
            (1, num_patches, self.dim),
        )
        x = x + pos_embed

        # Timestep conditioning
        cond = TimestepEmbedder(self.dim)(t)  # (B, D)

        # Transformer blocks
        for _ in range(self.depth):
            x = DiTBlock(self.dim, self.num_heads, self.mlp_ratio)(x, cond)

        # Final projection
        x = FinalLayer(self.dim, self.patch_size, self.in_channels)(x, cond)
        # (B, num_patches, patch_size^2 * C)

        # Unpatchify: (B, N, P*P*C) -> (B, H, W, C)
        x = x.reshape(-1, grid_h, grid_w, p, p, c)
        x = jnp.transpose(x, (0, 1, 3, 2, 4, 5))  # (B, gh, p, gw, p, C)
        x = x.reshape(-1, grid_h * p, grid_w * p, c)

        return x


# ============================================================
# DATASETS & UTILITIES
# ============================================================

def _download_mnist_file(filename, target_dir):
    """Download a single MNIST file if not present."""
    filepath = target_dir / filename
    if filepath.exists():
        return filepath
    url = f"https://storage.googleapis.com/cvdf-datasets/mnist/{filename}"
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, filepath)
    return filepath


def _read_mnist_images(filepath):
    """Read MNIST image file (gzipped IDX format) -> numpy array [0,1]."""
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num, rows, cols, 1).astype(np.float32) / 255.0


def _read_mnist_labels(filepath):
    """Read MNIST label file (gzipped IDX format) -> numpy array."""
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def load_mnist(train=True):
    """Load MNIST dataset as numpy arrays with [0,1] pixel values.
    Returns images (N, 28, 28, 1) and labels (N,)."""
    MNIST_DIR.mkdir(exist_ok=True)
    if train:
        img_file = "train-images-idx3-ubyte.gz"
        lbl_file = "train-labels-idx1-ubyte.gz"
    else:
        img_file = "t10k-images-idx3-ubyte.gz"
        lbl_file = "t10k-labels-idx1-ubyte.gz"

    img_path = _download_mnist_file(img_file, MNIST_DIR)
    lbl_path = _download_mnist_file(lbl_file, MNIST_DIR)
    return _read_mnist_images(img_path), _read_mnist_labels(lbl_path)


def generate_random_masks(np_rng, batch_size):
    """Generate random rectangular masks using numpy RNG (fast, no JAX overhead).
    1 = keep, 0 = masked. Each image gets 1-3 random rectangles masked out.
    Returns (B, H, W, 1) numpy array."""
    masks = np.ones((batch_size, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    n_rects = np_rng.integers(MASK_MIN_RECTS, MASK_MAX_RECTS + 1, size=batch_size)
    # Pre-generate all random values at once
    max_total = batch_size * MASK_MAX_RECTS
    rh_all = np_rng.integers(MASK_MIN_SIZE, MASK_MAX_SIZE + 1, size=max_total)
    rw_all = np_rng.integers(MASK_MIN_SIZE, MASK_MAX_SIZE + 1, size=max_total)
    ry_all = np_rng.integers(0, IMG_SIZE, size=max_total)
    rx_all = np_rng.integers(0, IMG_SIZE, size=max_total)
    idx = 0
    for i in range(batch_size):
        for r in range(n_rects[i]):
            rh = rh_all[idx]
            rw = rw_all[idx]
            ry = min(ry_all[idx], max(0, IMG_SIZE - rh))
            rx = min(rx_all[idx], max(0, IMG_SIZE - rw))
            masks[i, ry:ry + rh, rx:rx + rw, :] = 0.0
            idx += 1
        idx += MASK_MAX_RECTS - n_rects[i]  # skip unused slots
    return masks


def _create_fixed_mask():
    """Create fixed center 12x12 mask. 1 = keep, 0 = masked."""
    mask = np.ones((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    o = FIXED_MASK_OFFSET
    s = FIXED_MASK_SIZE
    mask[:, o:o + s, o:o + s, :] = 0.0
    return jnp.array(mask)

FIXED_MASK = _create_fixed_mask()

# During evaluation in random mode, set this to a single (1, H, W, 1) mask
# so all samples share the same mask pattern (like fixed mode).
_EVAL_MASK = None


def get_masked_input(x_clean, rng):
    """
    Given clean images X_1 (B, H, W, C), produce damaged inputs X_0.
    Mask regions filled with Gaussian noise ~ N(0.5, 0.25) clamped to [0,1].
    Uses fixed center mask or random masks depending on MASK_MODE.
    Returns x_0 (B, H, W, C).
    """
    B = x_clean.shape[0]
    rng, noise_rng = jax.random.split(rng)
    if MASK_MODE == "fixed":
        masks = FIXED_MASK  # broadcasts over batch
    elif _EVAL_MASK is not None:
        masks = _EVAL_MASK  # single random mask, broadcasts over batch
    else:
        seed = int(jax.random.bits(rng, shape=(), dtype=jnp.uint32))
        np_rng = np.random.default_rng(seed)
        masks = jnp.array(generate_random_masks(np_rng, B))
    noise = jax.random.normal(noise_rng, x_clean.shape) * 0.5 + 0.5
    noise = jnp.clip(noise, 0.0, 1.0)
    x_0 = x_clean * masks + noise * (1 - masks)
    return x_0


def batch_iterator(data, batch_size, rng=None, shuffle=True):
    """Simple batch iterator over numpy arrays (or tuple of arrays)."""
    if isinstance(data, tuple):
        n = len(data[0])
    else:
        n = len(data)

    if shuffle and rng is not None:
        perm = jax.random.permutation(rng, n)
        perm = np.array(perm)
        if isinstance(data, tuple):
            data = tuple(d[perm] for d in data)
        else:
            data = data[perm]

    for i in range(0, n, batch_size):
        if isinstance(data, tuple):
            yield tuple(d[i:i + batch_size] for d in data)
        else:
            yield data[i:i + batch_size]


# ============================================================
# TRAIN STATE
# ============================================================

def create_train_state(rng, total_steps):
    """Initialize model + optimizer + LR schedule."""
    model = PicoDiT()
    # Init with dummy input
    dummy_img = jnp.ones((1, IMG_SIZE, IMG_SIZE, IN_CHANNELS))
    dummy_t = jnp.zeros((1,))
    params = model.init(rng, dummy_img, dummy_t)

    # Cosine schedule
    schedule = optax.cosine_decay_schedule(
        init_value=LR,
        decay_steps=total_steps,
        alpha=LR_MIN / LR,
    )
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=WEIGHT_DECAY)

    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
    )
    return state


def count_params(params):
    """Count total parameters in a pytree."""
    return sum(x.size for x in jax.tree.leaves(params))


# ============================================================
# TRAINING
# ============================================================

@jax.jit
def train_step(state, x0, x1, t_rand):
    """Single training step for Rectified Flow."""
    def loss_fn(params):
        # Interpolate: X_t = t * X_1 + (1 - t) * X_0
        t_exp = t_rand[:, None, None, None]
        x_t = t_exp * x1 + (1 - t_exp) * x0
        # Target velocity
        v_target = x1 - x0
        # Predict
        v_pred = state.apply_fn(params, x_t, t_rand)
        loss = jnp.mean((v_pred - v_target) ** 2)
        return loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


def train_rf(train_images, epochs, phase_name, rng, reflow_x0=None, reflow_x1=None):
    """
    Train a Rectified Flow model.
    If reflow_x0/x1 are None: standard 1-RF (generate x0 on-the-fly from train_images).
    If provided: reflow mode (use pre-generated pairs).
    """
    is_reflow = reflow_x0 is not None
    n_samples = len(reflow_x0) if is_reflow else len(train_images)
    steps_per_epoch = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = steps_per_epoch * epochs

    rng, init_rng = jax.random.split(rng)
    state = create_train_state(init_rng, total_steps)

    if not is_reflow:
        print(f"Model parameters: {count_params(state.params):,}")

    loss_history = []

    for epoch in range(epochs):
        rng, epoch_rng, shuffle_rng = jax.random.split(rng, 3)
        epoch_loss = 0.0
        num_batches = 0

        if is_reflow:
            batches = batch_iterator((reflow_x0, reflow_x1), BATCH_SIZE,
                                     rng=shuffle_rng, shuffle=True)
        else:
            batches = batch_iterator(train_images, BATCH_SIZE,
                                     rng=shuffle_rng, shuffle=True)

        desc = f"[{phase_name}] Epoch {epoch + 1}/{epochs}"
        for batch in tqdm(batches, desc=desc, total=steps_per_epoch):
            rng, step_rng, mask_rng = jax.random.split(rng, 3)

            if is_reflow:
                x0_batch, x1_batch = batch
                x0_batch = jnp.array(x0_batch)
                x1_batch = jnp.array(x1_batch)
            else:
                x_clean = jnp.array(batch)
                x1_batch = x_clean
                x0_batch = get_masked_input(x_clean, mask_rng)

            B = x0_batch.shape[0]
            t_rand = jax.random.uniform(step_rng, (B,))

            state, loss = train_step(state, x0_batch, x1_batch, t_rand)
            epoch_loss += float(loss)
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)
        print(f"  [{phase_name}] Epoch {epoch + 1} avg loss: {avg_loss:.6f}")

    return state, loss_history


# ============================================================
# ODE SOLVER
# ============================================================

def solve_ode(state, x0, steps, return_trajectory=False):
    """
    Euler integration of the learned velocity field from t=0 to t=1.
    x0: (B, H, W, C) starting point (jnp array)
    Returns final x1 (and optionally the full trajectory as list of np arrays).
    """
    dt = 1.0 / steps
    x = x0
    trajectory = [np.array(x)] if return_trajectory else None

    for i in range(steps):
        t = jnp.full((x.shape[0],), i * dt)
        v = state.apply_fn(state.params, x, t)
        x = x + v * dt
        if return_trajectory:
            trajectory.append(np.array(x))

    if return_trajectory:
        return x, trajectory
    return x


# Use jit for the inner step to speed up ODE solving
@partial(jax.jit, static_argnums=(1,))
def _ode_step(params, apply_fn, x, t_scalar, dt):
    t = jnp.full((x.shape[0],), t_scalar)
    v = apply_fn(params, x, t)
    return x + v * dt


def solve_ode_fast(state, x0, steps, return_trajectory=False):
    """JIT-accelerated Euler ODE solver."""
    dt = 1.0 / steps
    x = x0
    trajectory = [np.array(x)] if return_trajectory else None

    for i in range(steps):
        x = _ode_step(state.params, state.apply_fn, x, i * dt, dt)
        if return_trajectory:
            trajectory.append(np.array(x))

    if return_trajectory:
        return x, trajectory
    return x


# ============================================================
# REFLOW DATA GENERATION
# ============================================================

def generate_reflow_data(state, train_images, rng, steps=REFLOW_ODE_STEPS):
    """Generate (X_0, X_hat_1) pairs by running 1-RF ODE on the training set."""
    all_x0 = []
    all_x1_hat = []
    n = len(train_images)

    for i in tqdm(range(0, n, BATCH_SIZE), desc="Generating reflow data"):
        rng, mask_rng = jax.random.split(rng)
        batch = jnp.array(train_images[i:i + BATCH_SIZE])
        x0 = get_masked_input(batch, mask_rng)
        x1_hat = solve_ode_fast(state, x0, steps)
        all_x0.append(np.array(x0))
        all_x1_hat.append(np.array(x1_hat))

    all_x0 = np.concatenate(all_x0, axis=0)
    all_x1_hat = np.concatenate(all_x1_hat, axis=0)
    return all_x0, all_x1_hat


# ============================================================
# EVALUATION
# ============================================================

def evaluate_mse_vs_steps(state, test_images, rng, steps_list, max_samples=1000):
    """Compute mean pixel MSE vs ground truth at various step counts."""
    x_clean = jnp.array(test_images[:max_samples])
    rng, mask_rng = jax.random.split(rng)
    x0 = get_masked_input(x_clean, mask_rng)

    results = {}
    for steps in steps_list:
        x_out = solve_ode_fast(state, x0, steps)
        mse = float(jnp.mean((x_out - x_clean) ** 2))
        results[steps] = mse
    return results


def compute_straightness(state, test_images, rng, steps=50, max_samples=200):
    """Compute trajectory straightness ratio L/D."""
    x_clean = jnp.array(test_images[:max_samples])
    rng, mask_rng = jax.random.split(rng)
    x0 = get_masked_input(x_clean, mask_rng)

    _, trajectory = solve_ode_fast(state, x0, steps, return_trajectory=True)

    # Path length
    path_lengths = np.zeros(x0.shape[0])
    for i in range(len(trajectory) - 1):
        diff = (trajectory[i + 1] - trajectory[i]).reshape(x0.shape[0], -1)
        path_lengths += np.linalg.norm(diff, axis=1)

    # Displacement
    displacement = np.linalg.norm(
        (trajectory[-1] - trajectory[0]).reshape(x0.shape[0], -1), axis=1
    )
    ratios = path_lengths / np.maximum(displacement, 1e-8)
    return float(ratios.mean()), float(ratios.std())


# ============================================================
# VISUALIZATION
# ============================================================

def plot_loss_curves(loss_1rf, loss_2rf):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(loss_1rf, label="1-RF", linewidth=2)
    ax.plot(loss_2rf, label="2-RF", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)


def plot_mse_vs_steps(results_1rf, results_2rf):
    steps = sorted(results_1rf.keys())
    mse_1 = [results_1rf[s] for s in steps]
    mse_2 = [results_2rf[s] for s in steps]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, mse_1, "o-", label="1-RF", linewidth=2, markersize=6)
    ax.plot(steps, mse_2, "s-", label="2-RF", linewidth=2, markersize=6)
    ax.set_xlabel("ODE Steps")
    ax.set_ylabel("MSE vs Ground Truth")
    ax.set_title("Reconstruction Quality vs Step Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log", base=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mse_vs_steps.png", dpi=150)
    plt.close(fig)


def plot_visual_comparison(state_1rf, state_2rf, test_images, rng,
                           steps_list=(1, 2, 5, 10, 20)):
    """Grid comparison with 1-RF and 2-RF columns clearly grouped and
    color-coded (blue = 1-RF, orange = 2-RF)."""
    from matplotlib.gridspec import GridSpec

    x_clean = jnp.array(test_images[:4])
    rng, mask_rng = jax.random.split(rng)
    x0 = get_masked_input(x_clean, mask_rng)

    n_steps = len(steps_list)
    n_cols = 2 + 2 * n_steps  # GT, Masked, 5x 1-RF, 5x 2-RF

    # Use GridSpec with a gap between the 1-RF and 2-RF groups
    fig = plt.figure(figsize=(2.5 * n_cols, 11))
    # Width ratios: GT, Masked, [gap], 5x 1-RF, [gap], 5x 2-RF
    # Use an extra thin column as a separator
    gs_cols = 2 + n_steps + 1 + n_steps  # +1 for separator column
    widths = [1] * 2 + [1] * n_steps + [0.15] + [1] * n_steps
    gs = GridSpec(4, gs_cols, figure=fig, wspace=0.04, hspace=0.08,
                  width_ratios=widths, top=0.90, bottom=0.02, left=0.01,
                  right=0.99)

    C_1RF = "#1f77b4"
    C_2RF = "#ff7f0e"

    x_clean_np = np.array(x_clean)
    x0_np = np.array(x0)

    def col_2rf(j):
        """Column index for 2-RF step j (after the separator)."""
        return 2 + n_steps + 1 + j

    for row in range(4):
        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(x_clean_np[row, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        if row == 0:
            ax.set_title("GT", fontsize=12, fontweight="bold", pad=6)

        ax = fig.add_subplot(gs[row, 1])
        ax.imshow(x0_np[row, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        if row == 0:
            ax.set_title("Input", fontsize=12, fontweight="bold", pad=6)

        for j, steps in enumerate(steps_list):
            out_1rf = np.array(solve_ode_fast(state_1rf, x0[row:row + 1], steps))
            out_2rf = np.array(solve_ode_fast(state_2rf, x0[row:row + 1], steps))

            ax1 = fig.add_subplot(gs[row, 2 + j])
            ax1.imshow(out_1rf[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax1.axis("off")
            if row == 0:
                ax1.set_title(f"s={steps}", fontsize=11, color=C_1RF,
                              fontweight="bold", pad=6)

            ax2 = fig.add_subplot(gs[row, col_2rf(j)])
            ax2.imshow(out_2rf[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax2.axis("off")
            if row == 0:
                ax2.set_title(f"s={steps}", fontsize=11, color=C_2RF,
                              fontweight="bold", pad=6)

    # Group headers via figure-level text
    # Find x-positions of the 1-RF and 2-RF column groups
    # Use the gridspec column positions
    pos = gs.get_grid_positions(fig)
    col_lefts = pos[2]   # left edges
    col_rights = pos[3]  # right edges

    x1_left = col_lefts[2]
    x1_right = col_rights[2 + n_steps - 1]
    x2_left = col_lefts[col_2rf(0)]
    x2_right = col_rights[col_2rf(n_steps - 1)]

    fig.text((x1_left + x1_right) / 2, 0.95, "1-RF", ha="center",
             fontsize=15, fontweight="bold", color=C_1RF,
             bbox=dict(boxstyle="round,pad=0.3", fc=C_1RF, alpha=0.12))
    fig.text((x2_left + x2_right) / 2, 0.95, "2-RF", ha="center",
             fontsize=15, fontweight="bold", color=C_2RF,
             bbox=dict(boxstyle="round,pad=0.3", fc=C_2RF, alpha=0.12))

    fig.savefig(OUTPUT_DIR / "visual_comparison.png", dpi=150)
    plt.close(fig)


def plot_pca_trajectories(state_1rf, state_2rf, test_images, rng, steps=50):
    """PCA projection of ODE trajectories for both models on the same input."""
    x_clean = jnp.array(test_images[:1])
    rng, mask_rng = jax.random.split(rng)
    x0 = get_masked_input(x_clean, mask_rng)

    _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
    _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

    pts_1rf = np.stack([t.squeeze(0).flatten() for t in traj_1rf])
    pts_2rf = np.stack([t.squeeze(0).flatten() for t in traj_2rf])
    all_pts = np.concatenate([pts_1rf, pts_2rf], axis=0)

    pca = PCA(n_components=2)
    all_2d = pca.fit_transform(all_pts)
    pts_1rf_2d = all_2d[:len(pts_1rf)]
    pts_2rf_2d = all_2d[len(pts_1rf):]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(pts_1rf_2d[:, 0], pts_1rf_2d[:, 1], "o-", label="1-RF",
            markersize=3, linewidth=1.5, alpha=0.8)
    ax.plot(pts_2rf_2d[:, 0], pts_2rf_2d[:, 1], "s-", label="2-RF",
            markersize=3, linewidth=1.5, alpha=0.8)
    ax.plot(*pts_1rf_2d[0], "gD", markersize=10, label="Start")
    ax.plot(*pts_1rf_2d[-1], "r*", markersize=12, label="End (1-RF)")
    ax.plot(*pts_2rf_2d[-1], "m*", markersize=12, label="End (2-RF)")
    ax.set_title("PCA Trajectory Projection")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pca_trajectories.png", dpi=150)
    plt.close(fig)


def plot_umap_trajectories(state_1rf, state_2rf, test_images, rng, steps=50):
    """UMAP projection of ODE trajectories for both models on the same input."""
    if not HAS_UMAP:
        print("  umap-learn not installed, skipping UMAP plot.")
        return

    x_clean = jnp.array(test_images[:1])
    rng, mask_rng = jax.random.split(rng)
    x0 = get_masked_input(x_clean, mask_rng)

    _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
    _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

    pts_1rf = np.stack([t.squeeze(0).flatten() for t in traj_1rf])
    pts_2rf = np.stack([t.squeeze(0).flatten() for t in traj_2rf])
    all_pts = np.concatenate([pts_1rf, pts_2rf], axis=0)

    reducer = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.01,
                        random_state=42)
    all_2d = reducer.fit_transform(all_pts)
    pts_1rf_2d = all_2d[:len(pts_1rf)]
    pts_2rf_2d = all_2d[len(pts_1rf):]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(pts_1rf_2d[:, 0], pts_1rf_2d[:, 1], "o-", label="1-RF",
            markersize=3, linewidth=1.5, alpha=0.8)
    ax.plot(pts_2rf_2d[:, 0], pts_2rf_2d[:, 1], "s-", label="2-RF",
            markersize=3, linewidth=1.5, alpha=0.8)
    ax.plot(*pts_1rf_2d[0], "gD", markersize=10, label="Start")
    ax.plot(*pts_1rf_2d[-1], "r*", markersize=12, label="End (1-RF)")
    ax.plot(*pts_2rf_2d[-1], "m*", markersize=12, label="End (2-RF)")
    ax.set_title("UMAP Trajectory Projection")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "umap_trajectories.png", dpi=150)
    plt.close(fig)


def plot_deviation_from_straight(state_1rf, state_2rf, test_images, rng,
                                  n_samples=20, steps=50):
    """Plot deviation from straight-line interpolation over time.

    For each trajectory, computes the L2 distance between the actual ODE state
    and the linear interpolation between start and end at each timestep.
    Shows mean +/- std across samples.
    """
    deviations_1rf = []
    deviations_2rf = []

    for i in range(n_samples):
        x_clean = jnp.array(test_images[i:i + 1])
        rng, mask_rng = jax.random.split(rng)
        x0 = get_masked_input(x_clean, mask_rng)

        _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
        _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

        for traj, dev_list in [(traj_1rf, deviations_1rf),
                               (traj_2rf, deviations_2rf)]:
            start = traj[0].flatten()
            end = traj[-1].flatten()
            devs = []
            for step_idx in range(len(traj)):
                t = step_idx / (len(traj) - 1)
                lerp = (1 - t) * start + t * end
                dev = np.linalg.norm(traj[step_idx].flatten() - lerp)
                devs.append(dev)
            dev_list.append(devs)

    devs_1rf = np.array(deviations_1rf)  # (n_samples, steps+1)
    devs_2rf = np.array(deviations_2rf)
    t_axis = np.linspace(0, 1, steps + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    mean_1rf = devs_1rf.mean(axis=0)
    std_1rf = devs_1rf.std(axis=0)
    mean_2rf = devs_2rf.mean(axis=0)
    std_2rf = devs_2rf.std(axis=0)

    ax.plot(t_axis, mean_1rf, "o-", label="1-RF", markersize=2, linewidth=2)
    ax.fill_between(t_axis, mean_1rf - std_1rf, mean_1rf + std_1rf, alpha=0.2)
    ax.plot(t_axis, mean_2rf, "s-", label="2-RF", markersize=2, linewidth=2)
    ax.fill_between(t_axis, mean_2rf - std_2rf, mean_2rf + std_2rf, alpha=0.2)

    ax.set_xlabel("Time t")
    ax.set_ylabel("L2 Deviation from Straight Line")
    ax.set_title(f"Trajectory Deviation from Straight Line (n={n_samples})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "deviation_from_straight.png", dpi=150)
    plt.close(fig)


def plot_multi_sample_pca(state_1rf, state_2rf, test_images, rng,
                          n_samples=15, steps=50):
    """Overlay multiple trajectory projections in shared PCA space.

    Shows n_samples trajectories for each model, all projected into the same
    PCA space. Makes the statistical difference between 1-RF and 2-RF visible.
    """
    all_points = []
    traj_info = []  # (model, sample_idx, n_points)

    for i in range(n_samples):
        x_clean = jnp.array(test_images[i:i + 1])
        rng, mask_rng = jax.random.split(rng)
        x0 = get_masked_input(x_clean, mask_rng)

        _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
        _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

        pts_1rf = np.stack([t.squeeze(0).flatten() for t in traj_1rf])
        pts_2rf = np.stack([t.squeeze(0).flatten() for t in traj_2rf])
        all_points.append(pts_1rf)
        traj_info.append(("1rf", i, len(pts_1rf)))
        all_points.append(pts_2rf)
        traj_info.append(("2rf", i, len(pts_2rf)))

    all_pts = np.concatenate(all_points, axis=0)
    pca = PCA(n_components=2)
    all_2d = pca.fit_transform(all_pts)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    offset = 0
    for model, sample_idx, n_pts in traj_info:
        pts_2d = all_2d[offset:offset + n_pts]
        offset += n_pts
        ax_idx = 0 if model == "1rf" else 1
        ax = axes[ax_idx]
        # Draw straight line from start to end
        ax.plot([pts_2d[0, 0], pts_2d[-1, 0]],
                [pts_2d[0, 1], pts_2d[-1, 1]],
                color="gray", linewidth=0.5, alpha=0.4)
        # Draw actual trajectory
        color = plt.cm.tab20(sample_idx % 20)
        ax.plot(pts_2d[:, 0], pts_2d[:, 1], "-", color=color,
                linewidth=1.0, alpha=0.7)
        ax.plot(*pts_2d[0], "o", color=color, markersize=3, alpha=0.6)
        ax.plot(*pts_2d[-1], "s", color=color, markersize=3, alpha=0.6)

    for ax_idx, title in enumerate(["1-RF Trajectories", "2-RF Trajectories"]):
        axes[ax_idx].set_title(f"{title} (n={n_samples})")
        axes[ax_idx].set_xlabel("PC1")
        axes[ax_idx].set_ylabel("PC2")
        axes[ax_idx].grid(True, alpha=0.3)

    fig.suptitle("Multi-Sample PCA Trajectories (gray = straight line)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "multi_sample_pca.png", dpi=150)
    plt.close(fig)


def plot_velocity_consistency(state_1rf, state_2rf, test_images, rng,
                              n_samples=20, steps=50):
    """Plot how much the velocity direction changes along each trajectory.

    For a perfectly straight trajectory, the velocity is constant at every step.
    Measures cosine similarity between velocity at each step and the overall
    displacement direction. Shows mean +/- std across samples.
    """
    cosines_1rf = []
    cosines_2rf = []

    for i in range(n_samples):
        x_clean = jnp.array(test_images[i:i + 1])
        rng, mask_rng = jax.random.split(rng)
        x0 = get_masked_input(x_clean, mask_rng)

        _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
        _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

        for traj, cos_list in [(traj_1rf, cosines_1rf),
                               (traj_2rf, cosines_2rf)]:
            # Overall displacement direction
            disp = (traj[-1].flatten() - traj[0].flatten())
            disp_norm = np.linalg.norm(disp)
            if disp_norm < 1e-8:
                continue
            disp_unit = disp / disp_norm

            step_cosines = []
            for j in range(len(traj) - 1):
                v = (traj[j + 1].flatten() - traj[j].flatten())
                v_norm = np.linalg.norm(v)
                if v_norm < 1e-8:
                    step_cosines.append(1.0)
                    continue
                cos_sim = np.dot(v / v_norm, disp_unit)
                step_cosines.append(float(cos_sim))
            cos_list.append(step_cosines)

    cos_1rf = np.array(cosines_1rf)  # (n_samples, steps)
    cos_2rf = np.array(cosines_2rf)
    t_axis = np.linspace(0, 1, steps, endpoint=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: cosine similarity over time
    ax = axes[0]
    mean_1rf = cos_1rf.mean(axis=0)
    std_1rf = cos_1rf.std(axis=0)
    mean_2rf = cos_2rf.mean(axis=0)
    std_2rf = cos_2rf.std(axis=0)

    ax.plot(t_axis, mean_1rf, "o-", label="1-RF", markersize=2, linewidth=2)
    ax.fill_between(t_axis, mean_1rf - std_1rf, mean_1rf + std_1rf, alpha=0.2)
    ax.plot(t_axis, mean_2rf, "s-", label="2-RF", markersize=2, linewidth=2)
    ax.fill_between(t_axis, mean_2rf - std_2rf, mean_2rf + std_2rf, alpha=0.2)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Cosine Similarity with Displacement")
    ax.set_title("Velocity Direction Consistency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(min(0.95, ax.get_ylim()[0]), 1.005)

    # Right: histogram of per-step cosine similarities
    ax = axes[1]
    ax.hist(cos_1rf.flatten(), bins=50, alpha=0.6, label="1-RF", density=True)
    ax.hist(cos_2rf.flatten(), bins=50, alpha=0.6, label="2-RF", density=True)
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Density")
    ax.set_title("Velocity Consistency Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Velocity Consistency (n={n_samples})", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "velocity_consistency.png", dpi=150)
    plt.close(fig)


def _img_to_uint8(arr):
    """Convert float [0,1] image array to uint8 [0,255]."""
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def create_denoising_gif(state_1rf, state_2rf, test_images, rng,
                         n_samples=4, steps=50, fps=8):
    """Create animated GIF comparing 1-RF and 2-RF denoising step by step.

    Shows n_samples images side by side, with 1-RF on top row and 2-RF on
    bottom row. Each frame shows the ODE state at one timestep.
    Subsamples to ~25 frames for reasonable file size.
    """
    # Pick samples and generate trajectories
    trajs_1rf = []
    trajs_2rf = []
    masked_inputs = []
    ground_truths = []

    for i in range(n_samples):
        x_clean = jnp.array(test_images[i:i + 1])
        rng, mask_rng = jax.random.split(rng)
        x0 = get_masked_input(x_clean, mask_rng)

        _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
        _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

        trajs_1rf.append(traj_1rf)
        trajs_2rf.append(traj_2rf)
        masked_inputs.append(np.array(x0))
        ground_truths.append(np.array(x_clean))

    # Subsample frames for reasonable GIF size
    n_total = len(trajs_1rf[0])  # steps + 1
    if n_total > 30:
        # Subsample: keep first, last, and evenly spaced frames
        indices = sorted(set([0] + list(np.linspace(0, n_total - 1, 25,
                                                     dtype=int)) + [n_total - 1]))
    else:
        indices = list(range(n_total))

    # Layout: scale up 28x28 images for visibility
    scale = 4
    img_sz = IMG_SIZE * scale
    pad = 2
    # Columns: Ground Truth | Masked | 1-RF | 2-RF (for each sample)
    # But for a clean GIF, do: rows = samples, show 1-RF and 2-RF evolving
    # Layout: left half = 1-RF, right half = 2-RF, rows = samples
    # With headers
    header_h = 24
    col_w = img_sz + pad
    # Columns per side: 1 (just the current state)
    # Total: [GT | Masked | 1-RF state | 2-RF state] per sample row
    n_cols = 4  # GT, masked, 1-RF, 2-RF
    total_w = n_cols * col_w + pad
    total_h = header_h + n_samples * (img_sz + pad) + pad

    frames = []
    for frame_idx in indices:
        t_val = frame_idx / (n_total - 1)
        # Create frame
        frame = Image.new("L", (total_w, total_h), 40)  # dark gray background
        draw = ImageDraw.Draw(frame)

        # Header text
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        except (OSError, IOError):
            font = ImageFont.load_default()

        labels = ["GT", "Masked", "1-RF", "2-RF"]
        for c, label in enumerate(labels):
            x_pos = pad + c * col_w + col_w // 2 - len(label) * 3
            draw.text((x_pos, 4), label, fill=220, font=font)

        # Draw step info
        step_text = f"t={t_val:.2f}"
        draw.text((total_w - 50, 4), step_text, fill=180, font=font)

        for row in range(n_samples):
            y_off = header_h + row * (img_sz + pad)

            # Ground truth
            gt = _img_to_uint8(ground_truths[row][0, :, :, 0])
            gt_img = Image.fromarray(gt).resize((img_sz, img_sz), Image.NEAREST)
            frame.paste(gt_img, (pad, y_off))

            # Masked input
            mi = _img_to_uint8(masked_inputs[row][0, :, :, 0])
            mi_img = Image.fromarray(mi).resize((img_sz, img_sz), Image.NEAREST)
            frame.paste(mi_img, (pad + col_w, y_off))

            # 1-RF at this step
            rf1 = _img_to_uint8(trajs_1rf[row][frame_idx][0, :, :, 0])
            rf1_img = Image.fromarray(rf1).resize((img_sz, img_sz), Image.NEAREST)
            frame.paste(rf1_img, (pad + 2 * col_w, y_off))

            # 2-RF at this step
            rf2 = _img_to_uint8(trajs_2rf[row][frame_idx][0, :, :, 0])
            rf2_img = Image.fromarray(rf2).resize((img_sz, img_sz), Image.NEAREST)
            frame.paste(rf2_img, (pad + 3 * col_w, y_off))

        frames.append(frame)

    # Hold the last frame longer
    durations = [1000 // fps] * len(frames)
    durations[-1] = 2000  # 2 second pause on final frame

    out_path = OUTPUT_DIR / "denoising_comparison.gif"
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0)


def _error_heatmap(current, final, scale, max_err):
    """Render |current - final| as a hot-colormap RGB image.

    Returns a PIL RGB Image of size (scale*H, scale*W).
    Bright = large error (still changing), dark = converged.
    """
    err = np.abs(current - final)
    err = np.clip(err / max(max_err, 1e-6), 0, 1)
    # Use matplotlib's 'hot' colormap (black -> red -> yellow -> white)
    cmap = plt.cm.hot
    rgba = cmap(err)  # (H, W, 4) float
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(rgb).resize(
        (scale * err.shape[1], scale * err.shape[0]), Image.NEAREST)
    return img


def create_slow_motion_gif(state_1rf, state_2rf, test_images, rng,
                           n_samples=4, steps=50, frame_ms=300):
    """Slow-motion GIF with error residual heatmaps.

    Layout per row: GT | Input | 1-RF | 1-RF err | 2-RF | 2-RF err
    Error columns show |x_t - x_final| with a hot colormap.
    Bright = still changing, dark/black = converged.
    """
    trajs_1rf = []
    trajs_2rf = []
    masked_inputs = []
    ground_truths = []

    for i in range(n_samples):
        x_clean = jnp.array(test_images[i:i + 1])
        rng, mask_rng = jax.random.split(rng)
        x0 = get_masked_input(x_clean, mask_rng)

        _, traj_1rf = solve_ode_fast(state_1rf, x0, steps, return_trajectory=True)
        _, traj_2rf = solve_ode_fast(state_2rf, x0, steps, return_trajectory=True)

        trajs_1rf.append(traj_1rf)
        trajs_2rf.append(traj_2rf)
        masked_inputs.append(np.array(x0))
        ground_truths.append(np.array(x_clean))

    n_total = len(trajs_1rf[0])  # steps + 1

    # Compute global max error for consistent colormap scaling
    max_err = 0.0
    for row in range(n_samples):
        final_1rf = trajs_1rf[row][-1][0, :, :, 0]
        final_2rf = trajs_2rf[row][-1][0, :, :, 0]
        for fi in range(n_total):
            e1 = np.abs(trajs_1rf[row][fi][0, :, :, 0] - final_1rf).max()
            e2 = np.abs(trajs_2rf[row][fi][0, :, :, 0] - final_2rf).max()
            max_err = max(max_err, float(e1), float(e2))

    indices = list(range(n_total))

    scale = 5
    img_sz = IMG_SIZE * scale
    pad = 3
    header_h = 32
    bar_h = 14
    sep_w = 6  # separator between 1-RF block and 2-RF block
    col_w = img_sz + pad
    # Columns: GT | Input | sep | 1-RF | 1-RF err | sep | 2-RF | 2-RF err
    total_w = 2 * col_w + sep_w + 2 * col_w + sep_w + 2 * col_w + pad
    total_h = header_h + bar_h + 4 + n_samples * (img_sz + pad) + pad

    # Column x-offsets
    x_gt = pad
    x_input = pad + col_w
    x_1rf = pad + 2 * col_w + sep_w
    x_1rf_err = x_1rf + col_w
    x_2rf = x_1rf_err + col_w + sep_w
    x_2rf_err = x_2rf + col_w

    C_1RF = (70, 130, 210)
    C_2RF = (255, 160, 50)
    C_WHITE = (220, 220, 220)
    C_BAR_BG = (60, 60, 60)

    frames = []
    for frame_idx in indices:
        t_val = frame_idx / (n_total - 1)
        frame = Image.new("RGB", (total_w, total_h), (30, 30, 30))
        draw = ImageDraw.Draw(frame)

        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
            font_sm = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        except (OSError, IOError):
            font = ImageFont.load_default()
            font_sm = font

        # Column headers
        for x_off, label, color in [
            (x_gt, "GT", C_WHITE), (x_input, "Input", C_WHITE),
            (x_1rf, "1-RF", C_1RF), (x_1rf_err, "residual", C_1RF),
            (x_2rf, "2-RF", C_2RF), (x_2rf_err, "residual", C_2RF),
        ]:
            draw.text((x_off + img_sz // 2, 6), label, fill=color,
                      font=font, anchor="mt")

        # Progress bar
        bar_y = header_h
        bar_x = pad
        bar_w = total_w - 2 * pad
        draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
                        fill=C_BAR_BG)
        half_w = bar_w // 2 - 2
        fill_w = int(half_w * t_val)
        draw.rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h],
                        fill=C_1RF)
        draw.rectangle([bar_x + half_w + 4, bar_y,
                         bar_x + half_w + 4 + fill_w, bar_y + bar_h],
                        fill=C_2RF)
        step_text = f"step {frame_idx}/{steps}  t={t_val:.2f}"
        draw.text((bar_x + bar_w // 2, bar_y + bar_h // 2), step_text,
                  fill=(200, 200, 200), font=font_sm, anchor="mm")

        row_start = header_h + bar_h + 4
        for row in range(n_samples):
            y_off = row_start + row * (img_sz + pad)

            # GT
            gt = _img_to_uint8(ground_truths[row][0, :, :, 0])
            gt_rgb = Image.fromarray(gt).convert("RGB").resize(
                (img_sz, img_sz), Image.NEAREST)
            frame.paste(gt_rgb, (x_gt, y_off))

            # Input
            mi = _img_to_uint8(masked_inputs[row][0, :, :, 0])
            mi_rgb = Image.fromarray(mi).convert("RGB").resize(
                (img_sz, img_sz), Image.NEAREST)
            frame.paste(mi_rgb, (x_input, y_off))

            # 1-RF reconstruction
            rf1_arr = trajs_1rf[row][frame_idx][0, :, :, 0]
            rf1 = _img_to_uint8(rf1_arr)
            rf1_rgb = Image.fromarray(rf1).convert("RGB").resize(
                (img_sz, img_sz), Image.NEAREST)
            frame.paste(rf1_rgb, (x_1rf, y_off))

            # 1-RF error heatmap
            final_1rf = trajs_1rf[row][-1][0, :, :, 0]
            err1_img = _error_heatmap(rf1_arr, final_1rf, scale, max_err)
            frame.paste(err1_img, (x_1rf_err, y_off))

            # 2-RF reconstruction
            rf2_arr = trajs_2rf[row][frame_idx][0, :, :, 0]
            rf2 = _img_to_uint8(rf2_arr)
            rf2_rgb = Image.fromarray(rf2).convert("RGB").resize(
                (img_sz, img_sz), Image.NEAREST)
            frame.paste(rf2_rgb, (x_2rf, y_off))

            # 2-RF error heatmap
            final_2rf = trajs_2rf[row][-1][0, :, :, 0]
            err2_img = _error_heatmap(rf2_arr, final_2rf, scale, max_err)
            frame.paste(err2_img, (x_2rf_err, y_off))

        frames.append(frame)

    # Timing: hold first and last frames longer
    durations = [frame_ms] * len(frames)
    durations[0] = 1500
    durations[-1] = 3000

    out_path = OUTPUT_DIR / "slow_motion_comparison.gif"
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0)


# ============================================================
# CHECKPOINTING
# ============================================================

def save_checkpoint(state, path):
    """Save train state params as numpy arrays."""
    params_np = jax.tree.map(np.array, state.params)
    np.savez(path, **{str(i): v for i, v in enumerate(jax.tree.leaves(params_np))})
    # Also save the tree structure
    treedef = jax.tree.structure(state.params)
    import pickle
    with open(str(path) + ".tree", "wb") as f:
        pickle.dump(treedef, f)


def load_checkpoint(state, path):
    """Load params from checkpoint into existing train state."""
    import pickle
    data = np.load(str(path) + ".npz")
    with open(str(path) + ".tree", "rb") as f:
        treedef = pickle.load(f)
    leaves = [jnp.array(data[str(i)]) for i in range(len(data.files))]
    params = treedef.unflatten(leaves)
    return state.replace(params=params)


# ============================================================
# MAIN
# ============================================================

def _make_dummy_state(rng):
    """Create a dummy train state for loading checkpoints."""
    return create_train_state(rng, total_steps=1)


def main():
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")
    print(f"Architecture: dim={HIDDEN_DIM}, depth={DEPTH}, heads={NUM_HEADS}")
    print(f"Mask mode: {MASK_MODE}")

    rng = jax.random.PRNGKey(42)

    # --- Data ---
    print("\nLoading MNIST...")
    train_images, _ = load_mnist(train=True)
    test_images, _ = load_mnist(train=False)
    print(f"Train: {train_images.shape}, Test: {test_images.shape}")

    loss_1rf = None
    loss_2rf = None

    # =============================================
    # PHASE 1: Train 1-RF
    # =============================================
    ckpt_1rf = CHECKPOINT_DIR / "1rf_model"
    rng, train_rng = jax.random.split(rng)

    if (Path(str(ckpt_1rf) + ".npz")).exists():
        print("\n" + "=" * 60)
        print("PHASE 1: Loading 1-RF checkpoint (already trained)")
        print("=" * 60)
        state_1rf = _make_dummy_state(train_rng)
        state_1rf = load_checkpoint(state_1rf, ckpt_1rf)
        print(f"Loaded 1-RF model ({count_params(state_1rf.params):,} params)")
    else:
        print("\n" + "=" * 60)
        print("PHASE 1: Training 1-RF Model")
        print("=" * 60)
        state_1rf, loss_1rf = train_rf(
            train_images, EPOCHS, "1-RF", train_rng,
        )
        save_checkpoint(state_1rf, ckpt_1rf)
        print("1-RF model saved.")

    # =============================================
    # PHASE 2: Generate Reflow Data
    # =============================================
    reflow_path = DATA_DIR / "reflow_pairs.npz"

    if reflow_path.exists():
        print("\n" + "=" * 60)
        print("PHASE 2: Loading Reflow data (already generated)")
        print("=" * 60)
        data = np.load(reflow_path)
        reflow_x0, reflow_x1_hat = data["x0"], data["x1_hat"]
        print(f"Loaded {reflow_x0.shape[0]} reflow pairs")
    else:
        print("\n" + "=" * 60)
        print("PHASE 2: Generating Reflow Data")
        print("=" * 60)
        rng, reflow_rng = jax.random.split(rng)
        reflow_x0, reflow_x1_hat = generate_reflow_data(
            state_1rf, train_images, reflow_rng, steps=REFLOW_ODE_STEPS,
        )
        np.savez(reflow_path, x0=reflow_x0, x1_hat=reflow_x1_hat)
        print(f"Reflow data saved: {reflow_x0.shape[0]} pairs -> {reflow_path}")

    # =============================================
    # PHASE 3: Train 2-RF
    # =============================================
    ckpt_2rf = CHECKPOINT_DIR / "2rf_model"
    rng, train2_rng = jax.random.split(rng)

    if (Path(str(ckpt_2rf) + ".npz")).exists():
        print("\n" + "=" * 60)
        print("PHASE 3: Loading 2-RF checkpoint (already trained)")
        print("=" * 60)
        state_2rf = _make_dummy_state(train2_rng)
        state_2rf = load_checkpoint(state_2rf, ckpt_2rf)
        print(f"Loaded 2-RF model ({count_params(state_2rf.params):,} params)")
    else:
        print("\n" + "=" * 60)
        print("PHASE 3: Training 2-RF Model")
        print("=" * 60)
        state_2rf, loss_2rf = train_rf(
            train_images, EPOCHS, "2-RF", train2_rng,
            reflow_x0=reflow_x0, reflow_x1=reflow_x1_hat,
        )
        save_checkpoint(state_2rf, ckpt_2rf)
        print("2-RF model saved.")

    # =============================================
    # PHASE 4: Evaluation
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 4: Evaluation & Visualization")
    print("=" * 60)

    # In random mode, use a single mask for all evaluation samples
    # so comparisons are fair (like fixed mode but with a random shape).
    global _EVAL_MASK
    if MASK_MODE == "random":
        eval_np_rng = np.random.default_rng(42)
        _EVAL_MASK = jnp.array(generate_random_masks(eval_np_rng, 1))
        print("Using single random mask for all evaluation samples.")

    if loss_1rf is not None and loss_2rf is not None:
        plot_loss_curves(loss_1rf, loss_2rf)
        print("Saved: loss_curves.png")

    # Use same rng for both models so they get identical random masks
    steps_list = [1, 2, 5, 10, 20, 50]
    rng, eval_rng = jax.random.split(rng)
    print("Computing MSE vs steps (1-RF)...")
    mse_1rf = evaluate_mse_vs_steps(state_1rf, test_images, eval_rng, steps_list)
    print("Computing MSE vs steps (2-RF)...")
    mse_2rf = evaluate_mse_vs_steps(state_2rf, test_images, eval_rng, steps_list)
    plot_mse_vs_steps(mse_1rf, mse_2rf)
    print("Saved: mse_vs_steps.png")

    print(f"\n  {'Steps':>6}  {'1-RF':>10}  {'2-RF':>10}")
    for s in steps_list:
        print(f"  {s:>6}  {mse_1rf[s]:>10.6f}  {mse_2rf[s]:>10.6f}")

    rng, str_rng = jax.random.split(rng)
    print("\nComputing trajectory straightness...")
    mean_1rf, std_1rf = compute_straightness(state_1rf, test_images, str_rng)
    mean_2rf, std_2rf = compute_straightness(state_2rf, test_images, str_rng)
    print(f"  1-RF straightness ratio: {mean_1rf:.4f} +/- {std_1rf:.4f}")
    print(f"  2-RF straightness ratio: {mean_2rf:.4f} +/- {std_2rf:.4f}")

    rng, vis_rng, pca_rng, umap_rng = jax.random.split(rng, 4)
    print("\nGenerating visual comparison...")
    plot_visual_comparison(state_1rf, state_2rf, test_images, vis_rng)
    print("Saved: visual_comparison.png")

    print("Generating PCA trajectory plot...")
    plot_pca_trajectories(state_1rf, state_2rf, test_images, pca_rng)
    print("Saved: pca_trajectories.png")

    print("Generating UMAP trajectory plot...")
    plot_umap_trajectories(state_1rf, state_2rf, test_images, umap_rng)
    print("Saved: umap_trajectories.png")

    rng, dev_rng, multi_rng, vel_rng = jax.random.split(rng, 4)
    print("Generating deviation-from-straight plot...")
    plot_deviation_from_straight(state_1rf, state_2rf, test_images, dev_rng)
    print("Saved: deviation_from_straight.png")

    print("Generating multi-sample PCA plot...")
    plot_multi_sample_pca(state_1rf, state_2rf, test_images, multi_rng)
    print("Saved: multi_sample_pca.png")

    print("Generating velocity consistency plot...")
    plot_velocity_consistency(state_1rf, state_2rf, test_images, vel_rng)
    print("Saved: velocity_consistency.png")

    rng, gif_rng, slow_rng = jax.random.split(rng, 3)
    print("Generating denoising comparison GIF...")
    create_denoising_gif(state_1rf, state_2rf, test_images, gif_rng)
    print("Saved: denoising_comparison.gif")

    print("Generating slow-motion comparison GIF...")
    create_slow_motion_gif(state_1rf, state_2rf, test_images, slow_rng)
    print("Saved: slow_motion_comparison.gif")

    print("\n" + "=" * 60)
    print("All done! Check the outputs/ directory for results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
