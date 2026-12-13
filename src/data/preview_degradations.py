from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image, ImageOps

from src.data.degradations import (
    gaussian_noise,
    salt_pepper_noise,
    gaussian_blur,
    motion_blur,
    create_colorization_pair,
    reconstruct_rgb,
    create_sr_pair,
    bicubic_upsample
)


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data/raw/train"

STATS_PATH = (
    ROOT / "results/metrics/full_dataset_statistics.csv"
)

FIGURE_DIR = ROOT / "results/figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PATCH_SIZE = 256

rng = np.random.default_rng(42)


# ==================================================
# 2. Select a colourful training image
# ==================================================

stats = pd.read_csv(
    STATS_PATH,
    dtype={"image_id": str}
)

candidates = stats[
    (stats["split"] == "train")
    & (stats["color_spread"] > 0.15)
]

row = candidates.iloc[0]

image_path = IMAGE_DIR / f"{row['image_id']}.jpg"

with Image.open(image_path) as image:

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # Centre crop instead of distorting aspect ratio
    left = (image.width - PATCH_SIZE) // 2
    top = (image.height - PATCH_SIZE) // 2

    image = image.crop((
        left,
        top,
        left + PATCH_SIZE,
        top + PATCH_SIZE
    ))

    original = (
        np.asarray(image, dtype=np.float32) / 255.0
    )


# ==================================================
# 3. Generate degraded images
# ==================================================

noisy = gaussian_noise(
    original, sigma=25, rng=rng
)

salt_pepper = salt_pepper_noise(
    original, amount=0.05, rng=rng
)

gaussian_blurred = gaussian_blur(
    original, sigma=2.0
)

motion_blurred = motion_blur(
    original,
    kernel_size=15,
    angle=45
)

L, ab = create_colorization_pair(original)

grayscale = reconstruct_rgb(
    L, np.zeros_like(ab)
)

reconstructed = reconstruct_rgb(L, ab)

lr, hr = create_sr_pair(original, scale=4)

bicubic = bicubic_upsample(lr, scale=4)


# ==================================================
# 4. Validate outputs
# ==================================================

assert original.shape == (256, 256, 3)

assert noisy.shape == original.shape
assert salt_pepper.shape == original.shape
assert gaussian_blurred.shape == original.shape
assert motion_blurred.shape == original.shape

assert L.shape == (256, 256, 1)
assert ab.shape == (256, 256, 2)

assert lr.shape == (64, 64, 3)
assert hr.shape == (256, 256, 3)
assert bicubic.shape == hr.shape

for output in [
    noisy,
    salt_pepper,
    gaussian_blurred,
    motion_blurred,
    grayscale,
    reconstructed,
    lr,
    bicubic
]:

    assert np.isfinite(output).all()

    assert output.min() >= 0.0
    assert output.max() <= 1.0

print("=" * 60)
print("PhotoReviveAI - Degradation Preview")
print("=" * 60)

print("Selected image:", image_path.name)

print("Original shape:", original.shape)
print("Gaussian noise shape:", noisy.shape)
print("Salt-and-pepper shape:", salt_pepper.shape)
print("Gaussian blur shape:", gaussian_blurred.shape)
print("Motion blur shape:", motion_blurred.shape)
print("LAB input shape:", L.shape)
print("LAB target shape:", ab.shape)
print("Low-resolution shape:", lr.shape)
print("High-resolution shape:", hr.shape)

roundtrip_error = np.abs(
    original - reconstructed
).mean()

print("LAB round-trip MAE:", roundtrip_error)

print("All shape and range checks passed.")


# ==================================================
# 5. Visualize results
# ==================================================

images = [
    (original, "Original RGB"),
    (grayscale, "Grayscale / LAB"),
    (noisy, "Gaussian Noise"),
    (salt_pepper, "Salt-and-Pepper Noise"),
    (gaussian_blurred, "Gaussian Blur"),
    (motion_blurred, "Motion Blur"),
    (lr, "Low Resolution (64 x 64)"),
    (bicubic, "Bicubic Upsampling")
]

fig, axes = plt.subplots(
    2, 4,
    figsize=(16, 9)
)

for ax, (image, title) in zip(
    axes.flat, images
):

    ax.imshow(
        image,
        interpolation="nearest"
    )

    ax.set_title(title)

    ax.axis("off")

fig.suptitle(
    "PhotoReviveAI - Synthetic Image Degradations",
    fontsize=18
)

plt.tight_layout()

output_path = (
    FIGURE_DIR / "degradation_preview.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Figure saved:", output_path)
print("=" * 60)