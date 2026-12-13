from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from skimage.color import rgb2lab, lab2rgb


# ==================================================
# 1. Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data" / "raw" / "pilot"

METADATA_PATH = (
    ROOT / "data" / "raw" / "metadata"
    / "pilot_metadata.csv"
)

FIGURE_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Load metadata
# ==================================================

df = pd.read_csv(
    METADATA_PATH,
    dtype={"image_id": str}
)

print("=" * 60)
print("PhotoReviveAI - Pilot Image Exploration")
print("=" * 60)

print("\nMetadata records:", len(df))
print("Unique image IDs:", df["image_id"].nunique())
print("Downloaded JPG files:", len(list(IMAGE_DIR.glob("*.jpg"))))

print("\nImage dimension statistics:")
print(df[["width", "height"]].describe())


# ==================================================
# 3. Validate downloaded images
# ==================================================

records = []

for row in df.itertuples(index=False):

    image_path = IMAGE_DIR / row.filename

    try:
        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            array = np.asarray(image)

            records.append({
                "image_id": row.image_id,
                "width": image.width,
                "height": image.height,
                "channels": array.shape[2],
                "mean_intensity": float(array.mean()),
                "std_intensity": float(array.std()),
                "file_size_kb": round(
                    image_path.stat().st_size / 1024, 2
                ),
                "valid": True
            })

    except Exception as error:

        print(f"Invalid image: {image_path.name}")
        print("Error:", error)

        records.append({
            "image_id": row.image_id,
            "valid": False
        })


quality_df = pd.DataFrame(records)

quality_df.to_csv(
    METRICS_DIR / "pilot_image_statistics.csv",
    index=False
)

valid_df = df[
    df["image_id"].isin(
        quality_df.loc[
            quality_df["valid"], "image_id"
        ]
    )
].reset_index(drop=True)

print("\nValid images:", len(valid_df))
print("Invalid images:", len(df) - len(valid_df))

if valid_df.empty:
    raise RuntimeError("No valid images found.")


# ==================================================
# 4. Visualize sample images
# ==================================================

sample_count = min(12, len(valid_df))

fig, axes = plt.subplots(
    3, 4,
    figsize=(16, 12)
)

for ax in axes.flat:
    ax.axis("off")

for i in range(sample_count):

    row = valid_df.iloc[i]

    with Image.open(IMAGE_DIR / row["filename"]) as image:

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        axes.flat[i].imshow(image)

        axes.flat[i].set_title(
            f"{image.width} x {image.height}"
        )

fig.suptitle(
    "PhotoReviveAI - Pilot Dataset Samples",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "pilot_image_samples.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# 5. Explore a single RGB image
# ==================================================

image_path = IMAGE_DIR / valid_df.iloc[0]["filename"]

with Image.open(image_path) as image:

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    rgb = np.asarray(image).copy()


print("\nSelected image:", image_path.name)

print("\nNumPy representation:")
print("Shape:", rgb.shape)
print("Data type:", rgb.dtype)
print("Minimum pixel value:", rgb.min())
print("Maximum pixel value:", rgb.max())

print("\nFirst pixel RGB values:")
print(rgb[0, 0])


# ==================================================
# 6. Normalize and convert to PyTorch
# ==================================================

normalized = rgb.astype(np.float32) / 255.0

tensor = torch.from_numpy(normalized)

tensor_chw = tensor.permute(2, 0, 1)

tensor_bchw = tensor_chw.unsqueeze(0)

print("\nNormalized image:")
print("Minimum:", normalized.min())
print("Maximum:", normalized.max())
print("Data type:", normalized.dtype)

print("\nTensor representations:")
print("HWC:", tuple(tensor.shape))
print("CHW:", tuple(tensor_chw.shape))
print("BCHW:", tuple(tensor_bchw.shape))
print("Tensor device:", tensor_bchw.device)


# ==================================================
# 7. Extract RGB channels
# ==================================================

red = rgb[:, :, 0]
green = rgb[:, :, 1]
blue = rgb[:, :, 2]

fig, axes = plt.subplots(
    1, 4,
    figsize=(18, 5)
)

axes[0].imshow(rgb)
axes[0].set_title("Original RGB")

axes[1].imshow(red, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Red Channel")

axes[2].imshow(green, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Green Channel")

axes[3].imshow(blue, cmap="gray", vmin=0, vmax=255)
axes[3].set_title("Blue Channel")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "rgb_channel_exploration.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# 8. Convert RGB to LAB colour space
# ==================================================

lab = rgb2lab(normalized)

lightness = lab[:, :, 0]
a_channel = lab[:, :, 1]
b_channel = lab[:, :, 2]

print("\nLAB colour space:")
print("LAB shape:", lab.shape)

print(
    "L channel range:",
    round(float(lightness.min()), 3),
    round(float(lightness.max()), 3)
)

print(
    "a channel range:",
    round(float(a_channel.min()), 3),
    round(float(a_channel.max()), 3)
)

print(
    "b channel range:",
    round(float(b_channel.min()), 3),
    round(float(b_channel.max()), 3)
)


# Remove colour information
gray_lab = lab.copy()
gray_lab[:, :, 1:] = 0

gray_rgb = lab2rgb(gray_lab)


# ==================================================
# 9. Visualize LAB channels
# ==================================================

fig, axes = plt.subplots(
    1, 5,
    figsize=(20, 5)
)

axes[0].imshow(rgb)
axes[0].set_title("Original RGB")

axes[1].imshow(lightness, cmap="gray", vmin=0, vmax=100)
axes[1].set_title("L - Lightness")

axes[2].imshow(a_channel, cmap="RdYlGn_r")
axes[2].set_title("a - Green / Red")

axes[3].imshow(b_channel, cmap="coolwarm")
axes[3].set_title("b - Blue / Yellow")

axes[4].imshow(gray_rgb)
axes[4].set_title("Without Colour")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "lab_channel_exploration.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


print("\n" + "=" * 60)
print("Pilot exploration completed.")
print("Figures saved to:", FIGURE_DIR)
print("Statistics saved to:", METRICS_DIR)
print("=" * 60)