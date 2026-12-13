import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from tqdm import tqdm


# ==================================================
# 1. Project paths and configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
METADATA_DIR = RAW_DIR / "metadata"

FIGURE_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_COUNTS = {
    "train": 8000,
    "validation": 1000,
    "test": 1000
}


# ==================================================
# 2. Load dataset manifests
# ==================================================

def load_manifests():

    manifests = {}

    all_ids = set()
    all_hashes = set()

    for split, expected in EXPECTED_COUNTS.items():

        path = METADATA_DIR / f"{split}_manifest.csv"

        df = pd.read_csv(
            path,
            dtype={
                "image_id": str,
                "sha256": str
            }
        )

        if len(df) != expected:
            raise RuntimeError(
                f"Incorrect record count for {split}"
            )

        ids = set(df["image_id"])
        hashes = set(df["sha256"])

        if len(ids) != expected:
            raise RuntimeError(
                f"Duplicate IDs in {split}"
            )

        if len(hashes) != expected:
            raise RuntimeError(
                f"Duplicate hashes in {split}"
            )

        if all_ids.intersection(ids):
            raise RuntimeError("Cross-split ID leakage")

        if all_hashes.intersection(hashes):
            raise RuntimeError("Cross-split hash leakage")

        all_ids.update(ids)
        all_hashes.update(hashes)

        expected_files = set(df["filename"])

        actual_files = {
            path.name
            for path in (RAW_DIR / split).glob("*.jpg")
        }

        if expected_files != actual_files:
            raise RuntimeError(
                f"File and manifest mismatch in {split}"
            )

        manifests[split] = df

        print(
            f"{split}: {len(df):,} records verified"
        )

    print("\nCross-split ID overlap: 0")
    print("Cross-split exact hash overlap: 0")

    return manifests


# ==================================================
# 3. Analyze individual photographs
# ==================================================

def analyze_image(row, split):

    image_path = RAW_DIR / split / row.filename

    with Image.open(image_path) as image:

        image.load()

        image = ImageOps.exif_transpose(image)

        width, height = image.size

        if image.mode != "RGB":
            raise ValueError("Unexpected image mode")

        if (width, height) != (row.width, row.height):
            raise ValueError("Image dimension mismatch")

        # Verify the original pixel hash
        hasher = hashlib.sha256()

        hasher.update(
            f"{width}x{height}:RGB".encode()
        )

        hasher.update(image.tobytes())

        actual_hash = hasher.hexdigest()

        if actual_hash != row.sha256:
            raise ValueError("Pixel hash mismatch")

        # Keep the test set untouched for model development.
        # Perform only integrity checks on test images.
        if split == "test":
            return None

        # Use a smaller thumbnail for statistical analysis
        image.thumbnail((128, 128))

        rgb = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        red = rgb[:, :, 0]
        green = rgb[:, :, 1]
        blue = rgb[:, :, 2]

        # Approximate grayscale intensity
        gray = (
            0.299 * red
            + 0.587 * green
            + 0.114 * blue
        )

        # Simple RGB colour-spread measurement
        color_spread = (
            rgb.max(axis=2)
            - rgb.min(axis=2)
        ).mean()

        return {
            "image_id": row.image_id,
            "split": split,
            "width": width,
            "height": height,
            "aspect_ratio": width / height,
            "megapixels": width * height / 1e6,
            "brightness": float(gray.mean()),
            "contrast": float(gray.std()),
            "color_spread": float(color_spread),
            "red_mean": float(red.mean()),
            "green_mean": float(green.mean()),
            "blue_mean": float(blue.mean()),
            "file_size_kb": (
                image_path.stat().st_size / 1024
            )
        }


# ==================================================
# 4. Analyze complete dataset
# ==================================================

def analyze_dataset(manifests):

    records = []
    errors = []

    for split, df in manifests.items():

        print(f"\nAnalyzing {split} dataset")

        for row in tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc=split
        ):

            try:

                record = analyze_image(row, split)

                if record is not None:
                    records.append(record)

            except Exception as error:

                errors.append({
                    "split": split,
                    "image_id": row.image_id,
                    "error": str(error)
                })

    stats = pd.DataFrame(records)

    stats.to_csv(
        METRICS_DIR / "full_dataset_statistics.csv",
        index=False
    )

    pd.DataFrame(
        errors,
        columns=["split", "image_id", "error"]
    ).to_csv(
        METRICS_DIR / "dataset_integrity_errors.csv",
        index=False
    )

    print("\nIntegrity errors:", len(errors))

    if errors:

        raise RuntimeError(
            "Dataset integrity verification failed."
        )

    return stats


# ==================================================
# 5. Generate statistical summary
# ==================================================

def generate_summary(stats):

    columns = [
        "width",
        "height",
        "aspect_ratio",
        "megapixels",
        "brightness",
        "contrast",
        "color_spread",
        "file_size_kb"
    ]

    summary = stats.groupby("split")[columns].agg([
        "mean",
        "std",
        "min",
        "median",
        "max"
    ])

    summary.to_csv(
        METRICS_DIR / "dataset_summary.csv"
    )

    print("\nDataset statistical summary:")

    print(
        stats[columns].describe().round(3)
    )

    near_gray = (
        stats["color_spread"] < 0.02
    ).sum()

    print(
        "\nPotential near-grayscale images:",
        near_gray
    )

    print(
        "Percentage:",
        round(100 * near_gray / len(stats), 2)
    )


# ==================================================
# 6. Generate visualizations
# ==================================================

def generate_figures(stats):

    train = stats[
        stats["split"] == "train"
    ]

    # Image dimensions
    plt.figure(figsize=(9, 7))

    plt.scatter(
        train["width"],
        train["height"],
        alpha=0.15,
        s=10
    )

    plt.xlabel("Image Width")
    plt.ylabel("Image Height")
    plt.title("Training Image Dimensions")
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "dataset_image_dimensions.png",
        dpi=150
    )

    plt.close()

    # Statistical distributions
    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10)
    )

    features = [
        ("aspect_ratio", "Aspect Ratio"),
        ("brightness", "Brightness"),
        ("contrast", "Contrast"),
        ("color_spread", "Colour Spread"),
        ("megapixels", "Image Megapixels"),
        ("file_size_kb", "File Size (KB)")
    ]

    for ax, (column, title) in zip(
        axes.flat,
        features
    ):

        ax.hist(
            train[column],
            bins=50,
            edgecolor="white"
        )

        ax.set_title(title)
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.2)

    fig.suptitle(
        "PhotoReviveAI - Training Dataset Analysis",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "dataset_distributions.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 7. Main execution
# ==================================================

def main():

    print("=" * 60)
    print("PhotoReviveAI - Full Dataset EDA")
    print("=" * 60)

    manifests = load_manifests()

    stats = analyze_dataset(manifests)

    generate_summary(stats)

    generate_figures(stats)

    print("\n" + "=" * 60)
    print("Full Dataset EDA Completed")
    print("Images audited: 10000")
    print("Images statistically analyzed:", len(stats))
    print("Figures saved:", FIGURE_DIR)
    print("Metrics saved:", METRICS_DIR)
    print("=" * 60)


if __name__ == "__main__":

    main()