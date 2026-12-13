import csv
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from tqdm import tqdm


# ==================================================
# 1. Project paths and configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
METADATA_DIR = RAW_DIR / "metadata"
METRICS_DIR = ROOT / "results" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

HASH_IMAGE_SIZE = 32
LOW_FREQUENCY_SIZE = 8
HAMMING_THRESHOLD = 4


# ==================================================
# 2. Generate perceptual hash
# ==================================================

def compute_phash(image_path):

    with Image.open(image_path) as image:

        image = ImageOps.exif_transpose(image)

        image = image.convert("L")

        image = image.resize(
            (HASH_IMAGE_SIZE, HASH_IMAGE_SIZE),
            Image.Resampling.LANCZOS
        )

        array = np.asarray(
            image,
            dtype=np.float32
        )

    # Discrete Cosine Transform
    coefficients = cv2.dct(array)

    # Extract low-frequency coefficients
    low_frequency = coefficients[
        :LOW_FREQUENCY_SIZE,
        :LOW_FREQUENCY_SIZE
    ]

    # Exclude the DC coefficient
    values = low_frequency.flatten()[1:]

    median = np.median(values)

    # Convert coefficients into binary values
    bits = values > median

    # Convert binary values into an integer
    hash_value = 0

    for bit in bits:

        hash_value = (
            (hash_value << 1) | int(bit)
        )

    return hash_value


# ==================================================
# 3. Calculate hashes for each dataset split
# ==================================================

def generate_hashes():

    hashes = {}
    records = []

    for split in SPLITS:

        path = METADATA_DIR / f"{split}_manifest.csv"

        df = pd.read_csv(
            path,
            dtype={"image_id": str}
        )

        split_hashes = []

        print(f"\nGenerating hashes for {split}")

        for row in tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc=split
        ):

            image_path = RAW_DIR / split / row.filename

            hash_value = compute_phash(image_path)

            split_hashes.append(
                (row.image_id, hash_value)
            )

            records.append({
                "split": split,
                "image_id": row.image_id,
                "phash": f"{hash_value:016x}"
            })

        hashes[split] = split_hashes

    pd.DataFrame(records).to_csv(
        METRICS_DIR / "perceptual_hashes.csv",
        index=False
    )

    return hashes


# ==================================================
# 4. Find cross-split near-duplicates
# ==================================================

def find_near_duplicates(hashes):

    output_path = (
        METRICS_DIR
        / "cross_split_near_duplicates.csv"
    )

    total_pairs = 0
    total_flagged = 0

    fieldnames = [
        "split_a",
        "image_id_a",
        "split_b",
        "image_id_b",
        "hamming_distance"
    ]

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for split_a, split_b in combinations(SPLITS, 2):

            records_a = hashes[split_a]
            records_b = hashes[split_b]

            flagged = 0

            pair_count = (
                len(records_a) * len(records_b)
            )

            print(
                f"\nComparing {split_a} vs {split_b}"
            )

            print(f"Candidate pairs: {pair_count:,}")

            for id_a, hash_a in tqdm(
                records_a,
                desc=f"{split_a}-{split_b}"
            ):

                for id_b, hash_b in records_b:

                    distance = (
                        hash_a ^ hash_b
                    ).bit_count()

                    if distance <= HAMMING_THRESHOLD:

                        writer.writerow({
                            "split_a": split_a,
                            "image_id_a": id_a,
                            "split_b": split_b,
                            "image_id_b": id_b,
                            "hamming_distance": distance
                        })

                        flagged += 1

            total_pairs += pair_count
            total_flagged += flagged

            print(f"Potential duplicate pairs: {flagged}")

    print("\nTotal pairs compared:", f"{total_pairs:,}")
    print("Total flagged pairs:", total_flagged)
    print("Report saved:", output_path)


# ==================================================
# 5. Main execution
# ==================================================

def main():

    print("=" * 60)
    print("PhotoReviveAI - Near-Duplicate Detection")
    print("=" * 60)

    hashes = generate_hashes()

    find_near_duplicates(hashes)

    print("\n" + "=" * 60)
    print("Near-duplicate screening completed.")
    print("No images have been deleted.")
    print("=" * 60)


if __name__ == "__main__":

    main()