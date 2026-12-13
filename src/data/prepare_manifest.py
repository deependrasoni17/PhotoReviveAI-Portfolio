import csv
import io
import random
from pathlib import Path
from urllib.request import urlopen


# ==================================================
# 1. Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

METADATA_DIR = ROOT / "data" / "raw" / "metadata"

METADATA_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Configuration
# ==================================================

SEED = 42

CANDIDATE_COUNTS = {
    "train": 12000,
    "validation": 1500,
    "test": 1500
}

BASE_URL = (
    "https://storage.googleapis.com/openimages/2018_04"
)

METADATA_URLS = {
    "train": (
        f"{BASE_URL}/train/"
        "train-images-boxable-with-rotation.csv"
    ),
    "validation": (
        f"{BASE_URL}/validation/"
        "validation-images-with-rotation.csv"
    ),
    "test": (
        f"{BASE_URL}/test/"
        "test-images-with-rotation.csv"
    )
}

IMAGE_BASE_URL = (
    "https://open-images-dataset.s3.amazonaws.com"
)


# ==================================================
# 3. Reservoir sampling
# ==================================================

def sample_metadata(split, sample_size):

    rng = random.Random(SEED)

    reservoir = []

    eligible_count = 0

    print(f"\nProcessing split: {split}")
    print(f"Candidate target: {sample_size}")

    with urlopen(
        METADATA_URLS[split],
        timeout=120
    ) as response:

        text_stream = io.TextIOWrapper(
            response,
            encoding="utf-8-sig",
            newline=""
        )

        reader = csv.DictReader(text_stream)

        for row in reader:

            license_url = row.get("License", "")

            # Filter images by listed license
            if (
                "creativecommons.org/licenses/by/2.0"
                not in license_url
            ):
                continue

            image_id = row["ImageID"]

            record = {
                "image_id": image_id,
                "split": split,
                "filename": f"{image_id}.jpg",
                "author": row.get("Author", ""),
                "title": row.get("Title", ""),
                "license": license_url,
                "original_url": row.get(
                    "OriginalURL", ""
                ),
                "source_page": row.get(
                    "OriginalLandingURL", ""
                ),
                "author_profile": row.get(
                    "AuthorProfileURL", ""
                ),
                "rotation": row.get("Rotation", ""),
                "download_url": (
                    f"{IMAGE_BASE_URL}/"
                    f"{split}/{image_id}.jpg"
                )
            }

            eligible_count += 1

            if len(reservoir) < sample_size:

                reservoir.append(record)

            else:

                j = rng.randrange(eligible_count)

                if j < sample_size:

                    reservoir[j] = record

            if eligible_count % 200000 == 0:

                print(
                    f"Scanned {eligible_count:,} "
                    "eligible records"
                )

    if len(reservoir) != sample_size:

        raise RuntimeError(
            f"Insufficient candidates for {split}"
        )

    rng.shuffle(reservoir)

    print(f"Eligible records: {eligible_count:,}")
    print(f"Selected candidates: {len(reservoir):,}")

    return reservoir


# ==================================================
# 4. Save manifest
# ==================================================

def save_manifest(records, split):

    path = METADATA_DIR / f"{split}_candidates.csv"

    temp_path = path.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    temp_path.replace(path)

    print("Manifest saved:", path)


# ==================================================
# 5. Main execution
# ==================================================

def main():

    print("=" * 60)
    print("PhotoReviveAI - Dataset Manifest Preparation")
    print("=" * 60)

    for split, count in CANDIDATE_COUNTS.items():

        path = METADATA_DIR / f"{split}_candidates.csv"

        if path.exists():

            with open(
                path,
                encoding="utf-8",
                newline=""
            ) as file:

                records = list(csv.DictReader(file))

            ids = {
                row["image_id"] for row in records
            }

            if len(records) == count and len(ids) == count:

                print(f"\nExisting manifest: {path.name}")
                continue

        records = sample_metadata(split, count)

        save_manifest(records, split)

    print("\n" + "=" * 60)
    print("Manifest preparation completed.")
    print("=" * 60)


if __name__ == "__main__":

    main()