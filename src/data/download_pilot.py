import csv
import io
from pathlib import Path
from urllib.request import urlopen

from PIL import Image


# Project paths
ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data" / "raw" / "pilot"
METADATA_DIR = ROOT / "data" / "raw" / "metadata"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)


# Official Open Images sources
METADATA_URL = (
    "https://storage.googleapis.com/openimages/"
    "2018_04/train/train-images-boxable-with-rotation.csv"
)

IMAGE_BASE_URL = (
    "https://open-images-dataset.s3.amazonaws.com/train"
)


# Configuration
NUM_IMAGES = 30
MIN_IMAGE_SIZE = 256
MAX_IMAGE_BYTES = 20 * 1024 * 1024

records = []

print("=" * 60)
print("PhotoReviveAI - Pilot Dataset Download")
print("=" * 60)


# Read metadata directly from the remote CSV
with urlopen(METADATA_URL, timeout=60) as response:

    text_stream = io.TextIOWrapper(
        response, encoding="utf-8-sig", newline=""
    )

    reader = csv.DictReader(text_stream)

    for row in reader:

        if len(records) >= NUM_IMAGES:
            break

        image_id = row["ImageID"]

        license_url = row.get("License", "")

        # Select images listed under CC BY 2.0
        if "creativecommons.org/licenses/by/2.0" not in license_url:
            continue

        image_url = f"{IMAGE_BASE_URL}/{image_id}.jpg"
        image_path = IMAGE_DIR / f"{image_id}.jpg"

        try:
            # Download the image
            with urlopen(image_url, timeout=30) as image_response:
                image_bytes = image_response.read(
                    MAX_IMAGE_BYTES + 1
                )

            if len(image_bytes) > MAX_IMAGE_BYTES:
                continue

            # Verify image quality and readability
            with Image.open(io.BytesIO(image_bytes)) as image:

                image.load()

                width, height = image.size
                mode = image.mode

                if min(width, height) < MIN_IMAGE_SIZE:
                    continue

                if mode != "RGB":
                    continue

            # Save the original downloaded bytes
            image_path.write_bytes(image_bytes)

            # Preserve metadata and attribution
            records.append({
                "image_id": image_id,
                "split": "train",
                "filename": image_path.name,
                "width": width,
                "height": height,
                "mode": mode,
                "author": row.get("Author", ""),
                "title": row.get("Title", ""),
                "license": license_url,
                "original_url": row.get("OriginalURL", ""),
                "source_page": row.get(
                    "OriginalLandingURL", ""
                ),
                "author_profile": row.get(
                    "AuthorProfileURL", ""
                ),
                "rotation": row.get("Rotation", ""),
                "download_url": image_url
            })

            print(
                f"[{len(records):02d}/{NUM_IMAGES}] "
                f"{image_id} | {width}x{height} | {mode}"
            )

        except Exception as error:
            print(f"Skipped {image_id}: {error}")


# Save metadata
if records:

    metadata_path = METADATA_DIR / "pilot_metadata.csv"

    with open(
        metadata_path,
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

    print("\nMetadata saved:", metadata_path)


print("=" * 60)
print("Successfully downloaded:", len(records))
print("Image directory:", IMAGE_DIR)
print("=" * 60)
