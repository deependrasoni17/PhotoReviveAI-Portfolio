import csv
import io
import json
import time
import hashlib
import sqlite3

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

from PIL import Image, ImageOps


# ==================================================
# 1. Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
METADATA_DIR = RAW_DIR / "metadata"

DB_PATH = METADATA_DIR / "download_state.sqlite3"


# ==================================================
# 2. Configuration
# ==================================================

TARGET_COUNTS = {
    "train": 8000,
    "validation": 1000,
    "test": 1000
}

MAX_WORKERS = 6
BATCH_SIZE = 12

MIN_IMAGE_SIZE = 256
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

MAX_RETRIES = 3
TIMEOUT = 30


# ==================================================
# 3. Initialize progress database
# ==================================================

def initialize_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS downloads (
            split TEXT NOT NULL,
            image_id TEXT NOT NULL,
            status TEXT NOT NULL,
            sha256 TEXT,
            reason TEXT,
            metadata TEXT,
            PRIMARY KEY (split, image_id)
        )
    """)

    conn.commit()

    return conn


# ==================================================
# 4. Load and verify candidate manifests
# ==================================================

def load_manifests():

    manifests = {}
    all_ids = set()

    for split in TARGET_COUNTS:

        path = METADATA_DIR / f"{split}_candidates.csv"

        with open(
            path,
            encoding="utf-8",
            newline=""
        ) as file:

            records = list(csv.DictReader(file))

        ids = {row["image_id"] for row in records}

        if len(ids) != len(records):

            raise RuntimeError(
                f"Duplicate candidate IDs in {split}"
            )

        overlap = all_ids.intersection(ids)

        if overlap:

            raise RuntimeError(
                f"Cross-split ID overlap: {len(overlap)}"
            )

        all_ids.update(ids)

        manifests[split] = records

        print(f"{split}: {len(records):,} candidates")

    print("Cross-split image ID overlap: 0")

    return manifests


# ==================================================
# 5. Download image with retries
# ==================================================

def fetch_image(url):

    for attempt in range(MAX_RETRIES):

        try:

            with urlopen(
                url,
                timeout=TIMEOUT
            ) as response:

                content = response.read(
                    MAX_IMAGE_BYTES + 1
                )

            if len(content) > MAX_IMAGE_BYTES:

                raise ValueError("Image exceeds size limit")

            return content

        except HTTPError as error:

            if error.code in (403, 404):

                raise

            if attempt == MAX_RETRIES - 1:

                raise

        except (URLError, TimeoutError, OSError):

            if attempt == MAX_RETRIES - 1:

                raise

        time.sleep(2 ** attempt)

    raise RuntimeError("Download failed")


# ==================================================
# 6. Download and validate an image
# ==================================================

def download_candidate(record):

    try:

        content = fetch_image(record["download_url"])

        with Image.open(io.BytesIO(content)) as image:

            if image.format != "JPEG":

                raise ValueError("Not a JPEG image")

            if image.width * image.height > MAX_IMAGE_PIXELS:

                raise ValueError("Too many pixels")

            image.load()

            image = ImageOps.exif_transpose(image)

            width, height = image.size

            if min(width, height) < MIN_IMAGE_SIZE:

                raise ValueError("Image dimensions too small")

            if image.mode != "RGB":

                raise ValueError("Image is not RGB")

            # Hash decoded pixels instead of compressed bytes
            hasher = hashlib.sha256()

            hasher.update(
                f"{width}x{height}:RGB".encode()
            )

            hasher.update(image.tobytes())

            image_hash = hasher.hexdigest()

        metadata = {
            **record,
            "width": width,
            "height": height,
            "mode": "RGB",
            "file_size_bytes": len(content),
            "sha256": image_hash
        }

        return {
            "success": True,
            "record": metadata,
            "content": content
        }

    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError
    ) as error:

        return {
            "success": False,
            "record": record,
            "reason": str(error)
        }


# ==================================================
# 7. Store download status
# ==================================================

def save_status(
    conn,
    record,
    status,
    reason="",
    image_hash=None
):

    with conn:

        conn.execute("""
            INSERT INTO downloads (
                split,
                image_id,
                status,
                sha256,
                reason,
                metadata
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record["split"],
            record["image_id"],
            status,
            image_hash,
            reason,
            json.dumps(record, ensure_ascii=False)
        ))


# ==================================================
# 8. Export final dataset manifest
# ==================================================

def export_manifest(conn, split):

    rows = conn.execute("""
        SELECT metadata
        FROM downloads
        WHERE split = ?
        AND status = 'accepted'
        ORDER BY rowid
    """, (split,)).fetchall()

    records = [
        json.loads(row[0]) for row in rows
    ]

    if not records:
        return

    path = METADATA_DIR / f"{split}_manifest.csv"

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

    print("Final manifest saved:", path)


# ==================================================
# 9. Download a dataset split
# ==================================================

def download_split(
    conn,
    split,
    candidates,
    known_hashes
):

    target = TARGET_COUNTS[split]

    image_dir = RAW_DIR / split

    image_dir.mkdir(parents=True, exist_ok=True)

    previous = conn.execute("""
        SELECT image_id, status
        FROM downloads
        WHERE split = ?
    """, (split,)).fetchall()

    processed_ids = {
        row[0] for row in previous
    }

    accepted = sum(
        row[1] == "accepted"
        for row in previous
    )

    # Ensure previously accepted files still exist
    for image_id, status in previous:

        if status == "accepted":

            path = image_dir / f"{image_id}.jpg"

            if not path.is_file():

                raise RuntimeError(
                    f"Previously accepted image missing: {path}"
                )

    rejected = len(previous) - accepted

    pending = [
        record for record in candidates
        if record["image_id"] not in processed_ids
    ]

    print("\n" + "=" * 60)
    print("Downloading split:", split)
    print("Target:", target)
    print("Already accepted:", accepted)
    print("Remaining candidates:", len(pending))
    print("=" * 60)

    cursor = 0
    start_time = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        while accepted < target and cursor < len(pending):

            batch_size = min(
                BATCH_SIZE,
                target - accepted
            )

            batch = pending[
                cursor:cursor + batch_size
            ]

            cursor += len(batch)

            results = executor.map(
                download_candidate,
                batch
            )

            for result in results:

                record = result["record"]

                if not result["success"]:

                    rejected += 1

                    save_status(
                        conn,
                        record,
                        "rejected",
                        reason=result["reason"]
                    )

                    continue

                image_hash = record["sha256"]

                # Check duplicates across all splits
                if image_hash in known_hashes:

                    rejected += 1

                    save_status(
                        conn,
                        record,
                        "rejected",
                        reason="Duplicate image pixels",
                        image_hash=image_hash
                    )

                    continue

                image_path = (
                    image_dir / record["filename"]
                )

                temp_path = image_path.with_suffix(
                    ".tmp"
                )

                temp_path.write_bytes(
                    result["content"]
                )

                temp_path.replace(image_path)

                save_status(
                    conn,
                    record,
                    "accepted",
                    image_hash=image_hash
                )

                known_hashes.add(image_hash)

                accepted += 1

                if accepted % 100 == 0 or accepted == target:

                    print(
                        f"{split}: "
                        f"{accepted:,}/{target:,} accepted | "
                        f"{rejected:,} rejected"
                    )

    elapsed = time.perf_counter() - start_time

    export_manifest(conn, split)

    print("\nSplit summary")
    print("Split:", split)
    print("Accepted:", accepted)
    print("Rejected:", rejected)
    print("Elapsed seconds:", round(elapsed, 2))

    return accepted


# ==================================================
# 10. Main execution
# ==================================================

def main():

    print("=" * 60)
    print("PhotoReviveAI - Full Dataset Acquisition")
    print("=" * 60)

    manifests = load_manifests()

    conn = initialize_database()

    try:

        known_hashes = {
            row[0]
            for row in conn.execute("""
                SELECT sha256
                FROM downloads
                WHERE status = 'accepted'
            """)
            if row[0] is not None
        }

        summary = {}

        for split in TARGET_COUNTS:

            summary[split] = download_split(
                conn,
                split,
                manifests[split],
                known_hashes
            )

        print("\n" + "=" * 60)
        print("FINAL DATASET SUMMARY")
        print("=" * 60)

        for split, count in summary.items():

            print(
                f"{split}: "
                f"{count:,}/{TARGET_COUNTS[split]:,}"
            )

        print("Total accepted:", sum(summary.values()))
        print("Unique accepted hashes:", len(known_hashes))

        if summary == TARGET_COUNTS:

            print("All dataset targets achieved.")

        else:

            print(
                "WARNING: Some dataset targets "
                "were not achieved."
            )

    finally:

        conn.close()


if __name__ == "__main__":

    main()