from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader

from src.data.degradations import (
    gaussian_noise,
    salt_pepper_noise,
    gaussian_blur,
    motion_blur,
    create_colorization_pair,
    create_sr_pair
)


# ==================================================
# 1. Project configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"

METADATA_DIR = RAW_DIR / "metadata"

STATS_PATH = (
    ROOT / "results" / "metrics"
    / "full_dataset_statistics.csv"
)

VALID_TASKS = (
    "colorization",
    "denoising",
    "deblurring",
    "super_resolution"
)

VALID_SPLITS = (
    "train",
    "validation",
    "test"
)


# ==================================================
# 2. Custom PyTorch Dataset
# ==================================================

class RestorationDataset(Dataset):

    def __init__(
        self,
        split="train",
        task="colorization",
        patch_size=256,
        scale=4,
        seed=42
    ):

        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {split}")

        if task not in VALID_TASKS:
            raise ValueError(f"Invalid task: {task}")

        if patch_size <= 0:
            raise ValueError("Invalid patch size")

        if scale not in (2, 4):
            raise ValueError("Scale must be 2 or 4")

        if patch_size % scale != 0:
            raise ValueError(
                "Patch size must be divisible by scale"
            )

        self.split = split
        self.task = task
        self.patch_size = patch_size
        self.scale = scale
        self.seed = seed

        self.is_train = split == "train"

        self.image_dir = RAW_DIR / split

        manifest_path = (
            METADATA_DIR / f"{split}_manifest.csv"
        )

        self.df = pd.read_csv(
            manifest_path,
            dtype={"image_id": str}
        )

        # Task-specific filtering
        if self.is_train and task == "colorization":

            stats = pd.read_csv(
                STATS_PATH,
                dtype={"image_id": str}
            )

            colorful_ids = set(
                stats.loc[
                    (stats["split"] == "train")
                    & (stats["color_spread"] >= 0.02),
                    "image_id"
                ]
            )

            self.df = self.df[
                self.df["image_id"].isin(colorful_ids)
            ]

        # Ensure images support the requested patch size
        self.df = self.df[
            (self.df["width"] >= patch_size)
            & (self.df["height"] >= patch_size)
        ].reset_index(drop=True)

        if self.df.empty:
            raise RuntimeError("Dataset is empty")

    # ==============================================
    # 3. Dataset length
    # ==============================================

    def __len__(self):

        return len(self.df)

    # ==============================================
    # 4. Random number generator
    # ==============================================

    def get_rng(self, index):

        if self.is_train:

            random_seed = int(
                torch.randint(
                    0, 2**32, (1,)
                ).item()
            )

            return np.random.default_rng(random_seed)

        # Stable random generator for evaluation
        seed_sequence = np.random.SeedSequence(
            [self.seed, index]
        )

        return np.random.default_rng(seed_sequence)

    # ==============================================
    # 5. Load and preprocess image
    # ==============================================

    def load_image(self, filename, rng):

        image_path = self.image_dir / filename

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            width, height = image.size

            size = self.patch_size

            if self.is_train:

                left = int(
                    rng.integers(0, width - size + 1)
                )

                top = int(
                    rng.integers(0, height - size + 1)
                )

            else:

                left = (width - size) // 2
                top = (height - size) // 2

            image = image.crop((
                left,
                top,
                left + size,
                top + size
            ))

            # Random horizontal augmentation
            if self.is_train and rng.random() < 0.5:

                image = ImageOps.mirror(image)

            array = np.asarray(
                image,
                dtype=np.float32
            ) / 255.0

        return array

    # ==============================================
    # 6. Generate restoration pairs
    # ==============================================

    def create_pair(self, clean, rng):

        if self.task == "colorization":

            input_image, target = (
                create_colorization_pair(clean)
            )

        elif self.task == "denoising":

            if rng.random() < 0.8:

                sigma = float(
                    rng.uniform(15, 50)
                )

                input_image = gaussian_noise(
                    clean,
                    sigma=sigma,
                    rng=rng
                )

            else:

                amount = float(
                    rng.uniform(0.01, 0.05)
                )

                input_image = salt_pepper_noise(
                    clean,
                    amount=amount,
                    rng=rng
                )

            target = clean

        elif self.task == "deblurring":

            if rng.random() < 0.5:

                sigma = float(
                    rng.uniform(0.8, 3.0)
                )

                input_image = gaussian_blur(
                    clean,
                    sigma=sigma
                )

            else:

                kernel_size = int(
                    rng.choice([7, 11, 15, 21])
                )

                angle = float(
                    rng.uniform(0, 180)
                )

                input_image = motion_blur(
                    clean,
                    kernel_size=kernel_size,
                    angle=angle
                )

            target = clean

        elif self.task == "super_resolution":

            input_image, target = create_sr_pair(
                clean,
                scale=self.scale
            )

        else:

            raise RuntimeError("Unsupported task")

        return input_image, target

    # ==============================================
    # 7. Convert NumPy array to tensor
    # ==============================================

    @staticmethod
    def to_tensor(array):

        array = np.ascontiguousarray(
            array.transpose(2, 0, 1),
            dtype=np.float32
        )

        return torch.from_numpy(array)

    # ==============================================
    # 8. Return an individual sample
    # ==============================================

    def __getitem__(self, index):

        row = self.df.iloc[index]

        rng = self.get_rng(index)

        clean = self.load_image(
            row["filename"],
            rng
        )

        input_image, target = self.create_pair(
            clean,
            rng
        )

        return {
            "input": self.to_tensor(input_image),
            "target": self.to_tensor(target),
            "image_id": row["image_id"]
        }


# ==================================================
# 9. DataLoader factory
# ==================================================

def create_dataloader(
    split="train",
    task="colorization",
    batch_size=8,
    patch_size=256,
    num_workers=2,
    scale=4,
    seed=42,
    pin_memory=False
):

    dataset = RestorationDataset(
        split=split,
        task=task,
        patch_size=patch_size,
        scale=scale,
        seed=seed
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator
    )

    return loader