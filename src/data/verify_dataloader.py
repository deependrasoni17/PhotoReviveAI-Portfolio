import time

import torch

from src.data.restoration_dataset import (
    RestorationDataset,
    create_dataloader
)


# ==================================================
# 1. Configuration
# ==================================================

TASKS = [
    "colorization",
    "denoising",
    "deblurring",
    "super_resolution"
]

BATCH_SIZE = 4
PATCH_SIZE = 256
NUM_WORKERS = 2


EXPECTED_SHAPES = {

    "colorization": (
        (1, 256, 256),
        (2, 256, 256)
    ),

    "denoising": (
        (3, 256, 256),
        (3, 256, 256)
    ),

    "deblurring": (
        (3, 256, 256),
        (3, 256, 256)
    ),

    "super_resolution": (
        (3, 64, 64),
        (3, 256, 256)
    )
}


# ==================================================
# 2. Verify one task
# ==================================================

def verify_task(task):

    print("\n" + "=" * 60)
    print("Task:", task)
    print("=" * 60)

    train_loader = create_dataloader(
        split="train",
        task=task,
        batch_size=BATCH_SIZE,
        patch_size=PATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    val_dataset = RestorationDataset(
        split="validation",
        task=task,
        patch_size=PATCH_SIZE
    )

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_dataset))
    print("Batch size:", BATCH_SIZE)
    print("Training batches:", len(train_loader))

    # Load one batch
    start = time.perf_counter()

    iterator = iter(train_loader)

    batch = next(iterator)

    elapsed = time.perf_counter() - start

    inputs = batch["input"]
    targets = batch["target"]

    print("\nInput shape:", tuple(inputs.shape))
    print("Target shape:", tuple(targets.shape))

    print("Input dtype:", inputs.dtype)
    print("Target dtype:", targets.dtype)

    print("Input device:", inputs.device)
    print("Target device:", targets.device)

    print(
        "Input range:",
        round(inputs.min().item(), 5),
        round(inputs.max().item(), 5)
    )

    print(
        "Target range:",
        round(targets.min().item(), 5),
        round(targets.max().item(), 5)
    )

    expected_input, expected_target = (
        EXPECTED_SHAPES[task]
    )

    assert tuple(inputs.shape) == (
        BATCH_SIZE, *expected_input
    )

    assert tuple(targets.shape) == (
        BATCH_SIZE, *expected_target
    )

    assert inputs.dtype == torch.float32
    assert targets.dtype == torch.float32

    assert torch.isfinite(inputs).all()
    assert torch.isfinite(targets).all()

    assert inputs.min() >= 0
    assert inputs.max() <= 1.00001

    if task == "colorization":

        assert targets.min() >= -1.00001
        assert targets.max() <= 1.00001

    else:

        assert targets.min() >= 0
        assert targets.max() <= 1.00001

    # Verify deterministic validation
    sample_1 = val_dataset[0]
    sample_2 = val_dataset[0]

    assert torch.equal(
        sample_1["input"],
        sample_2["input"]
    )

    assert torch.equal(
        sample_1["target"],
        sample_2["target"]
    )

    assert tuple(sample_1["input"].shape) == expected_input

    assert tuple(sample_1["target"].shape) == expected_target

    print("\nDeterministic validation: PASSED")

    print(
        "First batch loading time:",
        round(elapsed, 3),
        "seconds"
    )

    print("Shape verification: PASSED")
    print("Data type verification: PASSED")
    print("Pixel range verification: PASSED")

    del iterator


# ==================================================
# 3. Main execution
# ==================================================

def main():

    torch.manual_seed(42)

    print("=" * 60)
    print("PhotoReviveAI - DataLoader Verification")
    print("=" * 60)

    for task in TASKS:

        verify_task(task)

    print("\n" + "=" * 60)
    print("All four restoration tasks verified.")
    print("Dataset and DataLoader checks passed.")
    print("=" * 60)


if __name__ == "__main__":

    main()