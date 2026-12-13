import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm

from src.data.restoration_dataset import create_dataloader
from src.evaluation.image_metrics import calculate_image_metrics


ROOT = Path(__file__).resolve().parents[2]

METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"

METRICS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def to_numpy(tensor):

    return np.ascontiguousarray(
        tensor.cpu().permute(1, 2, 0).numpy(),
        dtype=np.float32
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    torch.set_num_threads(2)
    cv2.setNumThreads(2)

    loader = create_dataloader(
        split="validation",
        task="denoising",
        batch_size=8,
        patch_size=256,
        num_workers=0,
        seed=42
    )

    records = []
    samples = []
    evaluated = 0

    start = time.perf_counter()

    print("=" * 60)
    print("PhotoReviveAI - Denoising Baselines")
    print("=" * 60)

    print("Validation images:", len(loader.dataset))
    print("Device: CPU")
    print("Smoke test:", args.smoke_test)

    for batch in tqdm(loader, desc="Evaluating"):

        for i in range(batch["input"].shape[0]):

            noisy = to_numpy(batch["input"][i])
            clean = to_numpy(batch["target"][i])

            gaussian = cv2.GaussianBlur(
                noisy,
                ksize=(5, 5),
                sigmaX=0.8
            )

            median = cv2.medianBlur(
                noisy,
                ksize=3
            )

            predictions = {
                "D0a_Noisy": noisy,
                "D0b_Gaussian": gaussian,
                "D0c_Median": median
            }

            for name, prediction in predictions.items():

                assert prediction.shape == clean.shape
                assert np.isfinite(prediction).all()

                metrics = calculate_image_metrics(
                    clean, prediction
                )

                records.append({
                    "image_id": batch["image_id"][i],
                    "model": name,
                    **metrics
                })

            if len(samples) < 4:

                samples.append([
                    noisy,
                    gaussian,
                    median,
                    clean
                ])

            evaluated += 1

            if args.smoke_test and evaluated >= 8:
                break

        if args.smoke_test and evaluated >= 8:
            break

    results = pd.DataFrame(records)

    summary = (
        results.groupby("model")[
            ["MAE", "MSE", "RMSE", "PSNR", "SSIM"]
        ]
        .mean()
        .reset_index()
    )

    suffix = "_smoke" if args.smoke_test else ""

    details_path = (
        METRICS /
        f"denoising_baseline_predictions{suffix}.csv"
    )

    summary_path = (
        METRICS /
        f"denoising_baseline_summary{suffix}.csv"
    )

    figure_path = (
        FIGURES /
        f"denoising_baseline_comparison{suffix}.png"
    )

    results.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    titles = [
        "Noisy Input",
        "Gaussian Filter",
        "Median Filter",
        "Ground Truth"
    ]

    fig, axes = plt.subplots(
        len(samples),
        4,
        figsize=(13, 3.3 * len(samples)),
        squeeze=False
    )

    for row, images in enumerate(samples):

        for col, image in enumerate(images):

            axes[row, col].imshow(
                np.clip(image, 0, 1)
            )

            axes[row, col].axis("off")

            if row == 0:
                axes[row, col].set_title(titles[col])

    fig.suptitle(
        "PhotoReviveAI - Denoising Baselines",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\n" + "=" * 60)
    print("DENOISING BASELINE RESULTS")
    print("=" * 60)

    print("Images evaluated:", evaluated)

    print(
        summary.round(6).to_string(index=False)
    )

    print(
        "\nEvaluation seconds:",
        round(time.perf_counter() - start, 2)
    )

    print("Individual metrics:", details_path)
    print("Summary:", summary_path)
    print("Figure:", figure_path)

    if args.smoke_test:
        print("\nDENOISING BASELINE SMOKE TEST PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
