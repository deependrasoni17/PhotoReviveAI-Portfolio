import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from src.models.dncnn import DnCNN
from src.models.denoising_unet import DenoisingUNet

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

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda"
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

    device = torch.device(args.device)

    checkpoint = torch.load(
        ROOT / "checkpoints/denoising_dncnn_D1/best.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["config"]["patch_size"] == 256
    assert checkpoint["config"]["seed"] == 42

    model = DnCNN().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    unet_checkpoint = torch.load(
        ROOT / "checkpoints/denoising_unet_D2/best.pt",
        map_location="cpu",
        weights_only=True
    )

    assert unet_checkpoint["config"]["patch_size"] == 256
    assert unet_checkpoint["config"]["seed"] == 42

    unet = DenoisingUNet().to(device)

    unet.load_state_dict(
        unet_checkpoint["model_state_dict"]
    )

    unet.eval()

    print(
        "U-Net checkpoint epoch:",
        unet_checkpoint["epoch"]
    )

    print("DnCNN checkpoint epoch:", checkpoint["epoch"])

    records = []
    samples = []
    evaluated = 0

    start = time.perf_counter()

    print("=" * 60)
    print("PhotoReviveAI - Denoising Model Comparison")
    print("=" * 60)

    print("Validation images:", len(loader.dataset))
    print("Device:", device)
    print("Smoke test:", args.smoke_test)

    for batch in tqdm(loader, desc="Evaluating"):

        with torch.inference_mode():

            restored = model(
                batch["input"].to(device)
            )

            assert torch.isfinite(restored).all()

            restored = restored.clamp(0, 1).cpu()

            unet_restored = unet(
                batch["input"].to(device)
            )

            assert torch.isfinite(unet_restored).all()

            unet_restored = (
                unet_restored.clamp(0, 1).cpu()
            )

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
                "D0c_Median": median,
                "D1_DnCNN": to_numpy(restored[i]),
                "D2_UNet": to_numpy(unet_restored[i])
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
                    to_numpy(restored[i]),
                    to_numpy(unet_restored[i]),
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
        f"denoising_final_predictions{suffix}.csv"
    )

    summary_path = (
        METRICS /
        f"denoising_final_comparison{suffix}.csv"
    )

    figure_path = (
        FIGURES /
        f"denoising_final_comparison{suffix}.png"
    )

    results.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    titles = [
        "Noisy Input",
        "Gaussian Filter",
        "Median Filter",
        "DnCNN",
        "Residual U-Net",
        "Ground Truth"
    ]

    fig, axes = plt.subplots(
        len(samples),
        6,
        figsize=(19, 3.3 * len(samples)),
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
        "PhotoReviveAI - Denoising Model Comparison",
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
    print("DENOISING MODEL COMPARISON RESULTS")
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
        print("\nDENOISING MODEL COMPARISON SMOKE TEST PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
