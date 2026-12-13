import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from src.models.deblurring_rescnn import DeblurringResCNN
from src.models.deblurring_unet import DeblurringUNet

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


# Classical baseline 1: Unsharp masking
def unsharp_mask(image, sigma=1.5, amount=1.0):

    smooth = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma
    )

    restored = image + amount * (image - smooth)

    return np.clip(restored, 0, 1)


# Classical baseline 2: Wiener deconvolution
def wiener_deconvolution(
    image,
    kernel_size=9,
    sigma=1.5,
    regularization=0.01
):

    # Fixed assumed Gaussian blur kernel
    kernel_1d = cv2.getGaussianKernel(
        kernel_size, sigma
    )

    kernel = kernel_1d @ kernel_1d.T

    # Reduce FFT boundary artifacts
    pad = 32

    padded = np.pad(
        image,
        ((pad, pad), (pad, pad), (0, 0)),
        mode="reflect"
    )

    h, w = padded.shape[:2]

    psf = np.zeros((h, w), dtype=np.float64)

    psf[:kernel_size, :kernel_size] = kernel

    psf = np.roll(
        psf,
        -(kernel_size // 2),
        axis=0
    )

    psf = np.roll(
        psf,
        -(kernel_size // 2),
        axis=1
    )

    H = np.fft.fft2(psf)

    wiener_filter = (
        np.conj(H) /
        (np.abs(H)**2 + regularization)
    )

    Y = np.fft.fft2(
        padded, axes=(0, 1)
    )

    X = Y * wiener_filter[:, :, None]

    restored = np.fft.ifft2(
        X, axes=(0, 1)
    ).real

    restored = restored[
        pad:-pad, pad:-pad, :
    ]

    return np.clip(
        restored, 0, 1
    ).astype(np.float32)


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
        task="deblurring",
        batch_size=8,
        patch_size=256,
        num_workers=0,
        seed=42
    )

    device = torch.device(args.device)

    checkpoint = torch.load(
        ROOT / "checkpoints/deblurring_rescnn_B1/best.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["config"]["patch_size"] == 256
    assert checkpoint["config"]["seed"] == 42

    model = DeblurringResCNN().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    unet_checkpoint = torch.load(
        ROOT / "checkpoints/deblurring_unet_B2/best.pt",
        map_location="cpu",
        weights_only=True
    )

    assert unet_checkpoint["config"]["patch_size"] == 256
    assert unet_checkpoint["config"]["seed"] == 42

    unet = DeblurringUNet().to(device)

    unet.load_state_dict(
        unet_checkpoint["model_state_dict"]
    )

    unet.eval()

    print(
        "U-Net checkpoint epoch:",
        unet_checkpoint["epoch"]
    )

    print("Residual CNN checkpoint epoch:", checkpoint["epoch"])

    records = []
    samples = []
    evaluated = 0

    start = time.perf_counter()

    print("=" * 60)
    print("PhotoReviveAI - Deblurring Model Comparison")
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

            blurred = to_numpy(batch["input"][i])
            clean = to_numpy(batch["target"][i])

            sharpened = unsharp_mask(blurred)

            wiener = wiener_deconvolution(blurred)

            predictions = {
                "B0a_Blurred": blurred,
                "B0b_Unsharp": sharpened,
                "B0c_Wiener": wiener,
                "B1_ResCNN": to_numpy(restored[i]),
                "B2_UNet": to_numpy(unet_restored[i])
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
                    blurred,
                    sharpened,
                    wiener,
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
        f"deblurring_final_predictions{suffix}.csv"
    )

    summary_path = (
        METRICS /
        f"deblurring_final_comparison{suffix}.csv"
    )

    figure_path = (
        FIGURES /
        f"deblurring_final_comparison{suffix}.png"
    )

    results.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    titles = [
        "Blurred Input",
        "Unsharp Masking",
        "Wiener Filter",
        "Residual CNN",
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
        "PhotoReviveAI - Deblurring Model Comparison",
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
    print("DEBLURRING MODEL COMPARISON RESULTS")
    print("=" * 60)

    print("Images evaluated:", evaluated)

    print(summary.round(6).to_string(index=False))

    print(
        "\nEvaluation seconds:",
        round(time.perf_counter() - start, 2)
    )

    print("Individual metrics:", details_path)
    print("Summary:", summary_path)
    print("Figure:", figure_path)

    if args.smoke_test:
        print("\nDEBLURRING MODEL COMPARISON SMOKE TEST PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
