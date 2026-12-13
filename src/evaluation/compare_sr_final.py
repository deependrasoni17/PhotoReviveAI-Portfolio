import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from src.models.srcnn import SRCNN
from src.models.espcn import ESPCN
import torch.nn.functional as F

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

    loader = create_dataloader(
        split="validation",
        task="super_resolution",
        batch_size=8,
        patch_size=256,
        scale=4,
        num_workers=0,
        seed=42
    )

    device = torch.device(args.device)

    def load_model(model_class, checkpoint_path):

        checkpoint = torch.load(
            ROOT / checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["config"]["patch_size"] == 256
        assert checkpoint["config"]["seed"] == 42

        model = model_class().to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

        print(
            model_class.__name__,
            "checkpoint epoch:",
            checkpoint["epoch"]
        )

        return model

    srcnn = load_model(
        SRCNN,
        "checkpoints/super_resolution_srcnn_S1/best.pt"
    )

    espcn = load_model(
        ESPCN,
        "checkpoints/super_resolution_espcn_S2/best.pt"
    )

    records = []
    samples = []
    evaluated = 0

    start = time.perf_counter()

    print("=" * 60)
    print("PhotoReviveAI - Super-Resolution Model Comparison")
    print("=" * 60)

    print("Validation images:", len(loader.dataset))
    print("Scale factor: 4")
    print("Device:", device)
    print("Smoke test:", args.smoke_test)

    with torch.inference_mode():

        for batch in tqdm(loader, desc="Evaluating"):

            lr = batch["input"]
            hr = batch["target"]

            assert lr.shape[-2:] == (64, 64)
            assert hr.shape[-2:] == (256, 256)

            nearest = F.interpolate(
                lr,
                scale_factor=4,
                mode="nearest"
            )

            bilinear = F.interpolate(
                lr,
                scale_factor=4,
                mode="bilinear",
                align_corners=False
            )

            bicubic = F.interpolate(
                lr,
                scale_factor=4,
                mode="bicubic",
                align_corners=False
            ).clamp(0, 1)

            srcnn_output = srcnn(lr.to(device))
            espcn_output = espcn(lr.to(device))

            assert srcnn_output.shape == hr.shape
            assert espcn_output.shape == hr.shape

            assert torch.isfinite(srcnn_output).all()
            assert torch.isfinite(espcn_output).all()

            srcnn_output = srcnn_output.clamp(0, 1).cpu()
            espcn_output = espcn_output.clamp(0, 1).cpu()

            for i in range(lr.shape[0]):

                clean = to_numpy(hr[i])

                predictions = {
                    "S0a_Nearest": to_numpy(nearest[i]),
                    "S0b_Bilinear": to_numpy(bilinear[i]),
                    "S0c_Bicubic": to_numpy(bicubic[i]),
                    "S1_SRCNN": to_numpy(srcnn_output[i]),
                    "S2_ESPCN": to_numpy(espcn_output[i])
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
                        to_numpy(nearest[i]),
                        to_numpy(bilinear[i]),
                        to_numpy(bicubic[i]),
                        to_numpy(srcnn_output[i]),
                        to_numpy(espcn_output[i]),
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
        f"sr_final_predictions{suffix}.csv"
    )

    summary_path = (
        METRICS /
        f"sr_final_comparison{suffix}.csv"
    )

    figure_path = (
        FIGURES /
        f"sr_final_comparison{suffix}.png"
    )

    results.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    titles = [
        "Nearest Neighbor",
        "Bilinear",
        "Bicubic",
        "SRCNN",
        "ESPCN",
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
        "PhotoReviveAI - 4x Super-Resolution Model Comparison",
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
    print("SUPER-RESOLUTION MODEL COMPARISON RESULTS")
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
        print("\nSUPER-RESOLUTION MODEL COMPARISON SMOKE TEST PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
