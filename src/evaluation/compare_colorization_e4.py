from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm

from src.models.colorization_autoencoder import ColorizationAutoencoder
from src.models.colorization_unet import ColorizationUNet
from src.models.colorization_resnet_unet import ColorizationResNetUNet
from src.data.restoration_dataset import create_dataloader
from src.data.degradations import reconstruct_rgb
from src.evaluation.image_metrics import calculate_image_metrics


ROOT = Path(__file__).resolve().parents[2]

METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"

METRICS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def tensor_to_numpy(x):
    return x.detach().cpu().permute(1, 2, 0).numpy()


def calculate_chroma(ab):
    return float(
        np.linalg.norm(ab, axis=-1).mean()
    )


def load_model(model_class, checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = model_class()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device).eval()

    print(
        checkpoint_path.parent.name,
        checkpoint_path.name,
        "| Epoch:", checkpoint["epoch"]
    )

    config = checkpoint["config"]

    assert config["patch_size"] == 256
    assert config["seed"] == 42

    return model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda"
    )

    parser.add_argument(
        "--batch-size", type=int, default=8
    )

    parser.add_argument(
        "--smoke-test", action="store_true"
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    device = torch.device(args.device)

    if device.type == "cuda":
        assert torch.cuda.is_available()

    print("=" * 60)
    print("PhotoReviveAI - Colorization Model Comparison")
    print("=" * 60)

    print("Device:", device)

    configurations = [
        (
            "E1_Autoencoder",
            ColorizationAutoencoder,
            "colorization_autoencoder_E1/best.pt"
        ),
        (
            "E2_UNet",
            ColorizationUNet,
            "colorization_unet_E2/best.pt"
        ),
        (
            "E3a_GAN_Reconstruction",
            ColorizationUNet,
            "colorization_gan_E3/best.pt"
        ),
        (
            "E3b_GAN_Color",
            ColorizationUNet,
            "colorization_gan_E3/best_color.pt"
        )
    ]

    configurations.append((
        "E4_ResNetUNet",
        ColorizationResNetUNet,
        "colorization_resnet_E4/best.pt"
    ))

    models = {}

    for name, model_class, path in configurations:

        models[name] = load_model(
            model_class,
            ROOT / "checkpoints" / path,
            device
        )

    loader = create_dataloader(
        split="validation",
        task="colorization",
        batch_size=args.batch_size,
        patch_size=256,
        num_workers=0,
        seed=42
    )

    records = []
    visual_samples = []
    evaluated = 0

    start = time.perf_counter()

    with torch.inference_mode():

        for batch in tqdm(loader, desc="Evaluating"):

            L = batch["input"].to(device)

            targets = batch["target"]

            predictions = {
                "E0_Grayscale": torch.zeros_like(targets)
            }

            for name, model in models.items():

                predictions[name] = model(L).cpu()

            for i in range(L.shape[0]):

                lightness = tensor_to_numpy(L[i])

                true_ab = tensor_to_numpy(targets[i])

                true_rgb = reconstruct_rgb(
                    lightness, true_ab
                )

                true_chroma = calculate_chroma(true_ab)

                visuals = {}

                for name, output in predictions.items():

                    pred_ab = tensor_to_numpy(output[i])

                    pred_rgb = reconstruct_rgb(
                        lightness, pred_ab
                    )

                    metrics = calculate_image_metrics(
                        true_rgb, pred_rgb
                    )

                    ab_mae = float(
                        np.abs(true_ab - pred_ab).mean()
                    )

                    pred_chroma = calculate_chroma(pred_ab)

                    chroma_gap = abs(
                        true_chroma - pred_chroma
                    )

                    records.append({
                        "model": name,
                        "image_id": batch["image_id"][i],
                        "AB_MAE": ab_mae,
                        **metrics,
                        "Predicted_Chroma": pred_chroma,
                        "Target_Chroma": true_chroma,
                        "Chroma_Gap": chroma_gap,
                        "Color_Score": (
                            ab_mae + 0.25 * chroma_gap
                        )
                    })

                    visuals[name] = pred_rgb

                if len(visual_samples) < 4:

                    visuals["Ground_Truth"] = true_rgb

                    visual_samples.append(visuals)

                evaluated += 1

                if args.smoke_test and evaluated >= 8:
                    break

            if args.smoke_test and evaluated >= 8:
                break

    results = pd.DataFrame(records)

    columns = [
        "AB_MAE", "MAE", "MSE", "RMSE",
        "PSNR", "SSIM",
        "Predicted_Chroma", "Target_Chroma",
        "Chroma_Gap", "Color_Score"
    ]

    summary = (
        results.groupby("model")[columns]
        .mean()
        .reset_index()
    )

    suffix = "_smoke" if args.smoke_test else ""

    results_path = (
        METRICS /
        f"colorization_all_predictions_E4{suffix}.csv"
    )

    summary_path = (
        METRICS /
        f"colorization_all_comparison_E4{suffix}.csv"
    )

    results.to_csv(results_path, index=False)

    summary.to_csv(summary_path, index=False)

    # Combined visualization
    titles = [
        "Grayscale",
        "Autoencoder",
        "U-Net",
        "GAN Reconstruction",
        "GAN Color",
        "ResNet18 U-Net",
        "Ground Truth"
    ]

    fig, axes = plt.subplots(
        len(visual_samples),
        len(titles),
        figsize=(23, 3.5 * len(visual_samples)),
        squeeze=False
    )

    for row, sample in enumerate(visual_samples):

        for col, (name, image) in enumerate(sample.items()):

            axes[row, col].imshow(image)

            axes[row, col].axis("off")

            if row == 0:

                axes[row, col].set_title(
                    titles[col], fontsize=12
                )

    fig.suptitle(
        "PhotoReviveAI - Colorization Model Comparison",
        fontsize=18
    )

    plt.tight_layout()

    figure_path = (
        FIGURES /
        f"colorization_all_comparison_E4{suffix}.png"
    )

    plt.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\n" + "=" * 60)
    print("FINAL COLORIZATION COMPARISON")
    print("=" * 60)

    print("Images evaluated:", evaluated)

    print(
        summary.round(6).to_string(index=False)
    )

    print(
        "\nEvaluation time:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Individual metrics:", results_path)

    print("Comparison CSV:", summary_path)

    print("Comparison figure:", figure_path)

    if args.smoke_test:
        print("Smoke-test results only.")

    print("=" * 60)


if __name__ == "__main__":
    main()
