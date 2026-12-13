import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tqdm import tqdm

from src.data.restoration_dataset import (
    create_dataloader
)

from src.data.degradations import (
    reconstruct_rgb
)

from src.models.colorization_autoencoder import (
    ColorizationAutoencoder
)

from src.models.colorization_unet import ColorizationUNet

from src.evaluation.image_metrics import (
    calculate_image_metrics
)


# ==================================================
# 1. Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Command-line arguments
# ==================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["autoencoder", "unet"],
        default="autoencoder"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    return parser.parse_args()


# ==================================================
# 3. Convert CHW tensor to HWC NumPy array
# ==================================================

def tensor_to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
    )


# ==================================================
# 4. Generate prediction visualizations
# ==================================================

def save_visualizations(samples, output_path):

    fig, axes = plt.subplots(
        len(samples),
        3,
        figsize=(12, 4 * len(samples)),
        squeeze=False
    )

    for i, sample in enumerate(samples):

        axes[i, 0].imshow(sample["grayscale"])

        axes[i, 0].set_title(
            "Grayscale Input"
        )

        axes[i, 1].imshow(sample["prediction"])

        axes[i, 1].set_title(
            "Model Prediction"
        )

        axes[i, 2].imshow(sample["target"])

        axes[i, 2].set_title(
            "Ground Truth"
        )

        for ax in axes[i]:

            ax.axis("off")

    fig.suptitle(
        "PhotoReviveAI - Colorization Evaluation",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# ==================================================
# 5. Main evaluation
# ==================================================

def main():

    args = parse_args()

    torch.set_num_threads(2)

    if args.smoke_test:

        args.device = "cpu"

        experiment = (
            f"colorization_{args.model}_smoke"
        )

        max_images = 8

    else:

        experiment = (
            f"colorization_{args.model}_{'E1' if args.model == 'autoencoder' else 'E2'}"
        )

        max_images = None

    device = torch.device(args.device)

    if device.type == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is unavailable"
            )

    checkpoint_path = (
        ROOT / "checkpoints"
        / experiment / "best.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print("=" * 60)
    print("PhotoReviveAI - Colorization Evaluation")
    print("=" * 60)

    print("Experiment:", experiment)
    print("Device:", device)
    print("Smoke test:", args.smoke_test)

    # ==============================================
    # 6. Load trained model
    # ==============================================

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = (
        ColorizationAutoencoder()
        if args.model == "autoencoder"
        else ColorizationUNet()
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])

    patch_size = checkpoint["config"]["patch_size"]

    # ==============================================
    # 7. Prepare validation DataLoader
    # ==============================================

    loader = create_dataloader(
        split="validation",
        task="colorization",
        batch_size=args.batch_size,
        patch_size=patch_size,
        num_workers=0,
        seed=checkpoint["config"]["seed"]
    )

    print("Validation samples:", len(loader.dataset))

    # ==============================================
    # 8. Evaluate the model
    # ==============================================

    records = []

    visual_samples = []

    evaluated = 0

    with torch.inference_mode():

        for batch in tqdm(
            loader,
            desc="Evaluating"
        ):

            inputs = batch["input"].to(device)

            targets = batch["target"]

            predictions = model(inputs)

            for i in range(inputs.shape[0]):

                # Convert tensors to NumPy
                L = tensor_to_numpy(inputs[i])

                true_ab = tensor_to_numpy(
                    targets[i]
                )

                predicted_ab = tensor_to_numpy(
                    predictions[i]
                )

                zero_ab = np.zeros_like(true_ab)

                # Reconstruct RGB photographs
                original_rgb = reconstruct_rgb(
                    L, true_ab
                )

                predicted_rgb = reconstruct_rgb(
                    L, predicted_ab
                )

                grayscale_rgb = reconstruct_rgb(
                    L, zero_ab
                )

                # Evaluate grayscale baseline
                baseline_metrics = (
                    calculate_image_metrics(
                        original_rgb,
                        grayscale_rgb
                    )
                )

                baseline_metrics["AB_MAE"] = float(
                    np.mean(np.abs(true_ab))
                )

                records.append({
                    "model": "E0_Grayscale",
                    "image_id": batch["image_id"][i],
                    **baseline_metrics
                })

                # Evaluate autoencoder
                model_metrics = calculate_image_metrics(
                    original_rgb,
                    predicted_rgb
                )

                model_metrics["AB_MAE"] = float(
                    np.mean(
                        np.abs(true_ab - predicted_ab)
                    )
                )

                records.append({
                    "model": ("E1_Autoencoder" if args.model == "autoencoder" else "E2_UNet"),
                    "image_id": batch["image_id"][i],
                    **model_metrics
                })

                # Store first four visual examples
                if len(visual_samples) < 4:

                    visual_samples.append({
                        "grayscale": grayscale_rgb,
                        "prediction": predicted_rgb,
                        "target": original_rgb
                    })

                evaluated += 1

                if (
                    max_images is not None
                    and evaluated >= max_images
                ):

                    break

            if (
                max_images is not None
                and evaluated >= max_images
            ):

                break

    # ==============================================
    # 9. Save individual image metrics
    # ==============================================

    results = pd.DataFrame(records)

    predictions_path = (
        METRICS_DIR
        / f"{experiment}_evaluation.csv"
    )

    results.to_csv(
        predictions_path,
        index=False
    )

    # ==============================================
    # 10. Aggregate model results
    # ==============================================

    metric_columns = [
        "AB_MAE",
        "MAE",
        "MSE",
        "RMSE",
        "PSNR",
        "SSIM"
    ]

    summary = (
        results.groupby("model")[metric_columns]
        .mean()
        .reset_index()
    )

    summary_path = (
        METRICS_DIR
        / f"{experiment}_evaluation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # ==============================================
    # 11. Save visualization
    # ==============================================

    figure_path = (
        FIGURE_DIR
        / f"{experiment}_predictions.png"
    )

    save_visualizations(
        visual_samples,
        figure_path
    )

    # ==============================================
    # 12. Print results
    # ==============================================

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print("Images evaluated:", evaluated)

    print(
        summary.round(6).to_string(index=False)
    )

    print("\nIndividual metrics:", predictions_path)

    print("Summary metrics:", summary_path)

    print("Predictions figure:", figure_path)

    if args.smoke_test:

        print(
            "\nSmoke-test results only."
        )

        print(
            "Do not use these as final model metrics."
        )

    print("=" * 60)


if __name__ == "__main__":

    main()
    