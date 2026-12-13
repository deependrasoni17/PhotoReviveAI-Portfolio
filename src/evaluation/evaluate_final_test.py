import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from skimage.color import lab2rgb
from tqdm import tqdm

from src.data.restoration_dataset import create_dataloader
from src.evaluation.image_metrics import calculate_image_metrics
from src.evaluation.benchmark_cpu import MODELS, load_model


ROOT = Path(__file__).resolve().parents[2]

METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"

METRICS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def to_numpy(tensor):

    return np.ascontiguousarray(
        tensor.detach().cpu().permute(1, 2, 0).numpy(),
        dtype=np.float32
    )


def lab_to_rgb(lightness, ab):

    lab = np.concatenate(
        [lightness * 100.0, ab * 128.0],
        axis=-1
    )

    return np.clip(
        lab2rgb(lab), 0, 1
    ).astype(np.float32)


def create_predictions(task, inputs, targets, outputs):

    x = to_numpy(inputs)
    y = to_numpy(targets)
    pred = to_numpy(outputs)

    extra = {}

    if task == "colorization":

        clean = lab_to_rgb(x, y)

        zero_ab = np.zeros_like(y)

        predictions = {
            "Grayscale": lab_to_rgb(x, zero_ab),
            "Selected_Model": lab_to_rgb(x, pred)
        }

        extra = {
            "Grayscale": {
                "AB_MAE": float(
                    np.abs(y).mean()
                )
            },
            "Selected_Model": {
                "AB_MAE": float(
                    np.abs(y - pred).mean()
                )
            }
        }

    elif task == "denoising":

        clean = y

        predictions = {
            "Noisy_Input": x,

            "Gaussian_Filter": cv2.GaussianBlur(
                x, (5, 5), sigmaX=0.8
            ),

            "Median_Filter": cv2.medianBlur(x, 3),

            "Selected_Model": np.clip(pred, 0, 1)
        }

    elif task == "deblurring":

        clean = y

        smooth = cv2.GaussianBlur(
            x, (0, 0), sigmaX=1.5
        )

        sharpened = np.clip(
            x + (x - smooth), 0, 1
        )

        predictions = {
            "Blurred_Input": x,
            "Unsharp_Masking": sharpened,
            "Selected_Model": np.clip(pred, 0, 1)
        }

    elif task == "super_resolution":

        clean = y

        lr = inputs.unsqueeze(0)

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

        predictions = {
            "Bilinear": to_numpy(bilinear[0]),
            "Bicubic": to_numpy(bicubic[0]),
            "Selected_Model": np.clip(pred, 0, 1)
        }

    else:
        raise ValueError(f"Unknown task: {task}")

    return clean, predictions, extra


def save_figure(task, samples, suffix):

    titles = list(samples[0].keys())

    fig, axes = plt.subplots(
        len(samples),
        len(titles),
        figsize=(
            3.3 * len(titles),
            3.3 * len(samples)
        ),
        squeeze=False
    )

    for row, sample in enumerate(samples):

        for col, title in enumerate(titles):

            axes[row, col].imshow(
                np.clip(sample[title], 0, 1)
            )

            axes[row, col].axis("off")

            if row == 0:

                axes[row, col].set_title(
                    title.replace("_", " ")
                )

    fig.suptitle(
        f"PhotoReviveAI - {task.replace('_', ' ').title()}",
        fontsize=16
    )

    plt.tight_layout()

    path = (
        FIGURES /
        f"final_{task}_comparison{suffix}.png"
    )

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved:", path)


@torch.inference_mode()
def evaluate_task(
    task,
    selection,
    registry,
    device,
    smoke
):

    name = selection["model"]

    model_class, experiment = registry[name]

    assert experiment == selection["experiment"]

    model, epoch = load_model(
        model_class,
        experiment
    )

    assert epoch == selection["best_epoch"]

    model = model.to(device).eval()

    # Use validation data for smoke testing.
    # Keep test data untouched until full evaluation.
    split = "validation" if smoke else "test"

    loader = create_dataloader(
        split=split,
        task=task,
        batch_size=8,
        patch_size=256,
        scale=4,
        num_workers=0,
        seed=42
    )

    records = []
    samples = []
    evaluated = 0

    print("\n" + "=" * 65)
    print("Task:", task)
    print("Selected model:", name)
    print("Checkpoint epoch:", epoch)
    print("Dataset split:", split)
    print("Available images:", len(loader.dataset))
    print("=" * 65)

    if not smoke:
        assert len(loader.dataset) == 1000

    start = time.perf_counter()

    for batch in tqdm(loader, desc=task):

        inputs = batch["input"]
        targets = batch["target"]

        outputs = model(
            inputs.to(device)
        ).cpu()

        assert outputs.shape == targets.shape
        assert torch.isfinite(outputs).all()

        for i in range(inputs.shape[0]):

            clean, predictions, extra = create_predictions(
                task,
                inputs[i],
                targets[i],
                outputs[i]
            )

            visual = {}

            for method, prediction in predictions.items():

                assert prediction.shape == clean.shape
                assert np.isfinite(prediction).all()

                metrics = calculate_image_metrics(
                    clean,
                    prediction
                )

                model_name = (
                    name
                    if method == "Selected_Model"
                    else method
                )

                records.append({
                    "split": split,
                    "task": task,
                    "image_id": batch["image_id"][i],
                    "model": model_name,
                    **metrics,
                    **extra.get(method, {})
                })

                visual[model_name] = prediction

            if len(samples) < 4:

                visual["Ground_Truth"] = clean
                samples.append(visual)

            evaluated += 1

            if smoke and evaluated >= 8:
                break

        if smoke and evaluated >= 8:
            break

    assert evaluated == (8 if smoke else 1000)

    suffix = "_smoke" if smoke else "_test"

    save_figure(task, samples, suffix)

    print("Images evaluated:", evaluated)

    print(
        "Evaluation seconds:",
        round(time.perf_counter() - start, 2)
    )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    torch.manual_seed(42)

    device = torch.device(args.device)

    if device.type == "cuda":
        assert torch.cuda.is_available()

    selection = json.loads(
        (
            ROOT / "configs" /
            "deployment_models.json"
        ).read_text()
    )

    registry = {
        name: (model_class, experiment)
        for name, task, model_class, experiment
        in MODELS
    }

    records = []

    print("=" * 65)
    print("PhotoReviveAI - Final Model Evaluation")
    print("=" * 65)

    print("Device:", device)
    print("Smoke test:", args.smoke_test)

    start = time.perf_counter()

    for task, selected_model in selection.items():

        records.extend(
            evaluate_task(
                task,
                selected_model,
                registry,
                device,
                args.smoke_test
            )
        )

    results = pd.DataFrame(records)

    metric_columns = [
        "MAE", "MSE", "RMSE",
        "PSNR", "SSIM", "AB_MAE"
    ]

    summary = (
        results.groupby(
            ["task", "model"]
        )[metric_columns]
        .mean()
        .reset_index()
    )

    suffix = "_smoke" if args.smoke_test else ""

    results.to_csv(
        METRICS /
        f"final_test_predictions{suffix}.csv",
        index=False
    )

    summary.to_csv(
        METRICS /
        f"final_test_comparison{suffix}.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION RESULTS")
    print("=" * 65)

    print(
        summary.round(6).to_string(index=False)
    )

    print(
        "\nTotal evaluation seconds:",
        round(time.perf_counter() - start, 2)
    )

    print("Tasks evaluated:", len(selection))

    if args.smoke_test:

        print("FINAL EVALUATION SMOKE TEST PASSED")

    else:

        print("HELD-OUT TEST EVALUATION COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
