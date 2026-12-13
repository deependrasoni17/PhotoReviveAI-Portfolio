import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tqdm import tqdm

from src.models.dncnn import DnCNN
from src.models.srcnn import SRCNN
from src.models.espcn import ESPCN
from src.models.deblurring_rescnn import DeblurringResCNN
from src.models.deblurring_unet import DeblurringUNet
from src.models.denoising_unet import DenoisingUNet
from src.data.restoration_dataset import create_dataloader


ROOT = Path(__file__).resolve().parents[2]

# Model registry: extend this for future architectures
MODELS = {
    "espcn": (
        "super_resolution",
        "super_resolution_espcn_S2",
        ESPCN
    ),
    "srcnn": (
        "super_resolution",
        "super_resolution_srcnn_S1",
        SRCNN
    ),
    "deblurring_unet": (
        "deblurring",
        "deblurring_unet_B2",
        DeblurringUNet
    ),
    "deblurring_rescnn": (
        "deblurring",
        "deblurring_rescnn_B1",
        DeblurringResCNN
    ),
    "dncnn": ("denoising", "denoising_dncnn_D1", DnCNN),
    "denoising_unet": (
        "denoising",
        "denoising_unet_D2",
        DenoisingUNet
    )
}


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="dncnn"
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda"
    )

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 1
        args.num_workers = 0

    if args.smoke_test and args.resume:
        parser.error("Cannot resume a smoke test.")

    if min(args.epochs, args.batch_size, args.patience) <= 0:
        parser.error("Invalid training configuration.")

    if args.lr <= 0 or args.num_workers < 0:
        parser.error("Invalid learning rate or worker count.")

    if args.patch_size < 32:
        parser.error("Patch size must be at least 32.")

    return args


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Train or validate one epoch
def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scaler=None,
    max_batches=None
):

    training = optimizer is not None

    use_amp = training and device.type == "cuda"

    model.train(training)

    criterion = nn.MSELoss()

    total_loss = 0.0
    total_baseline = 0.0
    total_psnr = 0.0

    samples = 0
    updates = 0
    skipped = 0

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        total=(
            len(loader) if max_batches is None
            else min(len(loader), max_batches)
        ),
        leave=False
    )

    with torch.set_grad_enabled(training):

        for index, batch in enumerate(progress):

            inputs = batch["input"].to(
                device, non_blocking=True
            )

            targets = batch["target"].to(
                device, non_blocking=True
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                predictions = model(inputs)

            predictions = predictions.float()

            if predictions.shape != targets.shape:
                raise RuntimeError("Prediction shape mismatch.")

            if not torch.isfinite(predictions).all():
                raise RuntimeError("Non-finite predictions.")

            # Clip only during validation
            if not training:
                predictions = predictions.clamp(0, 1)

            loss = criterion(predictions, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss.")

            if training:

                old_scale = scaler.get_scale()

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if scaler.get_scale() < old_scale:
                    skipped += 1
                else:
                    updates += 1

            batch_size = inputs.shape[0]

            total_loss += loss.item() * batch_size

            if not training:

                # Current tasks have equal input/output sizes
                baseline_input = inputs

                if inputs.shape[-2:] != targets.shape[-2:]:

                    baseline_input = torch.nn.functional.interpolate(
                        inputs,
                        size=targets.shape[-2:],
                        mode="bicubic",
                        align_corners=False
                    ).clamp(0, 1)

                baseline = criterion(
                    baseline_input,
                    targets
                )

                total_baseline += (
                    baseline.item() * batch_size
                )

                per_image_mse = (
                    (predictions - targets)
                    .square()
                    .flatten(1)
                    .mean(dim=1)
                )

                per_image_psnr = (
                    -10 * torch.log10(per_image_mse)
                )

                total_psnr += (
                    per_image_psnr.sum().item()
                )

            samples += batch_size

            progress.set_postfix(
                loss=f"{total_loss / samples:.6f}"
            )

            if max_batches is not None:
                if index + 1 >= max_batches:
                    break

    progress.close()

    if samples == 0:
        raise RuntimeError("No samples processed.")

    if training and updates == 0:
        raise RuntimeError("All optimizer updates skipped.")

    return {
        "loss": total_loss / samples,
        "baseline": total_baseline / samples,
        "psnr": total_psnr / samples,
        "optimizer_updates": updates,
        "skipped_updates": skipped
    }


def save_checkpoint(path, state):

    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)
    temporary.replace(path)


def main():

    args = parse_args()

    set_seed(args.seed)
    torch.set_num_threads(2)

    device = torch.device(args.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

    task, experiment, model_class = MODELS[args.model]

    if task == "super_resolution" and args.patch_size % 4 != 0:

        raise ValueError(
            "Super-resolution patch size must be divisible by 4."
        )

    if args.smoke_test:
        experiment += "_smoke"

    checkpoint_dir = ROOT / "checkpoints" / experiment
    metrics_dir = ROOT / "results" / "metrics"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"

    history_path = (
        metrics_dir / f"{experiment}_history.csv"
    )

    # Protect previous experiments
    if args.resume:

        if not last_path.exists():
            raise FileNotFoundError(last_path)

    elif not args.smoke_test:

        if any(p.exists() for p in [
            best_path, last_path, history_path
        ]):
            raise FileExistsError(
                "Experiment exists. Use --resume."
            )

    model = model_class().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=256.0,
        enabled=device.type == "cuda"
    )

    loader_config = {
        "task": task,
        "batch_size": args.batch_size,
        "patch_size": args.patch_size,
        "scale": 4,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "pin_memory": device.type == "cuda"
    }

    train_loader = create_dataloader(
        split="train",
        **loader_config
    )

    val_loader = create_dataloader(
        split="validation",
        **loader_config
    )

    start_epoch = 1
    best_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    # Restore previous training state
    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True
        )

        for key in [
            "model", "batch_size", "lr",
            "num_workers", "patch_size",
            "seed", "patience", "device"
        ]:

            if checkpoint["config"][key] != getattr(args, key):
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
                )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint["best_val_loss"]
        best_epoch = checkpoint["best_epoch"]
        patience_counter = checkpoint["patience_counter"]
        history = checkpoint["history"]

        del checkpoint

        if start_epoch > args.epochs:
            print("Requested epochs already completed.")
            return

        if patience_counter >= args.patience:
            print("Experiment already reached early stopping.")
            return

    print("=" * 60)
    print("PhotoReviveAI - Restoration Training")
    print("=" * 60)

    print("Task:", task)
    print("Model:", args.model)
    print("Experiment:", experiment)
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Starting epoch:", start_epoch)
    print("Batch size:", args.batch_size)
    print("Smoke test:", args.smoke_test)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Training batches:", len(train_loader))

    if args.smoke_test:

        initial_weights = [
            p.detach().cpu().clone()
            for p in model.parameters()
        ]

    training_start = time.perf_counter()

    # Main training loop
    for epoch in range(start_epoch, args.epochs + 1):

        epoch_start = time.perf_counter()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        print("\n" + "=" * 60)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 60)

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            scaler=scaler,
            max_batches=3 if args.smoke_test else None
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            max_batches=2 if args.smoke_test else None
        )

        val_loss = val_metrics["loss"]

        scheduler.step(val_loss)

        improved = val_loss < best_loss

        if improved:

            best_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

        else:

            patience_counter += 1

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            "train_mse": train_metrics["loss"],
            "validation_mse": val_loss,
            (
                "bicubic_baseline_mse"
                if task == "super_resolution"
                else "noisy_baseline_mse"
            ): val_metrics["baseline"],
            "validation_psnr": val_metrics["psnr"],
            "baseline_improvement_pct": (
                100 * (
                    val_metrics["baseline"] - val_loss
                ) / max(val_metrics["baseline"], 1e-8)
            ),
            "learning_rate": current_lr,
            "next_learning_rate": optimizer.param_groups[0]["lr"],
            "optimizer_updates": train_metrics["optimizer_updates"],
            "skipped_updates": train_metrics["skipped_updates"],
            "amp_scale": scaler.get_scale(),
            "epoch_time_seconds": elapsed
        }

        if device.type == "cuda":

            record["peak_gpu_memory_mib"] = (
                torch.cuda.max_memory_allocated() / 1024**2
            )

        for key, value in record.items():

            if key != "epoch":
                print(f"{key}: {value:.8g}")

        # Confirm real optimizer updates during smoke test
        if args.smoke_test:

            change = sum(
                (p.detach().cpu() - old).abs().sum().item()
                for p, old in zip(
                    model.parameters(), initial_weights
                )
            )

            print("Weight change:", change)

            assert np.isfinite(change) and change > 0

            print("Optimizer update: PASSED")

        history.append(record)

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "config": vars(args)
        }

        if improved:

            save_checkpoint(best_path, state)

            print("Best checkpoint saved.")

        save_checkpoint(last_path, state)

        temporary = history_path.with_suffix(".tmp")

        pd.DataFrame(history).to_csv(
            temporary, index=False
        )

        temporary.replace(history_path)

        print("Last checkpoint and history saved.")

        print(
            f"Early stopping counter: "
            f"{patience_counter}/{args.patience}"
        )

        if patience_counter >= args.patience:

            print("Early stopping triggered.")
            break

    print("\n" + "=" * 60)
    print("RESTORATION TRAINING SUMMARY")
    print("=" * 60)

    print("Completed epochs:", len(history))
    print("Best epoch:", best_epoch)
    print("Best validation MSE:", best_loss)

    print(
        "Current run seconds:",
        round(time.perf_counter() - training_start, 2)
    )

    print(
        "Cumulative epoch seconds:",
        round(sum(
            row["epoch_time_seconds"]
            for row in history
        ), 2)
    )

    print("Best checkpoint:", best_path)
    print("Last checkpoint:", last_path)
    print("History:", history_path)

    if args.smoke_test:

        print("\nRESTORATION SMOKE TEST PASSED")
        print("Only 3 training and 2 validation batches.")
        print("These are not final model metrics.")

    print("=" * 60)


if __name__ == "__main__":
    main()
