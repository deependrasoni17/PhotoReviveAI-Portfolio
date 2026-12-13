import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tqdm import tqdm

from src.data.restoration_dataset import create_dataloader
from src.models.colorization_autoencoder import ColorizationAutoencoder
from src.models.colorization_unet import ColorizationUNet


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["autoencoder", "unet"],
        default="autoencoder"
    )

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=256)

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.device is None:
        args.device = "cpu" if args.smoke_test else "cuda"

    if args.batch_size is None:
        args.batch_size = (
            2 if args.smoke_test and args.device == "cpu"
            else 8
        )

    if args.num_workers is None:
        args.num_workers = 0 if args.smoke_test else 2

    if args.smoke_test:
        args.epochs = 1

    if args.smoke_test and args.resume:
        parser.error("Cannot resume a smoke test.")

    if min(
        args.epochs, args.batch_size,
        args.patch_size, args.patience
    ) <= 0:
        parser.error("Arguments must be positive.")

    if args.lr <= 0 or args.num_workers < 0:
        parser.error("Invalid learning rate or worker count.")

    return args


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(name):

    if name == "autoencoder":
        return ColorizationAutoencoder()

    if name == "unet":
        return ColorizationUNet()

    raise ValueError(f"Unknown model: {name}")


def run_epoch(
    model, loader, criterion, device,
    optimizer=None, scaler=None,
    use_amp=False, max_batches=None
):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_baseline = 0.0
    total_samples = 0

    total_batches = len(loader)

    if max_batches is not None:
        total_batches = min(total_batches, max_batches)

    progress = tqdm(
        loader,
        total=total_batches,
        desc="Training" if training else "Validation",
        leave=False
    )

    with torch.set_grad_enabled(training):

        for index, batch in enumerate(progress):

            inputs = batch["input"].to(
                device, non_blocking=use_amp
            )

            targets = batch["target"].to(
                device, non_blocking=use_amp
            )

            batch_size = inputs.shape[0]

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                predictions = model(inputs)

            loss = criterion(predictions.float(), targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected.")

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if not training:
                total_baseline += (
                    targets.abs().mean().item() * batch_size
                )

            progress.set_postfix(
                loss=f"{total_loss / total_samples:.6f}"
            )

            if max_batches is not None:
                if index + 1 >= max_batches:
                    break

    progress.close()

    if total_samples == 0:
        raise RuntimeError("No samples processed.")

    average_loss = total_loss / total_samples

    baseline = (
        None if training
        else total_baseline / total_samples
    )

    return average_loss, baseline


def save_checkpoint(
    path, model, optimizer, scheduler, scaler,
    epoch, best_val_loss, best_epoch,
    patience_counter, history, args
):

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "patience_counter": patience_counter,
        "history": history,
        "config": vars(args)
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    temporary_path.replace(path)


def main():

    args = parse_args()

    set_seed(args.seed)
    torch.set_num_threads(2)

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    experiments = {
        "autoencoder": "colorization_autoencoder_E1",
        "unet": "colorization_unet_E2"
    }

    experiment = (
        f"colorization_{args.model}_smoke"
        if args.smoke_test
        else experiments[args.model]
    )

    experiment_dir = CHECKPOINT_DIR / experiment

    experiment_dir.mkdir(parents=True, exist_ok=True)

    best_path = experiment_dir / "best.pt"
    last_path = experiment_dir / "last.pt"

    history_path = (
        METRICS_DIR / f"{experiment}_history.csv"
    )

    if args.resume:

        if not last_path.exists():
            raise FileNotFoundError(last_path)

    elif not args.smoke_test:

        if (
            last_path.exists()
            or best_path.exists()
            or history_path.exists()
        ):
            raise FileExistsError(
                "Experiment already exists. Use --resume."
            )

    print("=" * 60)
    print("PhotoReviveAI - Colorization Training")
    print("=" * 60)

    print("Experiment:", experiment)
    print("Model:", args.model)
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    print("Mixed precision:", use_amp)
    print("Early stopping patience:", args.patience)
    print("Smoke test:", args.smoke_test)

    if use_amp:
        print("GPU:", torch.cuda.get_device_name(0))

    loader_config = {
        "task": "colorization",
        "batch_size": args.batch_size,
        "patch_size": args.patch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "pin_memory": use_amp
    }

    train_loader = create_dataloader(
        split="train", **loader_config
    )

    val_loader = create_dataloader(
        split="validation", **loader_config
    )

    print("\nTraining samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    model = build_model(args.model).to(device)

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)

    if args.smoke_test:

        initial_weights = [
            p.detach().cpu().clone()
            for p in model.parameters()
        ]

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location=device,
            weights_only=True
        )

        config = checkpoint["config"]

        if config.get("model", "autoencoder") != args.model:
            raise ValueError("Checkpoint model mismatch.")

        for key in [
            "batch_size", "patch_size", "seed",
            "lr", "device", "num_workers", "patience"
        ]:
            if config[key] != getattr(args, key):
                raise ValueError(f"Resume mismatch: {key}")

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

        best_val_loss = checkpoint["best_val_loss"]

        history = checkpoint["history"]

        best_record = min(
            history,
            key=lambda row: row["validation_loss"]
        )

        best_epoch = checkpoint.get(
            "best_epoch", best_record["epoch"]
        )

        patience_counter = checkpoint.get(
            "patience_counter",
            checkpoint["epoch"] - best_epoch
        )

        print("\nCheckpoint restored successfully.")
        print("Completed epochs:", start_epoch - 1)
        print("Resuming from epoch:", start_epoch)
        print("Best epoch:", best_epoch)

        if start_epoch > args.epochs:
            print("Requested epochs already completed.")
            return

        if patience_counter >= args.patience:
            print("Early stopping already triggered.")
            return

    training_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):

        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        print("\n" + "=" * 60)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 60)

        if use_amp:
            torch.cuda.reset_peak_memory_stats()

        train_loss, _ = run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            max_batches=3 if args.smoke_test else None
        )

        val_loss, baseline_loss = run_epoch(
            model, val_loader, criterion, device,
            use_amp=use_amp,
            max_batches=2 if args.smoke_test else None
        )

        scheduler.step(val_loss)

        next_lr = optimizer.param_groups[0]["lr"]

        if use_amp:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - epoch_start

        improvement = (
            100 * (baseline_loss - val_loss)
            / max(baseline_loss, 1e-8)
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "grayscale_baseline_loss": baseline_loss,
            "baseline_improvement_pct": improvement,
            "learning_rate": current_lr,
            "next_learning_rate": next_lr,
            "epoch_time_seconds": elapsed
        })

        print(f"Training L1 loss:   {train_loss:.6f}")
        print(f"Validation L1 loss: {val_loss:.6f}")
        print(f"Grayscale baseline: {baseline_loss:.6f}")
        print(f"Baseline improvement: {improvement:.2f}%")
        print(f"Learning rate: {current_lr:.8f}")
        print(f"Next learning rate: {next_lr:.8f}")
        print(f"Epoch time: {elapsed:.2f} seconds")

        if use_amp:

            memory = (
                torch.cuda.max_memory_allocated() / 1024**2
            )

            print(f"Peak allocated GPU memory: {memory:.2f} MiB")

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

        else:

            patience_counter += 1

        checkpoint_args = {
            "model": model,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "scaler": scaler,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "args": args
        }

        if improved:

            save_checkpoint(best_path, **checkpoint_args)

            print("Best model checkpoint saved.")

        else:

            print(
                f"Early stopping counter: "
                f"{patience_counter} / {args.patience}"
            )

        save_checkpoint(last_path, **checkpoint_args)

        temp_history = history_path.with_suffix(".tmp")

        pd.DataFrame(history).to_csv(
            temp_history, index=False
        )

        temp_history.replace(history_path)

        print("Last checkpoint and history saved.")

        if patience_counter >= args.patience:

            print("Early stopping triggered.")
            break

    if args.smoke_test:

        weight_change = sum(
            (p.detach().cpu() - old).abs().sum().item()
            for p, old in zip(
                model.parameters(), initial_weights
            )
        )

        assert np.isfinite(weight_change)
        assert weight_change > 0

        print("\nTotal absolute weight change:", weight_change)
        print("Optimizer weight update: PASSED")

    total_time = time.perf_counter() - training_start

    cumulative_time = sum(
        row["epoch_time_seconds"] for row in history
    )

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    print("Model:", args.model)
    print("Completed epochs:", len(history))
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)
    print(f"Current run training seconds: {total_time:.2f}")
    print(f"Cumulative epoch seconds: {cumulative_time:.2f}")
    print("Best checkpoint:", best_path)
    print("Last checkpoint:", last_path)
    print("History:", history_path)

    if args.smoke_test:

        print("\nSmoke test completed successfully.")
        print("Only 3 training and 2 validation batches processed.")
        print("These results are not final model metrics.")

    print("=" * 60)


if __name__ == "__main__":
    main()
