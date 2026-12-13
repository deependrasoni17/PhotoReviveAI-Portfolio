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
from src.models.colorization_resnet_unet import ColorizationResNetUNet


ROOT = Path(__file__).resolve().parents[2]


# 1. Training configuration
def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--freeze-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda"
    )

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 2
        args.freeze_epochs = 1
        args.num_workers = 0

    if args.smoke_test and args.resume:
        parser.error("Cannot resume a smoke test.")

    if not 1 <= args.freeze_epochs < args.epochs:
        parser.error("Invalid number of frozen epochs.")

    if min(args.batch_size, args.patience) <= 0:
        parser.error("Invalid batch size or patience.")

    if args.num_workers < 0 or args.patch_size < 64:
        parser.error("Invalid workers or patch size.")

    return args


# 2. Reproducibility
def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 3. Stage-specific optimizer and scheduler
def configure_stage(model, stage):

    model.set_encoder_trainable(stage == 2)

    encoder_params = list(model.encoder.parameters())

    decoder_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("encoder.")
    ]

    optimizer = torch.optim.Adam([
        {
            "params": encoder_params,
            "lr": 0.0 if stage == 1 else 1e-5,
            "name": "encoder"
        },
        {
            "params": decoder_params,
            "lr": 1e-3 if stage == 1 else 1e-4,
            "name": "decoder"
        }
    ])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=[
            0.0 if stage == 1 else 1e-7,
            1e-6
        ]
    )

    return optimizer, scheduler


# 4. Train or validate one epoch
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

    criterion = nn.L1Loss()

    total_loss = 0.0
    total_baseline = 0.0
    total_chroma = 0.0
    total_target_chroma = 0.0
    total_chroma_gap = 0.0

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

            L = batch["input"].to(
                device, non_blocking=True
            )

            target = batch["target"].to(
                device, non_blocking=True
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                prediction = model(L)

            prediction = prediction.float()

            loss = criterion(prediction, target)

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

            with torch.no_grad():

                batch_size = L.shape[0]

                pred_chroma = torch.linalg.vector_norm(
                    prediction.detach(), dim=1
                ).mean(dim=(1, 2))

                true_chroma = torch.linalg.vector_norm(
                    target, dim=1
                ).mean(dim=(1, 2))

                gap = (
                    pred_chroma - true_chroma
                ).abs().mean()

                total_loss += loss.item() * batch_size

                total_baseline += (
                    target.abs().mean().item() * batch_size
                )

                total_chroma += (
                    pred_chroma.mean().item() * batch_size
                )

                total_target_chroma += (
                    true_chroma.mean().item() * batch_size
                )

                total_chroma_gap += gap.item() * batch_size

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
        "predicted_chroma": total_chroma / samples,
        "target_chroma": total_target_chroma / samples,
        "chroma_gap": total_chroma_gap / samples,
        "optimizer_updates": updates,
        "skipped_updates": skipped
    }


# 5. Atomic checkpoint saving
def save_checkpoint(path, state):

    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)
    temporary.replace(path)


# 6. Check actual weight changes
def weight_change(model, previous, encoder):

    return sum(
        (p.detach().cpu() - previous[name]).abs().sum().item()
        for name, p in model.named_parameters()
        if name.startswith("encoder.") == encoder
    )


# 7. Main training pipeline
def main():

    args = parse_args()

    set_seed(args.seed)
    torch.set_num_threads(2)

    device = torch.device(args.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

    experiment = (
        "colorization_resnet_smoke"
        if args.smoke_test
        else "colorization_resnet_E4"
    )

    checkpoint_dir = ROOT / "checkpoints" / experiment
    metrics_dir = ROOT / "results" / "metrics"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"

    history_path = (
        metrics_dir / f"{experiment}_history.csv"
    )

    checkpoint = None

    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True
        )

        for key in [
            "freeze_epochs", "batch_size",
            "num_workers", "patch_size",
            "seed", "patience", "device"
        ]:

            if checkpoint["config"][key] != getattr(args, key):
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
                )

    elif not args.smoke_test:

        if any(p.exists() for p in [
            best_path, last_path, history_path
        ]):
            raise FileExistsError(
                "Experiment already exists. Use --resume."
            )

    model = ColorizationResNetUNet(
        pretrained=not args.resume
    ).to(device)

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=256.0,
        enabled=device.type == "cuda"
    )

    loader_config = {
        "task": "colorization",
        "batch_size": args.batch_size,
        "patch_size": args.patch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "pin_memory": device.type == "cuda"
    }

    train_loader = create_dataloader(
        split="train", **loader_config
    )

    val_loader = create_dataloader(
        split="validation", **loader_config
    )

    start_epoch = 1
    best_loss = float("inf")
    best_epoch = 0

    stage_best = float("inf")
    patience_counter = 0

    history = []
    current_stage = None

    optimizer = None
    scheduler = None

    # Restore checkpoint
    if checkpoint is not None:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_loss = checkpoint["best_val_loss"]
        best_epoch = checkpoint["best_epoch"]

        stage_best = checkpoint["stage_best"]
        patience_counter = checkpoint["patience_counter"]

        history = checkpoint["history"]

        current_stage = checkpoint["stage"]

        optimizer, scheduler = configure_stage(
            model, current_stage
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

        del checkpoint

        if start_epoch > args.epochs:
            print("Requested epochs already completed.")
            return

        if current_stage == 2 and patience_counter >= args.patience:
            print("Experiment already reached early stopping.")
            return

    print("=" * 60)
    print("PhotoReviveAI - ResNet18 U-Net Training")
    print("=" * 60)

    print("Experiment:", experiment)
    print("Device:", device)
    print("Maximum epochs:", args.epochs)
    print("Frozen epochs:", args.freeze_epochs)
    print("Starting epoch:", start_epoch)
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Smoke test:", args.smoke_test)

    training_start = time.perf_counter()

    # 8. Main training loop
    for epoch in range(start_epoch, args.epochs + 1):

        stage = (
            1 if epoch <= args.freeze_epochs else 2
        )

        if stage != current_stage:

            optimizer, scheduler = configure_stage(
                model, stage
            )

            current_stage = stage

            stage_best = float("inf")
            patience_counter = 0

            print("\nEntering Stage", stage)
            print(
                "Encoder trainable:",
                not model.encoder_frozen
            )

        if args.smoke_test:

            previous = {
                name: p.detach().cpu().clone()
                for name, p in model.named_parameters()
            }

        epoch_start = time.perf_counter()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        print("\n" + "=" * 60)
        print(f"Epoch {epoch}/{args.epochs} | Stage {stage}")
        print("=" * 60)

        encoder_lr = optimizer.param_groups[0]["lr"]
        decoder_lr = optimizer.param_groups[1]["lr"]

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

        if val_loss < stage_best:
            stage_best = val_loss
            patience_counter = 0

        elif stage == 2:
            patience_counter += 1

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": train_metrics["loss"],
            "validation_loss": val_loss,
            "grayscale_baseline": val_metrics["baseline"],
            "predicted_chroma": val_metrics["predicted_chroma"],
            "target_chroma": val_metrics["target_chroma"],
            "chroma_gap": val_metrics["chroma_gap"],
            "color_score": (
                val_loss + 0.25 * val_metrics["chroma_gap"]
            ),
            "baseline_improvement_pct": (
                100 * (
                    val_metrics["baseline"] - val_loss
                ) / max(val_metrics["baseline"], 1e-8)
            ),
            "encoder_lr": encoder_lr,
            "decoder_lr": decoder_lr,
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

            if key not in ["epoch", "stage"]:
                print(f"{key}: {value:.8g}")

        # Verify both training stages
        if args.smoke_test:

            encoder_change = weight_change(
                model, previous, encoder=True
            )

            decoder_change = weight_change(
                model, previous, encoder=False
            )

            print("Encoder weight change:", encoder_change)
            print("Decoder weight change:", decoder_change)

            assert np.isfinite(encoder_change)
            assert np.isfinite(decoder_change)
            assert decoder_change > 0

            if stage == 1:

                assert encoder_change == 0

                print("Frozen encoder verification: PASSED")

            else:

                assert encoder_change > 0

                print("Encoder fine-tuning verification: PASSED")

            print("Decoder optimizer update: PASSED")

            del previous

        history.append(record)

        state = {
            "epoch": epoch,
            "stage": stage,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_loss,
            "best_epoch": best_epoch,
            "stage_best": stage_best,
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

        if stage == 2:

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{args.patience}"
            )

            if patience_counter >= args.patience:

                print("Early stopping triggered.")

                break

    print("\n" + "=" * 60)
    print("RESNET18 U-NET TRAINING SUMMARY")
    print("=" * 60)

    print("Completed epochs:", len(history))
    print("Best epoch:", best_epoch)
    print("Best validation L1:", best_loss)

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
    print("Training history:", history_path)

    if args.smoke_test:

        print("\nBOTH TRANSFER LEARNING STAGES PASSED")
        print("RESNET18 U-NET SMOKE TEST PASSED")
        print("These are not final model metrics.")

    print("=" * 60)


if __name__ == "__main__":
    main()
