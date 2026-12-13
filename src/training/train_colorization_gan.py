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
from src.models.colorization_unet import ColorizationUNet
from src.models.patch_discriminator import PatchDiscriminator


# ==================================================
# 1. Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = ROOT / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Command-line arguments
# ==================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr-g", type=float, default=0.0001)
    parser.add_argument("--lr-d", type=float, default=0.0002)
    parser.add_argument("--lambda-l1", type=float, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)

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

    if min(args.epochs, args.batch_size) <= 0:
        parser.error("Epochs and batch size must be positive.")

    if args.patch_size < 64 or args.num_workers < 0:
        parser.error("Invalid patch size or worker count.")

    if args.lr_g <= 0 or args.lr_d <= 0 or args.lambda_l1 <= 0:
        parser.error("Learning rates and lambda must be positive.")

    return args


# ==================================================
# 3. Reproducibility
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# 4. Freeze or unfreeze a network
# ==================================================

def set_requires_grad(model, value):

    for parameter in model.parameters():
        parameter.requires_grad_(value)


# ==================================================
# 5. Train one GAN epoch
# ==================================================

def train_epoch(
    generator,
    discriminator,
    loader,
    optimizer_g,
    optimizer_d,
    scaler_g,
    scaler_d,
    device,
    lambda_l1,
    use_amp,
    max_batches=None
):

    generator.train()
    discriminator.train()

    criterion_adv = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()

    totals = {
        "generator_loss": 0.0,
        "discriminator_loss": 0.0,
        "adversarial_loss": 0.0,
        "reconstruction_loss": 0.0,
        "d_real_probability": 0.0,
        "d_fake_probability": 0.0
    }

    total_samples = 0

    total_batches = (
        len(loader) if max_batches is None
        else min(len(loader), max_batches)
    )

    progress = tqdm(
        loader,
        total=total_batches,
        desc="GAN Training",
        leave=False
    )

    for index, batch in enumerate(progress):

        L = batch["input"].to(
            device, non_blocking=use_amp
        )

        real_ab = batch["target"].to(
            device, non_blocking=use_amp
        )

        batch_size = L.shape[0]

        optimizer_g.zero_grad(set_to_none=True)

        # Generator forward pass
        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):
            fake_ab = generator(L)

        # ==========================================
        # A. Train Discriminator
        # ==========================================

        set_requires_grad(discriminator, True)

        optimizer_d.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            real_logits = discriminator(
                L, real_ab
            )

            fake_logits = discriminator(
                L, fake_ab.detach()
            )

        real_logits = real_logits.float()
        fake_logits = fake_logits.float()

        loss_real = criterion_adv(
            real_logits,
            torch.ones_like(real_logits)
        )

        loss_fake = criterion_adv(
            fake_logits,
            torch.zeros_like(fake_logits)
        )

        loss_d = 0.5 * (loss_real + loss_fake)

        if not torch.isfinite(loss_d):
            raise RuntimeError(
                "Non-finite Discriminator loss."
            )

        scaler_d.scale(loss_d).backward()
        scaler_d.step(optimizer_d)
        scaler_d.update()

        # ==========================================
        # B. Train Generator
        # ==========================================

        optimizer_d.zero_grad(set_to_none=True)

        set_requires_grad(discriminator, False)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            generated_logits = discriminator(
                L, fake_ab
            )

        generated_logits = generated_logits.float()

        loss_adv = criterion_adv(
            generated_logits,
            torch.ones_like(generated_logits)
        )

        loss_l1 = criterion_l1(
            fake_ab.float(), real_ab
        )

        loss_g = loss_adv + lambda_l1 * loss_l1

        if not torch.isfinite(loss_g):
            raise RuntimeError(
                "Non-finite Generator loss."
            )

        scaler_g.scale(loss_g).backward()
        scaler_g.step(optimizer_g)
        scaler_g.update()

        set_requires_grad(discriminator, True)

        # ==========================================
        # C. Record training statistics
        # ==========================================

        values = {

            "generator_loss": loss_g.item(),

            "discriminator_loss": loss_d.item(),

            "adversarial_loss": loss_adv.item(),

            "reconstruction_loss": loss_l1.item(),

            "d_real_probability":
                real_logits.detach().sigmoid().mean().item(),

            "d_fake_probability":
                fake_logits.detach().sigmoid().mean().item()
        }

        for key, value in values.items():
            totals[key] += value * batch_size

        total_samples += batch_size

        progress.set_postfix(
            G=f"{totals['generator_loss']/total_samples:.4f}",
            D=f"{totals['discriminator_loss']/total_samples:.4f}",
            L1=f"{totals['reconstruction_loss']/total_samples:.4f}"
        )

        if max_batches is not None:
            if index + 1 >= max_batches:
                break

    progress.close()

    if total_samples == 0:
        raise RuntimeError("No training samples processed.")

    return {
        key: value / total_samples
        for key, value in totals.items()
    }


# ==================================================
# 6. Validate Generator
# ==================================================

@torch.inference_mode()
def validate(generator, loader, device, max_batches=None):

    generator.eval()

    totals = {
        "validation_l1": 0.0,
        "grayscale_baseline": 0.0,
        "predicted_chroma": 0.0,
        "target_chroma": 0.0,
        "chroma_gap": 0.0
    }

    total_samples = 0

    total_batches = (
        len(loader) if max_batches is None
        else min(len(loader), max_batches)
    )

    progress = tqdm(
        loader,
        total=total_batches,
        desc="Validation",
        leave=False
    )

    for index, batch in enumerate(progress):

        L = batch["input"].to(device)

        real_ab = batch["target"].to(device)

        # FP32 validation
        fake_ab = generator(L)

        if not torch.isfinite(fake_ab).all():
            raise RuntimeError(
                "Non-finite validation predictions."
            )

        batch_size = L.shape[0]

        l1 = (fake_ab - real_ab).abs().mean()

        baseline = real_ab.abs().mean()

        # Mean normalized chroma per image
        pred_chroma = torch.linalg.vector_norm(
            fake_ab, dim=1
        ).mean(dim=(1, 2))

        true_chroma = torch.linalg.vector_norm(
            real_ab, dim=1
        ).mean(dim=(1, 2))

        chroma_gap = (
            pred_chroma - true_chroma
        ).abs().mean()

        values = {
            "validation_l1": l1.item(),
            "grayscale_baseline": baseline.item(),
            "predicted_chroma": pred_chroma.mean().item(),
            "target_chroma": true_chroma.mean().item(),
            "chroma_gap": chroma_gap.item()
        }

        for key, value in values.items():
            totals[key] += value * batch_size

        total_samples += batch_size

        if max_batches is not None:
            if index + 1 >= max_batches:
                break

    progress.close()

    if total_samples == 0:
        raise RuntimeError("No validation samples processed.")

    metrics = {
        key: value / total_samples
        for key, value in totals.items()
    }

    metrics["baseline_improvement_pct"] = (
        100 * (
            metrics["grayscale_baseline"]
            - metrics["validation_l1"]
        )
        / max(metrics["grayscale_baseline"], 1e-8)
    )

    # Experimental model-selection criterion
    metrics["color_score"] = (
        metrics["validation_l1"]
        + 0.25 * metrics["chroma_gap"]
    )

    return metrics


# ==================================================
# 7. Atomic checkpoint saving
# ==================================================

def save_checkpoint(path, state):

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    temporary_path.replace(path)


# ==================================================
# 8. Main function
# ==================================================

def main():

    args = parse_args()

    set_seed(args.seed)
    torch.set_num_threads(2)

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    experiment = (
        "colorization_gan_smoke"
        if args.smoke_test
        else "colorization_gan_E3"
    )

    experiment_dir = CHECKPOINT_DIR / experiment

    experiment_dir.mkdir(
        parents=True, exist_ok=True
    )

    best_path = experiment_dir / "best.pt"
    best_color_path = experiment_dir / "best_color.pt"
    last_path = experiment_dir / "last.pt"

    history_path = (
        METRICS_DIR / f"{experiment}_history.csv"
    )

    # Protect existing experiments
    if args.resume:

        if not last_path.exists():
            raise FileNotFoundError(last_path)

    elif not args.smoke_test:

        if any(
            p.exists()
            for p in [
                best_path,
                best_color_path,
                last_path,
                history_path
            ]
        ):
            raise FileExistsError(
                "Experiment already exists. Use --resume."
            )

    print("=" * 60)
    print("PhotoReviveAI - Conditional GAN Training")
    print("=" * 60)

    print("Experiment:", experiment)
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Generator LR:", args.lr_g)
    print("Discriminator LR:", args.lr_d)
    print("Lambda L1:", args.lambda_l1)
    print("Mixed precision:", use_amp)
    print("Smoke test:", args.smoke_test)

    # ==============================================
    # 9. Initialize models
    # ==============================================

    generator = ColorizationUNet().to(device)

    discriminator = PatchDiscriminator().to(device)

    if not args.resume:

        pretrained_path = (
            CHECKPOINT_DIR
            / "colorization_unet_E2"
            / "best.pt"
        )

        pretrained = torch.load(
            pretrained_path,
            map_location="cpu",
            weights_only=True
        )

        generator.load_state_dict(
            pretrained["model_state_dict"]
        )

        print(
            "\nGenerator initialized from U-Net epoch:",
            pretrained["epoch"]
        )

        del pretrained

    print(
        "Generator parameters:",
        sum(p.numel() for p in generator.parameters())
    )

    print(
        "Discriminator parameters:",
        sum(p.numel() for p in discriminator.parameters())
    )

    # ==============================================
    # 10. Separate optimizers and AMP scalers
    # ==============================================

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=args.lr_g,
        betas=(0.5, 0.999)
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=args.lr_d,
        betas=(0.5, 0.999)
    )

    scaler_g = torch.amp.GradScaler(
        "cuda", init_scale=256.0, enabled=use_amp
    )

    scaler_d = torch.amp.GradScaler(
        "cuda", init_scale=256.0, enabled=use_amp
    )

    # ==============================================
    # 11. DataLoaders
    # ==============================================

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

    # ==============================================
    # 12. Initialize training state
    # ==============================================

    start_epoch = 1

    best_val_loss = float("inf")
    best_color_score = float("inf")

    best_epoch = 0
    best_color_epoch = 0

    history = []

    # ==============================================
    # 13. Resume training
    # ==============================================

    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location=device,
            weights_only=True
        )

        config = checkpoint["config"]

        for key in [
            "batch_size", "lr_g", "lr_d",
            "lambda_l1", "patch_size",
            "seed", "device", "num_workers"
        ]:

            if config[key] != getattr(args, key):
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
                )

        generator.load_state_dict(
            checkpoint["model_state_dict"]
        )

        discriminator.load_state_dict(
            checkpoint["discriminator_state_dict"]
        )

        optimizer_g.load_state_dict(
            checkpoint["optimizer_g_state_dict"]
        )

        optimizer_d.load_state_dict(
            checkpoint["optimizer_d_state_dict"]
        )

        scaler_g.load_state_dict(
            checkpoint["scaler_g_state_dict"]
        )

        scaler_d.load_state_dict(
            checkpoint["scaler_d_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_val_loss = checkpoint["best_val_loss"]
        best_color_score = checkpoint["best_color_score"]

        best_epoch = checkpoint["best_epoch"]
        best_color_epoch = checkpoint["best_color_epoch"]

        history = checkpoint["history"]

        del checkpoint

        print("\nCheckpoint restored successfully.")
        print("Resuming from epoch:", start_epoch)

        if start_epoch > args.epochs:
            print("Requested epochs already completed.")
            return

    # Save initial weights for smoke-test verification
    if args.smoke_test:

        initial_g = [
            p.detach().cpu().clone()
            for p in generator.parameters()
        ]

        initial_d = [
            p.detach().cpu().clone()
            for p in discriminator.parameters()
        ]

    # ==============================================
    # 14. Main training loop
    # ==============================================

    training_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):

        epoch_start = time.perf_counter()

        print("\n" + "=" * 60)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 60)

        if use_amp:
            torch.cuda.reset_peak_memory_stats()

        train_metrics = train_epoch(
            generator,
            discriminator,
            train_loader,
            optimizer_g,
            optimizer_d,
            scaler_g,
            scaler_d,
            device,
            args.lambda_l1,
            use_amp,
            max_batches=3 if args.smoke_test else None
        )

        val_metrics = validate(
            generator,
            val_loader,
            device,
            max_batches=2 if args.smoke_test else None
        )

        if use_amp:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
            "epoch_time_seconds": elapsed
        }

        if use_amp:

            record["peak_gpu_memory_mib"] = (
                torch.cuda.max_memory_allocated() / 1024**2
            )

        history.append(record)

        for key, value in record.items():

            if key != "epoch":
                print(f"{key}: {value:.6f}")

        # ==========================================
        # 15. Model selection
        # ==========================================

        improved_l1 = (
            val_metrics["validation_l1"] < best_val_loss
        )

        improved_color = (
            val_metrics["color_score"] < best_color_score
        )

        if improved_l1:

            best_val_loss = val_metrics["validation_l1"]
            best_epoch = epoch

        if improved_color:

            best_color_score = val_metrics["color_score"]
            best_color_epoch = epoch

        state = {
            "epoch": epoch,

            "model_state_dict":
                generator.state_dict(),

            "discriminator_state_dict":
                discriminator.state_dict(),

            "optimizer_g_state_dict":
                optimizer_g.state_dict(),

            "optimizer_d_state_dict":
                optimizer_d.state_dict(),

            "scaler_g_state_dict":
                scaler_g.state_dict(),

            "scaler_d_state_dict":
                scaler_d.state_dict(),

            "best_val_loss": best_val_loss,

            "best_color_score": best_color_score,

            "best_epoch": best_epoch,

            "best_color_epoch": best_color_epoch,

            "history": history,

            "config": vars(args)
        }

        if improved_l1:

            save_checkpoint(best_path, state)

            print("Best reconstruction checkpoint saved.")

        if improved_color:

            save_checkpoint(best_color_path, state)

            print("Best color-score checkpoint saved.")

        save_checkpoint(last_path, state)

        temporary_history = history_path.with_suffix(".tmp")

        pd.DataFrame(history).to_csv(
            temporary_history,
            index=False
        )

        temporary_history.replace(history_path)

        print("Last checkpoint and history saved.")

    # ==============================================
    # 16. Verify both optimizer updates
    # ==============================================

    if args.smoke_test:

        g_change = sum(
            (p.detach().cpu() - old).abs().sum().item()
            for p, old in zip(
                generator.parameters(), initial_g
            )
        )

        d_change = sum(
            (p.detach().cpu() - old).abs().sum().item()
            for p, old in zip(
                discriminator.parameters(), initial_d
            )
        )

        print("Generator weight change:", g_change)
        print("Discriminator weight change:", d_change)
        print("Generator AMP scale:", scaler_g.get_scale())
        print("Discriminator AMP scale:", scaler_d.get_scale())
        assert np.isfinite(g_change) and g_change > 0

        assert np.isfinite(d_change) and d_change > 0

        print("\nGenerator weight change:", g_change)
        print("Discriminator weight change:", d_change)

        print("Generator optimizer update: PASSED")
        print("Discriminator optimizer update: PASSED")

    # ==============================================
    # 17. Training summary
    # ==============================================

    elapsed = time.perf_counter() - training_start

    cumulative = sum(
        row["epoch_time_seconds"]
        for row in history
    )

    print("\n" + "=" * 60)
    print("GAN TRAINING SUMMARY")
    print("=" * 60)

    print("Completed epochs:", len(history))

    print("Best reconstruction epoch:", best_epoch)

    print("Best validation L1:", best_val_loss)

    print("Best color-score epoch:", best_color_epoch)

    print("Best color score:", best_color_score)

    print(f"Current run seconds: {elapsed:.2f}")

    print(f"Cumulative epoch seconds: {cumulative:.2f}")

    print("Best reconstruction checkpoint:", best_path)

    print("Best color checkpoint:", best_color_path)

    print("Last checkpoint:", last_path)

    print("History:", history_path)

    if args.smoke_test:

        print("\nGAN SMOKE TEST PASSED")

        print(
            "Only 3 training and 2 validation batches "
            "were processed."
        )

        print("These are not final model metrics.")

    print("=" * 60)


if __name__ == "__main__":
    main()
