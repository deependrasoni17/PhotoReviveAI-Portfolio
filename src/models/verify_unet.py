import argparse
import time

import torch
import torch.nn as nn

from src.models.colorization_unet import (
    ColorizationUNet
)

from src.data.restoration_dataset import (
    create_dataloader
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(2)

    device = torch.device(args.device)

    if device.type == "cuda":

        assert torch.cuda.is_available()

        torch.cuda.reset_peak_memory_stats()

    def synchronize():

        if device.type == "cuda":

            torch.cuda.synchronize()

    print("=" * 60)
    print("PhotoReviveAI - U-Net Verification")
    print("=" * 60)

    print("Device:", device)

    # Initialize model
    model = ColorizationUNet().to(device)

    model.train()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    model_size = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / 1024**2

    print("Trainable parameters:", parameters)

    print(
        f"Model size: {model_size:.3f} MiB"
    )

    # Load actual dataset samples
    loader = create_dataloader(
        split="train",
        task="colorization",
        batch_size=args.batch_size,
        patch_size=256,
        num_workers=0,
        seed=42
    )

    batch = next(iter(loader))

    inputs = batch["input"].to(device)

    targets = batch["target"].to(device)

    print("\nInput shape:", inputs.shape)

    print("Target shape:", targets.shape)

    # Loss and optimizer
    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    initial_weights = [
        p.detach().clone()
        for p in model.parameters()
    ]

    optimizer.zero_grad(set_to_none=True)

    # Forward propagation
    synchronize()

    start = time.perf_counter()

    predictions = model(inputs)

    synchronize()

    forward_time = (
        time.perf_counter() - start
    )

    print(
        "Prediction shape:",
        predictions.shape
    )

    # Verify output
    assert predictions.shape == targets.shape

    assert torch.isfinite(predictions).all()

    assert predictions.min().item() >= -1.0

    assert predictions.max().item() <= 1.0

    print(
        "Prediction range:",
        predictions.min().item(),
        predictions.max().item()
    )

    print("Output verification: PASSED")

    # Calculate loss
    loss = criterion(
        predictions,
        targets
    )

    assert torch.isfinite(loss)

    baseline_loss = targets.abs().mean()

    print(
        f"\nInitial L1 loss: {loss.item():.6f}"
    )

    print(
        f"Grayscale baseline: "
        f"{baseline_loss.item():.6f}"
    )

    # Backpropagation
    synchronize()

    start = time.perf_counter()

    loss.backward()

    synchronize()

    backward_time = (
        time.perf_counter() - start
    )

    grad_square_sum = 0.0

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

        grad_square_sum += (
            parameter.grad.detach()
            .float()
            .square()
            .sum()
            .item()
        )

    gradient_norm = grad_square_sum ** 0.5

    assert gradient_norm > 0

    print(
        f"Gradient norm: {gradient_norm:.6f}"
    )

    print("Backpropagation: PASSED")

    # Optimizer update
    optimizer.step()

    weight_change = sum(

        (p.detach() - old).abs().sum().item()

        for p, old in zip(
            model.parameters(),
            initial_weights
        )
    )

    assert weight_change > 0

    print(
        f"Total weight change: "
        f"{weight_change:.6f}"
    )

    print("Optimizer update: PASSED")

    # Timing
    print(
        f"\nForward time: "
        f"{forward_time:.4f} seconds"
    )

    print(
        f"Backward time: "
        f"{backward_time:.4f} seconds"
    )

    # GPU memory
    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(
            f"Peak allocated GPU memory: "
            f"{peak_memory:.2f} MiB"
        )

    print("\n" + "=" * 60)
    print("ALL U-NET VERIFICATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()