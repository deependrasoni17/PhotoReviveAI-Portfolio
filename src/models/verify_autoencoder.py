import time

import torch
import torch.nn as nn

from src.models.colorization_autoencoder import (
    ColorizationAutoencoder
)

from src.data.restoration_dataset import (
    create_dataloader
)


def main():

    torch.manual_seed(42)
    torch.set_num_threads(2)

    device = torch.device("cpu")

    print("=" * 60)
    print("PhotoReviveAI - Autoencoder Verification")
    print("=" * 60)

    # Initialize model
    model = ColorizationAutoencoder().to(device)

    model.train()

    print("\nModel architecture:")
    print(model)

    # Count parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    parameter_memory = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / 1024**2

    print("\nTotal parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    print(
        "Parameter memory:",
        round(parameter_memory, 3),
        "MiB"
    )

    # Load actual training samples
    loader = create_dataloader(
        split="train",
        task="colorization",
        batch_size=2,
        patch_size=256,
        num_workers=0
    )

    batch = next(iter(loader))

    inputs = batch["input"].to(device)
    targets = batch["target"].to(device)

    print("\nInput shape:", tuple(inputs.shape))
    print("Target shape:", tuple(targets.shape))

    # Forward propagation
    start = time.perf_counter()

    predictions = model(inputs)

    forward_time = time.perf_counter() - start

    print(
        "Prediction shape:",
        tuple(predictions.shape)
    )

    print(
        "Prediction range:",
        round(predictions.min().item(), 5),
        round(predictions.max().item(), 5)
    )

    assert predictions.shape == targets.shape

    assert torch.isfinite(predictions).all()

    assert predictions.min() >= -1.00001
    assert predictions.max() <= 1.00001

    print("Forward propagation: PASSED")

    # Loss calculation
    criterion = nn.L1Loss()

    loss = criterion(predictions, targets)

    assert torch.isfinite(loss)

    print("\nInitial model L1 loss:", loss.item())

    # Grayscale baseline
    grayscale_predictions = torch.zeros_like(targets)

    baseline_loss = criterion(
        grayscale_predictions,
        targets
    )

    print(
        "Grayscale baseline loss:",
        baseline_loss.item()
    )

    # Backpropagation
    model.zero_grad(set_to_none=True)

    start = time.perf_counter()

    loss.backward()

    backward_time = time.perf_counter() - start

    gradients = [
        p.grad
        for p in model.parameters()
        if p.requires_grad
    ]

    assert all(g is not None for g in gradients)

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    gradient_norm = torch.sqrt(
        sum(
            g.detach().pow(2).sum()
            for g in gradients
        )
    ).item()

    assert gradient_norm > 0

    print("\nGradient norm:", gradient_norm)

    print("Backpropagation: PASSED")

    print(
        "Forward time:",
        round(forward_time, 4),
        "seconds"
    )

    print(
        "Backward time:",
        round(backward_time, 4),
        "seconds"
    )

    assert total_params == 337426

    print("\nParameter verification: PASSED")

    print("\n" + "=" * 60)
    print("All autoencoder verification checks passed.")
    print("No optimizer updates performed.")
    print("Model is ready for training pipeline development.")
    print("=" * 60)


if __name__ == "__main__":

    main()