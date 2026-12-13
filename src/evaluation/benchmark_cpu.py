import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.colorization_autoencoder import ColorizationAutoencoder
from src.models.colorization_unet import ColorizationUNet
from src.models.colorization_resnet_unet import ColorizationResNetUNet
from src.models.dncnn import DnCNN
from src.models.denoising_unet import DenoisingUNet
from src.models.deblurring_rescnn import DeblurringResCNN
from src.models.deblurring_unet import DeblurringUNet
from src.models.srcnn import SRCNN
from src.models.espcn import ESPCN


ROOT = Path(__file__).resolve().parents[2]

MODELS = [
    (
        "E1_Autoencoder",
        "colorization",
        ColorizationAutoencoder,
        "colorization_autoencoder_E1"
    ),
    (
        "E2_UNet",
        "colorization",
        ColorizationUNet,
        "colorization_unet_E2"
    ),
    (
        "E3_GAN",
        "colorization",
        ColorizationUNet,
        "colorization_gan_E3"
    ),
    (
        "E4_ResNetUNet",
        "colorization",
        ColorizationResNetUNet,
        "colorization_resnet_E4"
    ),
    (
        "D1_DnCNN",
        "denoising",
        DnCNN,
        "denoising_dncnn_D1"
    ),
    (
        "D2_UNet",
        "denoising",
        DenoisingUNet,
        "denoising_unet_D2"
    ),
    (
        "B1_ResCNN",
        "deblurring",
        DeblurringResCNN,
        "deblurring_rescnn_B1"
    ),
    (
        "B2_UNet",
        "deblurring",
        DeblurringUNet,
        "deblurring_unet_B2"
    ),
    (
        "S1_SRCNN",
        "super_resolution",
        SRCNN,
        "super_resolution_srcnn_S1"
    ),
    (
        "S2_ESPCN",
        "super_resolution",
        ESPCN,
        "super_resolution_espcn_S2"
    )
]


def load_model(model_class, experiment):

    path = ROOT / "checkpoints" / experiment / "best.pt"

    assert path.exists(), f"Missing checkpoint: {path}"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if model_class is ColorizationResNetUNet:
        model = model_class(pretrained=False)
    else:
        model = model_class()

    expected_keys = set(model.state_dict().keys())

    # Supports standard models and GAN generator checkpoints
    candidates = [checkpoint]

    candidates.extend(
        value for value in checkpoint.values()
        if isinstance(value, dict)
    )

    for candidate in candidates:

        if set(candidate.keys()) == expected_keys:

            model.load_state_dict(candidate, strict=True)
            break

    else:

        raise RuntimeError(
            f"No matching model weights found in {path}. "
            f"Checkpoint keys: {list(checkpoint.keys())}"
        )

    model = model.cpu().float().eval()

    assert all(
        p.device.type == "cpu"
        for p in model.parameters()
    )

    epoch = checkpoint.get("epoch", "unknown")

    return model, epoch


def create_input(task, output_size):

    if task == "colorization":

        return torch.rand(
            1, 1, output_size, output_size
        )

    if task == "super_resolution":

        size = output_size // 4

        return torch.rand(1, 3, size, size)

    return torch.rand(
        1, 3, output_size, output_size
    )


@torch.inference_mode()
def benchmark(model, inputs, warmup, repeats):

    for _ in range(warmup):
        output = model(inputs)

    assert torch.isfinite(output).all()

    timings = []

    for _ in range(repeats):

        start = time.perf_counter()

        output = model(inputs)

        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

    timings = np.asarray(timings)

    return output, {
        "mean_ms": float(np.mean(timings)),
        "median_ms": float(np.median(timings)),
        "p90_ms": float(np.percentile(timings, 90)),
        "min_ms": float(np.min(timings)),
        "std_ms": float(np.std(timings)),
        "images_per_second": float(
            1000 / np.mean(timings)
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    sizes = [256] if args.smoke_test else [256, 512]

    warmup = 1 if args.smoke_test else 3
    repeats = 2 if args.smoke_test else 10

    records = []

    print("=" * 65)
    print("PhotoReviveAI - CPU Inference Benchmark")
    print("=" * 65)

    print("Device: CPU")
    print("Precision: FP32")
    print("PyTorch:", torch.__version__)
    print("Platform:", platform.platform())
    print("CPU threads:", torch.get_num_threads())
    print("Batch size: 1")
    print("Warm-up runs:", warmup)
    print("Timed runs:", repeats)
    print("Smoke test:", args.smoke_test)

    for name, task, model_class, experiment in MODELS:

        print("\n" + "-" * 65)
        print("Model:", name)

        model, epoch = load_model(
            model_class,
            experiment
        )

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        parameter_bytes = sum(
            p.numel() * p.element_size()
            for p in model.parameters()
        )

        buffer_bytes = sum(
            b.numel() * b.element_size()
            for b in model.buffers()
        )

        state_mib = (
            parameter_bytes + buffer_bytes
        ) / 1024**2

        print("Checkpoint epoch:", epoch)
        print("Parameters:", parameters)
        print("Model state MiB:", round(state_mib, 4))

        for size in sizes:

            inputs = create_input(task, size)

            output, metrics = benchmark(
                model,
                inputs,
                warmup,
                repeats
            )

            channels = 2 if task == "colorization" else 3

            assert output.shape == (
                1, channels, size, size
            )

            assert torch.isfinite(output).all()

            records.append({
                "model": name,
                "task": task,
                "checkpoint_epoch": epoch,
                "parameters": parameters,
                "model_state_mib": state_mib,
                "input_height": inputs.shape[-2],
                "input_width": inputs.shape[-1],
                "output_height": size,
                "output_width": size,
                "cpu_threads": args.threads,
                **metrics
            })

            print(
                f"Output: {size}x{size} | "
                f"Mean: {metrics['mean_ms']:.2f} ms | "
                f"Median: {metrics['median_ms']:.2f} ms | "
                f"P90: {metrics['p90_ms']:.2f} ms"
            )

        del model, inputs, output

    results = pd.DataFrame(records)

    assert len(results) == len(MODELS) * len(sizes)

    suffix = "_smoke" if args.smoke_test else ""

    path = (
        ROOT / "results" / "metrics" /
        f"cpu_inference_benchmark{suffix}.csv"
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(path, index=False)

    columns = [
        "model",
        "output_height",
        "parameters",
        "model_state_mib",
        "mean_ms",
        "median_ms",
        "p90_ms",
        "images_per_second"
    ]

    print("\n" + "=" * 65)
    print("CPU BENCHMARK RESULTS")
    print("=" * 65)

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nResults saved:", path)

    print("Models evaluated:", len(MODELS))
    print("Benchmark configurations:", len(results))

    if args.smoke_test:
        print("CPU BENCHMARK SMOKE TEST PASSED")
    else:
        print("CPU BENCHMARK COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":
    main()
