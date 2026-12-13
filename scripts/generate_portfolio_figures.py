from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics"
OUTPUT = ROOT / "results/figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0F172A"
TEAL = "#0D9488"
BLUE = "#2563EB"
GRAY = "#94A3B8"

COLORS = [
    "#2563EB",
    "#D97706",
    "#7C3AED",
    "#0D9488"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelcolor": NAVY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.alpha": 0.18,
    "savefig.dpi": 300
})

TASKS = {
    "colorization": (
        "Colorization",
        "colorization_all_comparison_E4.csv",
        "E4_ResNetUNet"
    ),
    "denoising": (
        "Denoising",
        "denoising_final_comparison.csv",
        "D2_UNet"
    ),
    "deblurring": (
        "Deblurring",
        "deblurring_final_comparison.csv",
        "B2_UNet"
    ),
    "super_resolution": (
        "4x Super-resolution",
        "sr_final_comparison.csv",
        "S2_ESPCN"
    )
}

NAMES = {
    "E0_Grayscale": "Grayscale",
    "E1_Autoencoder": "Autoencoder",
    "E2_UNet": "U-Net",
    "E3a_GAN_Reconstruction": "GAN (reconstruction)",
    "E3b_GAN_Color": "GAN (color)",
    "E3_GAN": "GAN",
    "E4_ResNetUNet": "ResNet18 U-Net",
    "D0a_Noisy": "Noisy input",
    "D0b_Gaussian": "Gaussian filter",
    "D0c_Median": "Median filter",
    "D1_DnCNN": "DnCNN",
    "D2_UNet": "Residual U-Net",
    "B0a_Blurred": "Blurred input",
    "B0b_Unsharp": "Unsharp masking",
    "B0c_Wiener": "Wiener filter",
    "B1_ResCNN": "Residual CNN",
    "B2_UNet": "Residual U-Net",
    "S0a_Nearest": "Nearest neighbor",
    "S0b_Bilinear": "Bilinear",
    "S0c_Bicubic": "Bicubic",
    "S1_SRCNN": "SRCNN",
    "S2_ESPCN": "ESPCN"
}


def label(name):
    return NAMES.get(name, name.replace("_", " "))


def save(fig, filename):
    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)
    print("CREATED:", path.name)


def horizontal_comparison(ax, df, metric, selected):

    df = df.sort_values(metric)

    colors = [
        TEAL if model == selected else GRAY
        for model in df["model"]
    ]

    bars = ax.barh(
        df["model"].map(label),
        df[metric],
        color=colors,
        height=0.62
    )

    fmt = "%.2f" if metric == "PSNR" else "%.4f"

    ax.bar_label(
        bars,
        fmt=fmt,
        padding=4,
        fontsize=10
    )

    upper = (
        df[metric].max() * 1.20
        if metric == "PSNR"
        else 1.16
    )

    ax.set_xlim(0, upper)
    ax.set_xlabel(
        "PSNR (dB)" if metric == "PSNR" else "SSIM"
    )

    ax.grid(axis="x")


# =====================================================
# 1 & 2. Validation PSNR and SSIM
# =====================================================

for metric in ["PSNR", "SSIM"]:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 9),
        constrained_layout=True
    )

    for ax, (_, info) in zip(
        axes.flat, TASKS.items()
    ):

        title, filename, selected = info

        df = pd.read_csv(METRICS / filename)

        horizontal_comparison(
            ax, df, metric, selected
        )

        ax.set_title(title)

    fig.suptitle(
        f"PhotoReviveAI | Validation {metric} Comparison\n"
        "Higher is better | Teal indicates deployment model",
        fontsize=18,
        fontweight="bold",
        color=NAVY
    )

    save(fig, f"validation_{metric.lower()}.png")


# =====================================================
# 3. Held-out test performance
# =====================================================

test = pd.read_csv(
    METRICS / "final_test_comparison.csv"
)

fig, axes = plt.subplots(
    4, 2,
    figsize=(15, 14),
    constrained_layout=True
)

for row, (task, info) in enumerate(TASKS.items()):

    title, _, selected = info

    subset = test[test["task"] == task]

    for col, metric in enumerate(["PSNR", "SSIM"]):

        ax = axes[row, col]

        horizontal_comparison(
            ax, subset, metric, selected
        )

        ax.set_title(f"{title} - {metric}")

fig.suptitle(
    "PhotoReviveAI | Held-out Test Performance\n"
    "1,000 unseen test images per task",
    fontsize=19,
    fontweight="bold",
    color=NAVY
)

save(fig, "heldout_test_performance.png")


# =====================================================
# 4. Training and validation convergence
# =====================================================

HISTORIES = {
    "colorization": [
        ("colorization_autoencoder_E1", "Autoencoder"),
        ("colorization_unet_E2", "U-Net"),
        ("colorization_gan_E3", "GAN"),
        ("colorization_resnet_E4", "ResNet18 U-Net")
    ],
    "denoising": [
        ("denoising_dncnn_D1", "DnCNN"),
        ("denoising_unet_D2", "Residual U-Net")
    ],
    "deblurring": [
        ("deblurring_rescnn_B1", "Residual CNN"),
        ("deblurring_unet_B2", "Residual U-Net")
    ],
    "super_resolution": [
        ("super_resolution_srcnn_S1", "SRCNN"),
        ("super_resolution_espcn_S2", "ESPCN")
    ]
}

fig, axes = plt.subplots(
    4, 2,
    figsize=(16, 15),
    constrained_layout=True
)

for row, (task, histories) in enumerate(
    HISTORIES.items()
):

    for i, (filename, name) in enumerate(histories):

        df = pd.read_csv(
            METRICS / f"{filename}_history.csv"
        ).sort_values("epoch")

        if task == "colorization":

            if name == "GAN":
                train_col = "reconstruction_loss"
                val_col = "validation_l1"
            else:
                train_col = "train_loss"
                val_col = "validation_loss"

            loss_name = "L1 reconstruction loss"

        else:

            train_col = "train_mse"
            val_col = "validation_mse"

            loss_name = "MSE loss"

        axes[row, 0].plot(
            df["epoch"],
            df[train_col],
            label=name,
            color=COLORS[i],
            linewidth=1.8
        )

        axes[row, 1].plot(
            df["epoch"],
            df[val_col],
            label=name,
            color=COLORS[i],
            linewidth=1.8
        )

    for col, split in enumerate(
        ["Training", "Validation"]
    ):

        ax = axes[row, col]

        ax.set_title(
            f"{TASKS[task][0]} - {split}"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(loss_name)
        ax.grid(True)
        ax.legend(fontsize=9)

fig.suptitle(
    "PhotoReviveAI | Training and Validation Convergence\n"
    "GAN curves show reconstruction loss, not total adversarial loss",
    fontsize=18,
    fontweight="bold",
    color=NAVY
)

save(fig, "training_curves.png")


# =====================================================
# 5. CPU inference latency
# =====================================================

cpu = pd.read_csv(
    METRICS / "cpu_inference_benchmark.csv"
)

pivot = cpu.pivot(
    index=["task", "model"],
    columns="output_height",
    values="mean_ms"
).reset_index()

pivot = pivot.sort_values(512)

y = np.arange(len(pivot))

fig, ax = plt.subplots(figsize=(13, 8))

ax.barh(
    y - 0.18,
    pivot[256],
    height=0.34,
    label="256 x 256 output",
    color=BLUE
)

bars = ax.barh(
    y + 0.18,
    pivot[512],
    height=0.34,
    label="512 x 512 output",
    color=TEAL
)

ax.set_yticks(
    y,
    pivot["model"].map(
        lambda name: name.replace("_", " ")
    )
)

ax.bar_label(
    bars,
    fmt="%.1f",
    padding=4,
    fontsize=9
)

ax.set_xscale("log")
ax.set_xlim(5, 4000)

ax.set_xlabel(
    "Mean inference latency (ms, log scale)"
)

ax.set_title(
    "PhotoReviveAI | CPU Inference Benchmark\n"
    "FP32 | 2 CPU threads | Model-only latency",
    fontsize=17,
    pad=20
)

ax.legend()
ax.grid(axis="x")

fig.tight_layout()

save(fig, "cpu_latency_comparison.png")


# =====================================================
# 6. Model size versus validation PSNR
# =====================================================

cpu512 = cpu[cpu["output_height"] == 512].copy()

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9),
    constrained_layout=True
)

for ax, (task, info) in zip(
    axes.flat, TASKS.items()
):

    title, filename, selected = info

    val = pd.read_csv(
        METRICS / filename
    )[["model", "PSNR"]].copy()

    # CPU benchmark uses the reconstruction GAN
    # checkpoint rather than the color checkpoint.

    val["model"] = val["model"].replace({
        "E3a_GAN_Reconstruction": "E3_GAN"
    })

    merged = cpu512[
        cpu512["task"] == task
    ].merge(
        val,
        on="model",
        how="inner",
        validate="one_to_one"
    )

    for i, (_, record) in enumerate(
        merged.iterrows()
    ):

        chosen = record["model"] == selected

        ax.scatter(
            record["model_state_mib"],
            record["PSNR"],
            s=130 if chosen else 85,
            color=TEAL if chosen else COLORS[i],
            marker="*" if chosen else "o",
            label=label(record["model"]),
            edgecolors="white",
            linewidth=0.8
        )

    ax.set_xscale("log")
    ax.set_title(title)

    ax.set_xlabel(
        "Model state size (MiB, log scale)"
    )

    ax.set_ylabel("Validation PSNR (dB)")
    ax.grid(True)
    ax.legend(fontsize=9)

fig.suptitle(
    "PhotoReviveAI | Model Size vs Reconstruction Quality\n"
    "Star indicates selected deployment model",
    fontsize=18,
    fontweight="bold",
    color=NAVY
)

save(fig, "model_size_tradeoff.png")

print("=" * 60)
print("ALL SIX PORTFOLIO FIGURES GENERATED")
print("=" * 60)
