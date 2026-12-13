import time
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps
from skimage.color import rgb2lab, lab2rgb

from src.models.colorization_resnet_unet import ColorizationResNetUNet
from src.models.denoising_unet import DenoisingUNet
from src.models.deblurring_unet import DeblurringUNet
from src.models.espcn import ESPCN


ROOT = Path(__file__).resolve().parents[2]

WEIGHTS = ROOT / "app" / "model_weights"

MODEL_NAMES = {
    "colorization": "ResNet18 U-Net",
    "denoising": "Residual U-Net",
    "deblurring": "Residual U-Net",
    "super_resolution": "ESPCN"
}


@lru_cache(maxsize=4)
def get_model(task):

    if task == "colorization":

        model = ColorizationResNetUNet(
            pretrained=False
        )

    elif task == "denoising":

        model = DenoisingUNet()

    elif task == "deblurring":

        model = DeblurringUNet()

    elif task == "super_resolution":

        model = ESPCN(scale=4)

    else:

        raise ValueError(f"Unknown task: {task}")

    state = torch.load(
        WEIGHTS / f"{task}.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    return model.cpu().float().eval()


def prepare_image(image, task, max_output_side):

    image = ImageOps.exif_transpose(image)

    # Composite transparent images on white
    rgba = image.convert("RGBA")

    background = Image.new(
        "RGBA", rgba.size, "white"
    )

    image = Image.alpha_composite(
        background, rgba
    ).convert("RGB")

    limit = (
        max_output_side // 4
        if task == "super_resolution"
        else max_output_side
    )

    image.thumbnail(
        (limit, limit),
        Image.Resampling.LANCZOS
    )

    return image


def pad_tensor(x, multiple):

    height, width = x.shape[-2:]

    pad_h = (-height) % multiple
    pad_w = (-width) % multiple

    return F.pad(
        x,
        (0, pad_w, 0, pad_h),
        mode="replicate"
    )


def to_image(array):

    array = np.clip(array, 0, 1)

    array = np.rint(
        array * 255
    ).astype(np.uint8)

    return Image.fromarray(array)


def lab_to_rgb(lightness, ab):

    lab = np.concatenate(
        [lightness * 100.0, ab * 128.0],
        axis=-1
    )

    return np.clip(lab2rgb(lab), 0, 1)


@torch.inference_mode()
def restore_image(
    image,
    task,
    max_output_side=512
):

    if task not in MODEL_NAMES:

        raise ValueError(f"Unknown task: {task}")

    if not isinstance(image, Image.Image):

        raise TypeError("Expected a PIL image")

    if not 32 <= max_output_side <= 1024:

        raise ValueError(
            "max_output_side must be between 32 and 1024"
        )

    total_start = time.perf_counter()

    original_size = image.size

    image = prepare_image(
        image, task, max_output_side
    )

    rgb = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    height, width = rgb.shape[:2]

    model = get_model(task)

    # Task-specific preprocessing
    if task == "colorization":

        lab = rgb2lab(rgb)

        lightness = (
            lab[..., 0:1] / 100.0
        ).astype(np.float32)

        x = torch.from_numpy(
            lightness.transpose(2, 0, 1).copy()
        ).unsqueeze(0)

        x = pad_tensor(x, 32)

        preview = to_image(
            lab_to_rgb(
                lightness,
                np.zeros(
                    (height, width, 2),
                    dtype=np.float32
                )
            )
        )

    else:

        x = torch.from_numpy(
            rgb.transpose(2, 0, 1).copy()
        ).unsqueeze(0)

        if task != "super_resolution":

            x = pad_tensor(x, 8)

        preview = image

    # CPU inference
    start = time.perf_counter()

    prediction = model(x)

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    assert torch.isfinite(prediction).all()

    # Task-specific postprocessing
    if task == "super_resolution":

        assert prediction.shape[-2:] == (
            height * 4,
            width * 4
        )

    else:

        prediction = prediction[
            :, :, :height, :width
        ]

    prediction = (
        prediction[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    if task == "colorization":

        restored = lab_to_rgb(
            lightness, prediction
        )

    else:

        restored = np.clip(prediction, 0, 1)

    output = to_image(restored)

    return {
        "input_image": preview,
        "output_image": output,
        "task": task,
        "model": MODEL_NAMES[task],
        "original_size": original_size,
        "processed_input_size": preview.size,
        "output_size": output.size,
        "inference_ms": inference_ms,
        "total_ms": (
            time.perf_counter() - total_start
        ) * 1000,
        "device": "CPU"
    }
