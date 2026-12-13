import numpy as np

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


def calculate_image_metrics(target, prediction):

    target = np.asarray(
        target, dtype=np.float32
    )

    prediction = np.asarray(
        prediction, dtype=np.float32
    )

    # Validate dimensions
    if target.shape != prediction.shape:

        raise ValueError(
            "Target and prediction shapes must match"
        )

    if target.ndim != 3 or target.shape[2] != 3:

        raise ValueError(
            "Expected RGB images in HWC format"
        )

    # Validate pixel values
    if not np.isfinite(target).all():

        raise ValueError("Invalid target values")

    if not np.isfinite(prediction).all():

        raise ValueError("Invalid prediction values")

    target = np.clip(target, 0.0, 1.0)

    prediction = np.clip(prediction, 0.0, 1.0)

    # Mean absolute error
    mae = float(
        np.mean(np.abs(target - prediction))
    )

    # Mean squared error
    mse = float(
        np.mean((target - prediction) ** 2)
    )

    # Root mean squared error
    rmse = float(np.sqrt(mse))

    # Peak signal-to-noise ratio
    if mse == 0:

        psnr = float("inf")

    else:

        psnr = float(
            peak_signal_noise_ratio(
                target,
                prediction,
                data_range=1.0
            )
        )

    # Structural similarity
    ssim = float(
        structural_similarity(
            target,
            prediction,
            channel_axis=2,
            data_range=1.0
        )
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "PSNR": psnr,
        "SSIM": ssim
    }