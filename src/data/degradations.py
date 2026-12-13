import cv2
import numpy as np

from skimage.color import rgb2lab, lab2rgb


# ==================================================
# 1. Gaussian noise
# ==================================================

def gaussian_noise(image, sigma=25, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    sigma_normalized = sigma / 255.0

    noise = rng.normal(
        loc=0.0,
        scale=sigma_normalized,
        size=image.shape
    ).astype(np.float32)

    noisy_image = image + noise

    return np.clip(
        noisy_image, 0.0, 1.0
    ).astype(np.float32)


# ==================================================
# 2. Salt-and-pepper noise
# ==================================================

def salt_pepper_noise(image, amount=0.05, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    if not 0 <= amount <= 1:
        raise ValueError("amount must be between 0 and 1")

    noisy_image = image.copy()

    random_map = rng.random(image.shape[:2])

    pepper_mask = random_map < amount / 2

    salt_mask = random_map >= 1 - amount / 2

    noisy_image[pepper_mask] = 0.0
    noisy_image[salt_mask] = 1.0

    return noisy_image.astype(np.float32)


# ==================================================
# 3. Gaussian blur
# ==================================================

def gaussian_blur(image, sigma=2.0):

    if sigma <= 0:
        raise ValueError("sigma must be positive")

    blurred = cv2.GaussianBlur(
        image,
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101
    )

    return np.clip(
        blurred, 0.0, 1.0
    ).astype(np.float32)


# ==================================================
# 4. Motion blur
# ==================================================

def motion_blur(image, kernel_size=15, angle=45):

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            "kernel_size must be odd and at least 3"
        )

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    center = (kernel_size - 1) / 2

    theta = np.deg2rad(angle)

    dx = center * np.cos(theta)
    dy = center * np.sin(theta)

    start = (
        round(center - dx),
        round(center - dy)
    )

    end = (
        round(center + dx),
        round(center + dy)
    )

    cv2.line(
        kernel,
        start,
        end,
        color=1.0,
        thickness=1
    )

    kernel /= kernel.sum()

    blurred = cv2.filter2D(
        image,
        ddepth=-1,
        kernel=kernel,
        borderType=cv2.BORDER_REFLECT_101
    )

    return np.clip(
        blurred, 0.0, 1.0
    ).astype(np.float32)


# ==================================================
# 5. LAB colorization pair
# ==================================================

def create_colorization_pair(image):

    lab = rgb2lab(image).astype(np.float32)

    # Normalize lightness to [0, 1]
    L = lab[:, :, 0:1] / 100.0

    # Scale chromatic channels
    ab = lab[:, :, 1:3] / 128.0

    return L, ab


# ==================================================
# 6. Reconstruct RGB from normalized LAB
# ==================================================

def reconstruct_rgb(L, ab):

    L_original = L * 100.0

    ab_original = ab * 128.0

    lab = np.concatenate(
        [L_original, ab_original],
        axis=2
    )

    rgb = lab2rgb(lab)

    return np.clip(
        rgb, 0.0, 1.0
    ).astype(np.float32)


# ==================================================
# 7. Super-resolution pair
# ==================================================

def create_sr_pair(image, scale=4):

    if scale not in (2, 4):
        raise ValueError("scale must be 2 or 4")

    height, width = image.shape[:2]

    # Make dimensions divisible by scale
    height = height - height % scale
    width = width - width % scale

    if height == 0 or width == 0:
        raise ValueError("Image is too small")

    high_resolution = image[:height, :width].copy()

    low_resolution = cv2.resize(
        high_resolution,
        (width // scale, height // scale),
        interpolation=cv2.INTER_CUBIC
    )

    low_resolution = np.clip(
        low_resolution, 0.0, 1.0
    ).astype(np.float32)

    return low_resolution, high_resolution


# ==================================================
# 8. Bicubic upsampling baseline
# ==================================================

def bicubic_upsample(image, scale=4):

    height, width = image.shape[:2]

    upsampled = cv2.resize(
        image,
        (width * scale, height * scale),
        interpolation=cv2.INTER_CUBIC
    )

    return np.clip(
        upsampled, 0.0, 1.0
    ).astype(np.float32)