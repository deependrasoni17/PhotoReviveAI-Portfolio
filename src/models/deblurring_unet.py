from src.models.denoising_unet import DenoisingUNet


class DeblurringUNet(DenoisingUNet):
    """
    Residual U-Net for image deblurring.

    Reuses the denoising architecture with
    independently trained weights.
    """
    pass
