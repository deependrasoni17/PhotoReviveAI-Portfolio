# PhotoReviveAI

### Intelligent Image Restoration & Enhancement Studio

An end-to-end deep learning and computer vision project
for intelligent image restoration and enhancement.

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://deep-photo-reviveai.streamlit.app/)

## Key Features

- Automatic image colorization
- Image denoising
- Image deblurring
- 4x image super-resolution
- CPU-only model inference
- Interactive image restoration application

## Dataset

- Source: Open Images
- Total images: 10,000
- Training images: 8,000
- Validation images: 1,000
- Test images: 1,000

Dataset integrity, duplicate detection and independent
evaluation splits were incorporated into the pipeline.

## Model Architectures

| Task | Architectures Evaluated |
|---|---|
| Colorization | Autoencoder, U-Net, Conditional GAN, ResNet18 U-Net |
| Denoising | DnCNN, Residual U-Net |
| Deblurring | Residual CNN, Residual U-Net |
| Super-Resolution | SRCNN, ESPCN |

## Held-Out Test Performance

| Task | Selected Model | PSNR (dB) | SSIM |
|---|---|---:|---:|
| Colorization | ResNet18 U-Net | 22.76 | 0.9099 |
| Denoising | Residual U-Net | 34.06 | 0.8879 |
| Deblurring | Residual U-Net | 30.80 | 0.8660 |
| Super-Resolution | ESPCN | 28.10 | 0.8032 |

Results are based on held-out test images under
controlled evaluation conditions. Real-world
restoration performance may vary.

## Technologies

Python, PyTorch, Torchvision, OpenCV, NumPy,
Pandas, Scikit-image, Matplotlib, Pillow,
Streamlit and GitHub.

## Model Availability

Model architectures, training pipelines, evaluation
code and experimental results are provided.

Pretrained model weights are privately maintained
and are not distributed with this repository.

Local inference requires compatible trained weights.
The live application provides public access to inference.

## Developer

Deependra Soni

IIT Jodhpur
