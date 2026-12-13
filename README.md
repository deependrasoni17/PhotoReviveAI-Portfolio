# PhotoReviveAI

### Intelligent Image Restoration & Enhancement Studio

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-Deep_Learning-0D9488)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?logo=streamlit&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-CPU_Only-success)

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://deep-photo-reviveai.streamlit.app/)

## Overview

PhotoReviveAI is an end-to-end deep learning and
computer vision system designed to restore and enhance
degraded photographs.

The project implements four image restoration tasks
through ten deep learning model experiments, covering
dataset preparation, exploratory data analysis,
synthetic degradation, model training, experimental
comparison, CPU benchmarking and public deployment.

The application performs inference entirely on CPUs,
without requiring a GPU during deployment.

<p align="center">
  <img src="assets/screenshots/dashboard.png" width="95%">
</p>

## Project Highlights

| Component | Details |
|---|---|
| Dataset | 10,000 Open Images photographs |
| Training split | 8,000 images |
| Validation split | 1,000 images |
| Test split | 1,000 images |
| Restoration tasks | 4 |
| Deep learning experiments | 10 |
| Selected deployment models | 4 |
| Evaluation metrics | PSNR, SSIM, MAE, MSE, RMSE |
| Training hardware | NVIDIA RTX 5000 Ada |
| Deployment | CPU-only inference |

## Restoration Tasks

| Task | Description | Selected Architecture |
|---|---|---|
| Colorization | Predict plausible colors for grayscale images | ResNet18 U-Net |
| Denoising | Remove unwanted image noise | Residual U-Net |
| Deblurring | Recover details from blurred photographs | Residual U-Net |
| Super-resolution | Increase spatial resolution by 4x per dimension | ESPCN |

## Live Application

The interactive application supports:

- Built-in demonstration images
- Custom image uploads
- Four independent restoration pipelines
- Before-and-after image comparison
- Configurable processing resolution
- Inference and processing latency measurements
- Downloadable restored images
- Model performance dashboard

**Live Demo:** https://deep-photo-reviveai.streamlit.app/

## System Architecture

```mermaid
flowchart TD
    A["Open Images - 10,000 images"] --> B["Dataset Preparation"]
    B --> C["Integrity Checks and EDA"]

    C --> D["Training - 8,000"]
    C --> E["Validation - 1,000"]
    C --> F["Held-out Test - 1,000"]

    D --> G["Training Degradation Pipeline"]
    G --> H1["Colorization"]
    G --> H2["Denoising"]
    G --> H3["Deblurring"]
    G --> H4["Super-resolution"]

    H1 --> I["10 Deep Learning Experiments"]
    H2 --> I
    H3 --> I
    H4 --> I

    I --> J["Validation and CPU Benchmarking"]
    E --> J

    J --> K["Select Four Deployment Models"]
    K --> L["Independent Test Evaluation"]
    F --> L

    K --> M["Private Model Weights"]
    M --> N["CPU Inference Engine"]
    N --> O["Streamlit Application"]

    P["User Image or Demo Image"] --> O
    O --> Q["Restored Image and Download"]

    classDef data fill:#e2e8f0,stroke:#64748b,color:#0f172a
    classDef process fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef model fill:#ccfbf1,stroke:#0d9488,color:#0f172a
    classDef deploy fill:#0f172a,stroke:#0d9488,color:#ffffff

    class A,D,E,F,P data
    class B,C,G,J,L process
    class H1,H2,H3,H4,I,K,M model
    class N,O,Q deploy
```

## Dataset Preparation and EDA

The dataset was constructed using photographs from
the Open Images dataset.

### Data Quality and Preprocessing

- Image integrity and decoding verification
- Exact duplicate detection using SHA-256 hashing
- Near-duplicate detection using perceptual hashing
- Independent training, validation and test splits
- RGB image preprocessing
- Random cropping and horizontal flipping
- Deterministic evaluation transformations

Near-grayscale training samples were excluded from
the colorization training subset.

### Dataset Analysis

<p align="center">
  <img src="results/figures/dataset_distributions.png" width="95%">
</p>

<p align="center">
  <img src="results/figures/dataset_image_dimensions.png" width="90%">
</p>

## Synthetic Degradation Pipeline

| Task | Input Generation | Learning Target |
|---|---|---|
| Colorization | RGB to CIELAB conversion | Chrominance channels a and b |
| Denoising | Gaussian and salt-and-pepper noise | Clean RGB image |
| Deblurring | Gaussian and motion blur | Sharp RGB image |
| Super-resolution | Bicubic downsampling | High-resolution image |

Training degradations were generated dynamically,
while evaluation used controlled and reproducible
degradation procedures.

## Model Experiments

### Colorization

- E1: Convolutional Autoencoder
- E2: U-Net
- E3: Conditional GAN with PatchGAN discriminator
- E4: ResNet18-based U-Net with transfer learning

### Denoising

- D1: DnCNN with residual noise prediction
- D2: Residual U-Net

### Deblurring

- B1: Residual CNN with dilated convolutions
- B2: Residual U-Net

### Super-resolution

- S1: SRCNN with bicubic residual learning
- S2: ESPCN with sub-pixel convolution and PixelShuffle

The ten model experiments were compared against
task-specific traditional image processing baselines.

The GAN experiment additionally evaluated two
checkpoint selection strategies.

## Training Methodology

- GPU-accelerated model training
- Mini-batch optimization using Adam
- Learning rate scheduling
- Automatic mixed precision for supported training runs
- Validation-based checkpoint selection
- Residual learning and skip connections
- Transfer learning and staged fine-tuning
- L1 and MSE reconstruction objectives
- Adversarial and reconstruction losses for GAN training

Training budgets differed across experiments,
including early stopping and extended training runs.

### Training and Validation Curves

<p align="center">
  <img src="results/figures/training_curves.png" width="100%">
</p>

## Model Evaluation

The models were evaluated using:

- **PSNR:** Pixel-level reconstruction fidelity
- **SSIM:** Structural similarity
- **MAE:** Mean absolute reconstruction error
- **MSE:** Mean squared reconstruction error
- **RMSE:** Root mean squared reconstruction error
- **AB-MAE:** Chrominance prediction error for colorization

### Validation PSNR Comparison

<p align="center">
  <img src="results/figures/validation_psnr.png" width="100%">
</p>

### Validation SSIM Comparison

<p align="center">
  <img src="results/figures/validation_ssim.png" width="100%">
</p>

## Held-Out Test Results

The selected models were evaluated on 1,000 held-out
test images per restoration task.

| Task | Selected Model | MAE | RMSE | PSNR (dB) | SSIM |
|---|---|---:|---:|---:|---:|
| Colorization | ResNet18 U-Net | 0.0647 | 0.0905 | 22.76 | 0.9099 |
| Denoising | Residual U-Net | 0.0173 | 0.0243 | 34.06 | 0.8879 |
| Deblurring | Residual U-Net | 0.0222 | 0.0358 | 30.80 | 0.8660 |
| Super-resolution | ESPCN | 0.0278 | 0.0484 | 28.10 | 0.8032 |

Metrics represent averages of per-image results
under controlled evaluation conditions.

### Improvement over Reference Baselines

| Task | Reference Baseline | Baseline PSNR | Model PSNR | Improvement |
|---|---|---:|---:|---:|
| Colorization | Grayscale | 22.29 | 22.76 | +0.47 dB |
| Denoising | Noisy input | 19.21 | 34.06 | +14.85 dB |
| Deblurring | Blurred input | 27.40 | 30.80 | +3.41 dB |
| Super-resolution | Bicubic | 27.30 | 28.10 | +0.80 dB |

Additional comparisons against Gaussian filtering,
median filtering, unsharp masking and bilinear
interpolation are included in the evaluation results.

<p align="center">
  <img src="results/figures/heldout_test_performance.png" width="100%">
</p>

Full results:
[Held-out Test Metrics](results/metrics/final_test_comparison.csv)

## CPU Inference Benchmark

Models were benchmarked using FP32 inference,
two CPU threads and batch size one on the
development server.

### Selected Model Efficiency

| Task | Architecture | Parameters | Model State | Mean Latency |
|---|---|---:|---:|---:|
| Colorization | ResNet18 U-Net | 14.33M | 54.69 MiB | 692.49 ms |
| Denoising | Residual U-Net | 1.95M | 7.43 MiB | 1,435.13 ms |
| Deblurring | Residual U-Net | 1.95M | 7.43 MiB | 1,399.72 ms |
| Super-resolution | ESPCN | 37,200 | 0.142 MiB | 40.82 ms |

Latency values correspond to 512 x 512 output
resolution and represent model-only inference.

These are development-server measurements, not
guaranteed latency figures for the hosted application.

<p align="center">
  <img src="results/figures/cpu_latency_comparison.png" width="95%">
</p>

### Model Size vs Reconstruction Quality

<p align="center">
  <img src="results/figures/model_size_tradeoff.png" width="100%">
</p>

ESPCN achieved approximately 10x faster CPU inference
than SRCNN at 512 x 512 output resolution, while
achieving higher validation PSNR.

Full benchmark:
[CPU Benchmark Results](results/metrics/cpu_inference_benchmark.csv)

## Application Results

### Image Colorization

<p align="center">
  <img src="assets/screenshots/colorization_portrait.png" width="95%">
</p>

<details>
<summary>Additional colorization example</summary>

![Colorization Example](assets/screenshots/colorization_city.png)

</details>

### Image Denoising

<p align="center">
  <img src="assets/screenshots/denoising.png" width="95%">
</p>

### Image Deblurring

<p align="center">
  <img src="assets/screenshots/deblurring.png" width="95%">
</p>

### 4x Super-resolution

<p align="center">
  <img src="assets/screenshots/super_resolution.png" width="95%">
</p>

<details>
<summary>Model Performance Dashboard</summary>

![Model Performance](assets/screenshots/model_performance.png)

</details>

<details>
<summary>Application Upload Interface</summary>

![Upload Interface](assets/screenshots/upload_interface.png)

</details>

<details>
<summary>About Project</summary>

![About Project](assets/screenshots/about_project.png)

</details>

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Torchvision |
| Image Processing | OpenCV, Pillow, Scikit-image |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib |
| GPU Training | CUDA, NVIDIA RTX 5000 Ada |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## Repository Structure

```text
PhotoReviveAI-Portfolio/
|
|-- app/
|   |-- demo_images/
|   |-- model_weights/
|   |   `-- manifest.json
|   |-- requirements.txt
|   `-- streamlit_app.py
|
|-- assets/
|   `-- screenshots/
|
|-- configs/
|   `-- deployment_models.json
|
|-- src/
|   |-- data/
|   |-- models/
|   |-- training/
|   |-- evaluation/
|   |-- inference/
|   `-- utils/
|
|-- scripts/
|   `-- generate_portfolio_figures.py
|
|-- results/
|   |-- figures/
|   `-- metrics/
|
|-- .streamlit/
|-- .gitignore
|-- requirements.txt
|-- requirements-deploy.txt
`-- README.md
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/deependrasoni17/PhotoReviveAI-Portfolio.git
cd PhotoReviveAI-Portfolio
```

### Create a Python Environment

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install CPU Inference Dependencies

```bash
python -m pip install -r app/requirements.txt
```

For training and evaluation, refer to the development
requirements and corresponding scripts in `src/`.

### Reproduce Performance Visualizations

With Pandas and Matplotlib installed:

```bash
python scripts/generate_portfolio_figures.py
```

### Run the Application Locally

Compatible trained model weights must first be placed
inside `app/model_weights/`.

```bash
python -m streamlit run app/streamlit_app.py
```

The public portfolio does not include pretrained
weights, so local restoration requires separately
obtained or newly trained compatible model weights.

## Model Availability

This repository contains model architectures,
data preprocessing pipelines, training code,
evaluation scripts and experimental results.

Trained model weights are privately maintained
in the deployment repository.

The public application provides access to
model inference without distributing model weights.

## Limitations

- Colorization predicts plausible colors rather than
  recovering guaranteed original colors.
- Models were trained using synthetic degradations.
- Severe real-world blur and noise may not be
  completely recoverable.
- Super-resolution cannot guarantee recovery of
  lost fine details.
- CPU processing limits may resize large images.
- Cloud latency depends on available resources.
- Independent restoration tasks do not constitute
  a jointly trained restoration pipeline.

## Future Improvements

- Real-world degradation datasets
- Blind image restoration
- Transformer-based restoration architectures
- Perceptual loss and improved texture reconstruction
- Model quantization and ONNX optimization
- Tiled inference for high-resolution photographs
- Unified multi-task restoration models

## Acknowledgements

- Open Images Dataset
- PyTorch and Torchvision
- Scikit-image sample images
- NASA astronaut photograph

Built-in demonstration image credits:
[Demo Image Credits](app/demo_images/CREDITS.md)

## Developer

**Deependra Soni**

M.Sc.–M.Tech Dual Degree  
Mathematics and Data & Computational Science  
Indian Institute of Technology Jodhpur

[GitHub](https://github.com/deependrasoni17)
|
[Live Application](https://deep-photo-reviveai.streamlit.app/)

---

PhotoReviveAI — Deep Learning for Intelligent Image Restoration.
