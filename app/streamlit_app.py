import hashlib
import logging
import sys

from io import BytesIO
from pathlib import Path
from threading import Lock

import streamlit as st
import torch

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.inference.engine import restore_image


st.set_page_config(
    page_title="PhotoReviveAI",
    page_icon="📸",
    layout="wide"
)


@st.cache_resource
def configure_runtime():

    torch.set_num_threads(2)

    return Lock()


inference_lock = configure_runtime()


TASKS = {
    "Colorization": {
        "key": "colorization",
        "model": "ResNet18 U-Net",
        "description": "Add plausible colors to grayscale photographs.",
        "psnr": 22.758767,
        "ssim": 0.909865
    },
    "Denoising": {
        "key": "denoising",
        "model": "Residual U-Net",
        "description": "Reduce image noise while preserving important details.",
        "psnr": 34.064150,
        "ssim": 0.887929
    },
    "Deblurring": {
        "key": "deblurring",
        "model": "Residual U-Net",
        "description": "Reduce blur and recover sharper image structures.",
        "psnr": 30.804431,
        "ssim": 0.865986
    },
    "4x Super-resolution": {
        "key": "super_resolution",
        "model": "ESPCN",
        "description": "Increase image dimensions using learned sub-pixel convolution.",
        "psnr": 28.102706,
        "ssim": 0.803232
    }
}


def format_size(size):

    return f"{size[0]} × {size[1]}"


def load_uploaded_image(data):

    if len(data) > 10 * 1024**2:

        raise ValueError("Image must be smaller than 10 MB.")

    with Image.open(BytesIO(data)) as image:

        if image.format not in {"JPEG", "PNG"}:

            raise ValueError("Unsupported image format.")

        if image.width * image.height > 20_000_000:

            raise ValueError("Image exceeds the 20 megapixel limit.")

        image.load()

        return ImageOps.exif_transpose(image).copy()


def image_to_bytes(image):

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


# =====================================================
# HEADER
# =====================================================


st.html("""
<div style="
    background:linear-gradient(120deg,#0f172a,#134e4a);
    padding:32px;
    border-radius:18px;
    color:white;
    margin-bottom:25px;
">
    <div style="color:#5eead4;font-size:13px;letter-spacing:2px;">
        DEEP LEARNING | COMPUTER VISION
    </div>

    <div style="font-size:42px;font-weight:800;margin:10px 0;">
        PhotoReviveAI
    </div>

    <div style="color:#cbd5e1;font-size:18px;">
        Intelligent Image Restoration & Enhancement Studio
    </div>

    <hr style="border-color:#64748b;">

    <div style="
        display:grid;
        grid-template-columns:repeat(4,1fr);
        gap:12px;
        text-align:center;
    ">
        <div><h2 style="color:white;">10K</h2>Dataset Images</div>
        <div><h2 style="color:white;">10</h2>Trained Models</div>
        <div><h2 style="color:white;">4</h2>Restoration Tasks</div>
        <div><h2 style="color:white;">CPU</h2>Inference Engine</div>
    </div>
</div>
""")

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("Restoration Studio")

    task_label = st.radio(
        "Select a restoration task",
        list(TASKS.keys())
    )

    selected = TASKS[task_label]

    task = selected["key"]

    st.info(selected["description"])

    if task == "super_resolution":

        max_output_side = st.selectbox(
            "Maximum output dimension",
            [512, 1024],
            index=1
        )

        st.caption(
            "Large input images are resized before 4x upscaling."
        )

    else:

        max_output_side = st.selectbox(
            "Maximum output dimension",
            [256, 512],
            index=1
        )

    st.divider()

    st.subheader("Selected model")

    st.write(selected["model"])

    st.caption("Held-out test performance")

    c1, c2 = st.columns(2)

    c1.metric(
        "PSNR",
        f"{selected['psnr']:.2f} dB"
    )

    c2.metric(
        "SSIM",
        f"{selected['ssim']:.3f}"
    )

    st.caption(
        "Dataset-level metrics, not scores for your uploaded image."
    )

    st.divider()

    st.success("CPU inference enabled")

    st.caption("Developed by Deependra Soni")


# =====================================================
# MAIN TABS
# =====================================================

restore_tab, performance_tab, about_tab = st.tabs(
    [
        "Image Restoration",
        "Model Performance",
        "About Project"
    ]
)


# =====================================================
# RESTORATION TAB
# =====================================================

with restore_tab:

    st.subheader(task_label)

    st.write(selected["description"])

    image_source = st.radio(
        "Choose image source",
        ["Try a demo image", "Upload your own image"],
        horizontal=True
    )

    image = None
    signature = None
    data = None

    if image_source == "Try a demo image":

        demo_path = (
            ROOT / "app" / "demo_images" /
            f"{task}.png"
        )

        if demo_path.exists():

            data = demo_path.read_bytes()

            st.caption(
                "Built-in demonstration image with "
                "controlled synthetic degradation."
            )

        else:
            st.error("Demo image not found.")

    else:

        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            help="Maximum 10 MB and 20 megapixels."
        )

        if uploaded is not None:
            data = uploaded.getvalue()

    if data is not None:

        try:

            image = load_uploaded_image(data)

            signature = (
                hashlib.sha256(data).hexdigest(),
                task,
                max_output_side
            )

            st.caption(
                f"Source image: {format_size(image.size)} pixels"
            )

        except Exception as exc:

            st.error(f"Unable to open image: {exc}")

    if st.session_state.get("result_signature") != signature:

        st.session_state.pop("restoration_result", None)
        st.session_state.pop("result_signature", None)

    if image is None:

        st.info("Choose a demo image or upload your own photograph.")

    else:

        if st.button(
            "Restore Image",
            type="primary",
            width="stretch"
        ):

            st.session_state.pop(
                "restoration_result", None
            )

            try:

                with st.spinner("Restoring your image..."):

                    with inference_lock:

                        result = restore_image(
                            image,
                            task,
                            max_output_side=max_output_side
                        )

                st.session_state["restoration_result"] = result

                st.session_state["result_signature"] = signature

            except Exception:

                logging.exception("Restoration failed")

                st.error(
                    "Image restoration failed. "
                    "Try a smaller image."
                )

        result = st.session_state.get(
            "restoration_result"
        )

        if result is None:

            preview = image.copy()

            preview.thumbnail((512, 512))

            st.image(
                preview,
                caption="Source image",
                width="content"
            )

        else:

            st.success("Restoration completed successfully.")

            before, after = st.columns(2)

            with before:

                st.markdown("#### Before Restoration")

                st.image(
                    result["input_image"],
                    width="stretch"
                )

                st.caption(
                    format_size(
                        result["processed_input_size"]
                    ) + " pixels"
                )

            with after:

                st.markdown("#### After Restoration")

                st.image(
                    result["output_image"],
                    width="stretch"
                )

                st.caption(
                    format_size(
                        result["output_size"]
                    ) + " pixels"
                )

            if (
                result["original_size"]
                != result["processed_input_size"]
            ):

                st.info(
                    "The source image was resized to meet "
                    "the selected CPU processing limit."
                )

            st.divider()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Inference",
                f"{result['inference_ms']:.1f} ms"
            )

            c2.metric(
                "Total processing",
                f"{result['total_ms']:.1f} ms"
            )

            c3.metric(
                "Output resolution",
                format_size(result["output_size"])
            )

            c4.metric("Device", result["device"])

            st.caption(
                f"Architecture: {result['model']}"
            )

            st.download_button(
                label="Download Restored Image",
                data=image_to_bytes(
                    result["output_image"]
                ),
                file_name=f"PhotoReviveAI_{task}.png",
                mime="image/png",
                type="primary",
                width="stretch"
            )

            if task == "colorization":

                st.caption(
                    "Predicted colors are plausible estimates "
                    "and may differ from the original colors."
                )


# =====================================================
# PERFORMANCE TAB
# =====================================================

with performance_tab:

    st.subheader("Held-out Test Dataset Results")

    st.caption(
        "1,000 unseen test images evaluated per task."
    )

    st.table([
        {
            "Task": label,
            "Architecture": config["model"],
            "PSNR (dB)": round(config["psnr"], 4),
            "SSIM": round(config["ssim"], 6)
        }
        for label, config in TASKS.items()
    ])

    st.subheader("CPU Inference Benchmark")

    st.caption(
        "Mean model-only latency at 512 × 512 output resolution."
    )

    st.table([
        {
            "Task": "Colorization",
            "Latency (ms)": 692.49
        },
        {
            "Task": "Denoising",
            "Latency (ms)": 1435.13
        },
        {
            "Task": "Deblurring",
            "Latency (ms)": 1399.72
        },
        {
            "Task": "Super-resolution",
            "Latency (ms)": 40.82
        }
    ])

    st.caption(
        "Measured on the development server using "
        "two CPU threads and FP32 precision. "
        "Actual application latency may differ."
    )

    st.info(
        "Test metrics were obtained using controlled synthetic "
        "degradations. Real-world restoration quality may vary."
    )


# =====================================================
# ABOUT TAB
# =====================================================

with about_tab:

    st.subheader("About PhotoReviveAI")

    st.write(
        "PhotoReviveAI is an end-to-end deep learning system "
        "for image restoration and enhancement."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset images", "10,000")
    c2.metric("Models trained", "10")
    c3.metric("Restoration tasks", "4")
    c4.metric("Deployment models", "4")

    st.markdown("""
    ### Experimental Pipeline

    - Dataset collection and preprocessing
    - Synthetic image degradation
    - Deep learning architecture development
    - GPU-based model training
    - Validation and model comparison
    - CPU inference benchmarking
    - Held-out test evaluation
    - Lightweight model export
    - Interactive CPU-based application

    ### Technologies

    Python, PyTorch, TorchVision, OpenCV, NumPy,
    scikit-image, Pillow and Streamlit.
    """)

    st.markdown("### Developer")

    st.write("Deependra Soni | IIT Jodhpur")


st.divider()

st.caption(
    "PhotoReviveAI — Intelligent Image Restoration "
    "& Enhancement Studio"
)
