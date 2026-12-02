"""
BSD3513 Introduction to Artificial Intelligence - Lab Report 5 (Chapter 5: Computer Vision)
CPU-based image classification web app using PyTorch (ResNet18) and Streamlit.

Name       : Nur Shakila Shahira binti Shamsuri
Student ID : SD24039
Section    : 02G

Run locally:  streamlit run SD24039_Lab5.py
"""

# ---------------------------------------------------------------------------
# Step 1: Page configuration (title and layout). Must be the first Streamlit call.
# ---------------------------------------------------------------------------
import streamlit as st

st.set_page_config(
    page_title="ResNet18 Image Classifier",
    page_icon="🖼️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Step 2: Import the required libraries
# ---------------------------------------------------------------------------
import time

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

# ---------------------------------------------------------------------------
# Step 3: Force CPU-only execution
# ---------------------------------------------------------------------------
DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Step 4 + 5: Load pre-trained ResNet18, set eval mode, and get the
# preprocessing transforms that belong to those pre-trained weights.
# st.cache_resource makes sure the model is loaded only once per session.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ResNet18 pre-trained weights...")
def load_model():
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()  # disable dropout / use running stats in batch-norm
    preprocess = weights.transforms()  # resize 256 -> center crop 224 -> tensor -> normalise
    class_names = weights.meta["categories"]  # the 1000 ImageNet class names
    return model, preprocess, class_names


model, preprocess, class_names = load_model()


# ---------------------------------------------------------------------------
# Helper: inference (Step 7 and Step 8)
# ---------------------------------------------------------------------------
def classify(image: Image.Image, top_k: int = 5):
    """Return (top-k dataframe, input tensor, inference time in seconds)."""
    input_tensor = preprocess(image)              # shape: [3, 224, 224]
    batch = input_tensor.unsqueeze(0).to(DEVICE)  # shape: [1, 3, 224, 224]

    start = time.perf_counter()
    with torch.no_grad():                         # no gradient computation needed
        logits = model(batch)                     # raw scores, shape: [1, 1000]
        probs = F.softmax(logits, dim=1)[0]       # probabilities that sum to 1
    elapsed = time.perf_counter() - start

    top_probs, top_idx = torch.topk(probs, top_k)
    df = pd.DataFrame(
        {
            "Rank": range(1, top_k + 1),
            "Class": [class_names[i] for i in top_idx.tolist()],
            "Probability": top_probs.tolist(),
        }
    )
    df["Probability (%)"] = (df["Probability"] * 100).round(2)
    return df, input_tensor, elapsed


# ---------------------------------------------------------------------------
# Step 6: User interface
# ---------------------------------------------------------------------------
st.title("🖼️ Image Classification with ResNet18 (CPU)")
st.caption(
    "BSD3513 Lab Report 5 - Computer Vision | Nur Shakila Shahira binti Shamsuri (SD24039) | Section 02G"
)

with st.sidebar:
    st.header("About this app")
    st.write(
        "Upload a JPG or PNG image. A ResNet18 network pre-trained on ImageNet "
        "(1000 classes) predicts what the image contains. Everything runs on the CPU."
    )
    st.markdown(
        "- **Model:** ResNet18 (18 layers, about 11.7M parameters)\n"
        "- **Weights:** ImageNet-1K (V1)\n"
        "- **Device:** CPU only\n"
        "- **Output:** Top-5 classes via softmax"
    )
    top_k = st.slider("Number of top predictions", 1, 10, 5)

uploaded = st.file_uploader("Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Please upload an image to start the classification.")
else:
    image = Image.open(uploaded).convert("RGB")  # force 3 channels (handles PNG with alpha / grayscale)

    left, right = st.columns([1, 1.3])

    with left:
        st.subheader("Uploaded image")
        st.image(image, use_container_width=True)
        st.write(f"Original size: **{image.width} x {image.height}** pixels, mode **RGB**")

    with st.spinner("Running inference on CPU..."):
        results, input_tensor, elapsed = classify(image, top_k=top_k)

    with right:
        st.subheader(f"Top-{top_k} predictions")
        best = results.iloc[0]
        st.success(f"Top-1 prediction: **{best['Class']}** ({best['Probability (%)']:.2f}%)")

        st.dataframe(
            results[["Rank", "Class", "Probability (%)"]],
            hide_index=True,
            use_container_width=True,
        )

        # Step 9: bar chart of the prediction probabilities
        st.bar_chart(results.set_index("Class")["Probability (%)"])

    # Process path: shows what happened to the image from upload to prediction
    with st.expander("Process path and model details", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Input tensor shape", str(tuple(input_tensor.shape)))
        c2.metric("Inference time (CPU)", f"{elapsed * 1000:.0f} ms")
        c3.metric("Top-1 confidence", f"{best['Probability (%)']:.1f}%")

        conf = best["Probability"]
        if conf >= 0.80:
            level = "High confidence - the model is very sure about this class."
        elif conf >= 0.50:
            level = "Moderate confidence - the model leans towards this class but alternatives exist."
        else:
            level = "Low confidence - the probability is spread over several classes (ambiguous image)."
        st.write(f"**Confidence level:** {level}")

        st.markdown(
            "**Process path:**\n"
            "1. Upload image (JPG/PNG) and convert to RGB\n"
            "2. Resize to 256 px, center-crop to 224 x 224\n"
            "3. Convert to tensor (values 0-1) and normalise with ImageNet mean/std\n"
            "4. Add batch dimension -> `[1, 3, 224, 224]`\n"
            "5. Forward pass through ResNet18 (convolution, batch-norm, ReLU, residual blocks, global average pooling, fully connected layer) with `torch.no_grad()`\n"
            "6. 1000 raw scores (logits) -> softmax -> probabilities\n"
            "7. Select the top-k classes and display them in a table and bar chart"
        )

st.divider()
st.caption("Model: torchvision ResNet18 | Framework: PyTorch + Streamlit | Runs on CPU")