import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from PIL import ImageOps, ImageEnhance
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pytesseract

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Misinformation Detector", layout="centered")

# BERT LIAR (3-class): False / Out of Context / True
LIAR_MODEL_PATH = "/Users/siddig/Desktop/Masters_Final/code/BERT:RoBERTa LIAR/bert_liar_data2_epoch2"

# RoBERTa FakeNewsNet (binary): Real / Fake
FNN_MODEL_PATH = "/Users/siddig/Desktop/Masters_Final/code/BERT:RoBERTa FakeNewsNet/roberta_binary_politi_goss"

LABELS_3CLASS = ["False", "Out of Context", "True"]
LABELS_BINARY = ["Real", "Fake"]

DEFAULT_MAX_LEN = 128

# uncertainty threshold
CONFIDENCE_THRESHOLD = 0.58


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# If pytesseract can't find tesseract on macOS, uncomment and adjust:
# pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"

# -----------------------------
# LOAD MODEL & TOKENIZER
# -----------------------------
@st.cache_resource

def load_model_and_tokenizer(model_path: str):
    tokenizer_ = AutoTokenizer.from_pretrained(model_path)
    model_ = AutoModelForSequenceClassification.from_pretrained(model_path)
    model_.to(device)
    model_.eval()
    return tokenizer_, model_


# Load BOTH models once (cached)
liar_tokenizer, liar_model = load_model_and_tokenizer(LIAR_MODEL_PATH)
fnn_tokenizer, fnn_model   = load_model_and_tokenizer(FNN_MODEL_PATH)


# -----------------------------
# SESSION STATE (HISTORY)
# -----------------------------
if "history" not in st.session_state:
    st.session_state["history"] = []  # list of dicts, newest first
if "ocr_text" not in st.session_state:
    st.session_state["ocr_text"] = ""
if "user_text" not in st.session_state:
    st.session_state["user_text"] = ""

# -----------------------------
# OCR: Text from Image extraction
# -----------------------------

def ocr_image_to_text(img: Image.Image) -> str:
    # 1) Upscale (helps a LOT)
    scale = 2
    img = img.resize((img.width * scale, img.height * scale))

    # 2) Grayscale
    img = ImageOps.grayscale(img)

    # 3) Increase contrast
    img = ImageEnhance.Contrast(img).enhance(2.5)

    # 4) Binarize (threshold)
    img = img.point(lambda x: 0 if x < 160 else 255, "1")

    # 5) OCR with better settings
    config = "--oem 3 --psm 6"  # psm 6 = assume a block of text
    text = pytesseract.image_to_string(img, config=config)

    # Cleanup
    text = " ".join(text.split())
    return text.strip()


# -----------------------------
# PREDICTION
# -----------------------------
def predict_text(text: str, mode: str, max_len: int, threshold: float):
    """
    mode: '3class' (LIAR) or 'binary' (FakeNewsNet)
    threshold: if max probability < threshold => Uncertain
    """

    # Select model/tokenizer + labels based on mode
    if mode == "3class":
        tokenizer_ = liar_tokenizer
        model_ = liar_model
        labels = LABELS_3CLASS
    else:
        tokenizer_ = fnn_tokenizer
        model_ = fnn_model
        labels = LABELS_BINARY

    inputs = tokenizer_(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_len
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model_(**inputs)
        probs_t = F.softmax(outputs.logits, dim=1)[0]  # (3,) or (2,)

    probs = probs_t.detach().cpu().numpy()
    max_prob = float(probs.max())
    pred_id = int(probs.argmax())

    # Uncertain fallback
    if max_prob < threshold:
        return {
            "label": "Uncertain (needs evidence)",
            "confidence": max_prob,
            "probs": probs,
            "labels": labels
        }

    # Output depends on mode
    if mode == "3class":
        # LIAR head (False / OOC / True)
        return {
            "label": labels[pred_id],
            "confidence": max_prob,
            "probs": probs,
            "labels": labels
        }
    else:
        # FakeNewsNet head (Real / Fake)
        return {
            "label": labels[pred_id],          # "Real" or "Fake"
            "confidence": max_prob,
            "probs": probs,
            "labels": labels
        }


# -----------------------------
# UI
# -----------------------------
st.title("Social Media Misinformation Detector")
st.write(
    "Enter a short post/claim, or upload an image containing text (OCR). "
    "The system predicts **False / Out of Context / True** (or Binary mode), "
    "and returns **Uncertain** when confidence is low."
)

with st.sidebar:
    st.header("Settings")

    mode = st.radio(
        "Classification mode",
        ("Out of Context", "Binary (Real / Fake)")
    )
    mode_key = "3class" if mode.startswith("Out of Context") else "binary"

    max_len = st.slider(
        "Max token length",
        min_value=64,
        max_value=256,
        value=DEFAULT_MAX_LEN,
        step=64
    )

    st.caption(
        f"Uncertainty fallback is enabled (fixed threshold = **{CONFIDENCE_THRESHOLD:.2f}**). "
        "Predictions below this confidence will show **Uncertain (needs evidence)**."
    )

    st.subheader("History")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Clear history", key="clear_history_btn"):
            st.session_state["history"] = []
    with col2:
        if st.button("Clear OCR", key="clear_ocr_btn"):
            st.session_state["ocr_text"] = ""


    history = st.session_state.get("history", [])
    if not history:
        st.caption("No predictions yet.")
    else:
        for i, item in enumerate(history, start=1):
            st.markdown(
                f"**{i}. {item['label']}** ({item['confidence']:.2f})  \n"
                f"Mode: `{item['mode']}`  \n"
                f"Text: {item['input'][:80]}{'...' if len(item['input']) > 80 else ''}"
            )
            st.divider()

if mode_key == "3class":
    st.markdown(
        """
        <div style="
            border: 2px solid #ff4b4b;
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 1rem;
        ">
            ⚠️ <strong>Experimental & Research-Only Feature</strong><br><br>
            The <em>Out-of-Context</em> model is experimental and has limited predictive accuracy.
            Predictions may be incorrect and should not be used for decision-making or fact-checking without independent verification.
        </div>
        """,
        unsafe_allow_html=True
    )


# Text input
text_input = st.text_area(
    "Enter text",
    value=st.session_state.get("user_text", ""),
    height=140,
    placeholder="Paste a tweet / caption / short claim here..."
)
st.session_state["user_text"] = text_input

# OCR input
st.markdown("### Or upload an image (OCR)")
img_file = st.file_uploader("Upload an image containing text (PNG/JPG)", type=["png", "jpg", "jpeg"])

if img_file is not None:
    img = Image.open(img_file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    if st.button("Extract text from image (OCR)", key="ocr_extract_btn"):
        with st.spinner("Running OCR..."):
            try:
                extracted_text = ocr_image_to_text(img)

                if extracted_text.strip():
                    st.session_state["ocr_text"] = extracted_text
                    st.success("OCR complete")
                else:
                    st.session_state["ocr_text"] = ""
                    st.warning("OCR ran, but no text was detected. Try a clearer image.")
            except Exception as e:
                st.session_state["ocr_text"] = ""
                st.error(f"OCR failed: {e}")


ocr_text = st.session_state.get("ocr_text", "")
if ocr_text:
    st.subheader("Extracted text (OCR)")
    st.code(ocr_text)

# Decide which text to analyze (prefer typed input; fallback to OCR)
final_text = text_input.strip()
if not final_text and ocr_text:
    final_text = ocr_text.strip()

st.markdown("---")

if st.button("Check Misinformation"):
    if not final_text:
        st.warning("Please enter text or upload an image and extract text.")
    else:
        result = predict_text(
            final_text,
            mode_key,
            max_len=max_len,
            threshold=CONFIDENCE_THRESHOLD
        )

        # Save to history (keep last 10)
        st.session_state["history"].insert(0, {
            "input": final_text,
            "mode": mode_key,
            "label": result["label"],
            "confidence": float(result["confidence"])
        })
        st.session_state["history"] = st.session_state["history"][:10]

        st.subheader("Prediction")

        label = result["label"]

        if label.startswith("Uncertain"):
            st.info(f"**{label}**")
            st.caption(
            "The model is not confident enough to make a reliable decision. "
            "Additional evidence or context may be required."
        )
        elif label == "True":
            st.success(f"**{label}**")

        else:
            st.error(f"**{label}**")

        st.write(f"Confidence: **{result['confidence']:.2f}**")

        # Always show probability bars (no toggle)
        probs = result.get("probs", None)
        labels = result.get("labels", None)

        if probs is not None and labels is not None:
            st.subheader("Class probability bars")
            prob_df = pd.DataFrame({
                "Class": labels,
                "Probability": probs.astype(float)
            })
            st.bar_chart(prob_df.set_index("Class"))

            st.subheader("Top classes")
            top2 = np.argsort(probs)[::-1][:min(2, len(probs))]
            for idx in top2:
                st.write(f"- **{labels[idx]}**: {probs[idx]:.2f}")


st.caption(
    "⚠️ This tool provides probabilistic predictions based on language patterns and training data. "
    "It does not perform real-time fact-checking against external sources."
)
