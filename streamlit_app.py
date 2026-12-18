"""Lightweight fallback for users with the original Streamlit launch command."""

import json
import numpy as np
from PIL import Image
import streamlit as st

from skinlesion.analysis import checked_analysis, decode, MAX_BYTES
from skinlesion.config import ROOT
from skinlesion.gradcam import _colorize

st.set_page_config(page_title="DermaLens", layout="wide")
st.title("DermaLens · Dermoscopy viewer")
st.info(
    "Educational use only. Do not use this model for diagnosis or treatment decisions."
)
st.write(
    "Run the React and FastAPI app for the full library, model lab, quiz and PDF reports."
)
assets = ROOT / "web/public"
lab = json.loads((assets / "lab.json").read_text())
mode = st.radio("Input", ["Gallery", "Local upload"], horizontal=True)
m = st.selectbox(
    "MobileNetV2 checkpoint",
    [0, 1],
    format_func=lambda x: ["Fine-tuned", "Frozen baseline"][x],
)
try:
    if mode == "Gallery":
        cid = st.selectbox("Example", [c["id"] for c in lab["cases"]])
        im = decode((assets / "cases" / f"{cid}.jpg").read_bytes())
        out = json.loads((assets / "cases" / f"{cid}.json").read_text())[m]
        st.caption(
            f"{cid} · MILK study team via ISIC · CC BY-NC · Grad-CAM overlay added"
        )
    else:
        st.write(
            "Use only permitted, de-identified dermoscopy. No phone photos. The app processes uploads in memory. Suitability checks can miss unsupported images."
        )
        file = st.file_uploader(
            "JPEG or PNG · 8 MiB maximum", type=["jpg", "jpeg", "png"]
        )
        if not file or not st.checkbox(
            "I confirm this is a de-identified dermoscopic image."
        ):
            st.stop()
        if file.size > MAX_BYTES:
            raise ValueError("Choose an image under 8 MiB.")
        im = decode(file.getvalue())
        out = checked_analysis(im, m)
except (OSError, RuntimeError, ValueError) as error:
    st.error(
        str(error)
        if isinstance(error, ValueError)
        else "Model or sample unavailable. Verify the installed artifacts."
    )
    st.stop()
positive = out["score"] >= out["threshold"]
st.subheader(
    f"{'Positive' if positive else 'Negative'} group · score {out['score']:.4f} · cutoff {out['threshold']}"
)
st.write(
    "Uncalibrated score. The experimental positive group combines melanoma, basal cell carcinoma and AKIEC. Both false positives and false negatives occur."
)
if out.get("unstable"):
    st.warning("Decision changed under a horizontal flip.")
opacity = st.slider("Overlay opacity", 0, 100, 55) / 100
cam = Image.fromarray(np.asarray(out["maps"][int(positive)], dtype=np.float32)).resize(
    im.size, Image.Resampling.BILINEAR
)
overlay = Image.blend(
    im, Image.fromarray((_colorize(np.asarray(cam)) * 255).astype("uint8")), opacity
)
left, right = st.columns(2)
left.image(im, caption="Original")
right.image(overlay, caption="Model attribution, not tissue localization")
