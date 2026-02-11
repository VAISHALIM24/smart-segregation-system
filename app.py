import streamlit as st
import streamlit.components.v1 as components
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image
import cv2
import time

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Smart Waste Classification System",
    page_icon="♻️",
    layout="wide"
)

# ===================== LOAD MODEL =====================
model = load_model("waste_classification_model.h5")
classes = {0: "Organic Waste", 1: "Inorganic Waste"}

# ===================== CSS =====================
st.markdown("""
<style>
body {
    background-color: #0f2f24;
    font-family: 'Segoe UI', sans-serif;
}

/* FULL WIDTH FIX */
.block-container {
    max-width: 100% !important;
    padding-left: 4rem !important;
    padding-right: 4rem !important;
}

/* HERO */
.hero {
    background: linear-gradient(rgba(15,47,36,0.85), rgba(15,47,36,0.85)),
                url("https://images.unsplash.com/photo-1501004318641-b39e6451bec6");
    background-size: cover;
    background-position: center;
    padding: 80px 40px;
    border-radius: 20px;
    color: white;
    margin-bottom: 40px;
}

/* AI DEMO */
.ai-demo-container {
    background: linear-gradient(135deg, #0b3d2e, #4A6E63);
    border-radius: 24px;
    padding: 50px;
    margin-bottom: 50px;
    color: white;
}

/* ===== RADIO GLASS CARD ===== */
div[data-testid="stRadio"] {
    width: 100% !important;
    max-width: 40000px !important;
    margin: 0 auto !important;
    padding: 45px;
    background: rgba(255,255,255,0.18);
    backdrop-filter: blur(18px);
    border-radius: 28px;
    box-shadow: 0 30px 80px rgba(0,0,0,0.45);
}

/* Layout */
div[data-testid="stRadio"] > div {
    display: flex !important;
    gap: 40px;
    justify-content: center;
}

/* Card */
div[data-testid="stRadio"] label {
    flex: 1;
    min-height: 230px;
    border-radius: 22px;
    background: rgba(15,47,36,0.9);

    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;

    font-size: 22px;
    font-weight: 700;
    color: white;

    box-shadow: inset 0 0 0 2000px rgba(15,47,36,0.85);
    transition: all 0.3s ease;
}

/* Small circular Unsplash image */
div[data-testid="stRadio"] label::before {
    content: "";
    width: 90px;
    height: 90px;
    border-radius: 50%;
    background-size: cover;
    background-position: center;
    margin-bottom: 16px;
    box-shadow: 0 12px 25px rgba(0,0,0,0.35);
}

/* Upload image – recycle / nature */
div[data-testid="stRadio"] label:nth-child(1)::before {
    background-image: url("https://media.istockphoto.com/id/2237033552/photo/ecosystem-restoration-environment-day-concept-3d-tree-background.jpg?s=1024x1024&w=is&k=20&c=cKy_gtFq9CS9sGyOvkQW3Mrw-S22-9mbXmuWBIvq_8M=");
}

/* Camera image – clean environment */
div[data-testid="stRadio"] label:nth-child(2)::before {
    background-image: url("https://plus.unsplash.com/premium_photo-1681426381981-e1579bf7110d?q=80&w=2080&auto=format&fit=crop&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D");
}

/* Hover */
div[data-testid="stRadio"] label:hover {
    transform: translateY(-6px);
}

/* Active */
div[data-testid="stRadio"] input:checked + div {
    box-shadow: inset 0 0 0 2000px rgba(46,204,113,0.65);
    border: 3px solid #2ecc71;
}

/* RESULT */
.result {
    font-size: 20px;
    font-weight: 600;
    margin: 10px 0;
}

.green { background: #27ae60; color: white; padding: 20px; border-radius: 15px; }
.blue { background: #2980b9; color: white; padding: 20px; border-radius: 15px; }

</style>
""", unsafe_allow_html=True)

# ===================== HERO =====================
st.markdown("""
<div class="hero">
    <h1>Waste Less, Live More</h1>
    <p>AI-powered smart waste classification system for a greener future.</p>
</div>
""", unsafe_allow_html=True)

# ===================== AI DEMO =====================
st.markdown("""
<div class="ai-demo-container">
    <h2>AI Waste Classification Demo</h2>
    <p>Select input mode and upload or capture a waste image</p>
</div>
""", unsafe_allow_html=True)

# ===================== CENTERED RADIO =====================
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    input_mode = st.radio(
        "",
        ["📤 Upload Image", "📸 Camera Capture"],
        horizontal=True
    )

image = None

if "Upload" in input_mode:
    uploaded = st.file_uploader("Upload waste image", type=["jpg","jpeg","png"])
    if uploaded:
        image = Image.open(uploaded)
        st.image(image, use_column_width=True)
else:
    cam = st.camera_input("Capture waste image")
    if cam:
        image = Image.open(cam)
        st.image(image, use_column_width=True)

def preprocess_image(image):
    image = image.resize((150,150))
    arr = img_to_array(image) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(image):
    start = time.time()
    pred = model.predict(preprocess_image(image))
    end = time.time()
    idx = np.argmax(pred)
    return classes[idx], np.max(pred), (end-start)*1000

def draw_box(image, label, conf):
    img = np.array(image)
    h,w,_ = img.shape
    cv2.rectangle(img,(int(w*0.1),int(h*0.1)),(int(w*0.9),int(h*0.9)),(0,255,0),3)
    cv2.putText(img,f"{label} ({conf:.2f})",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    return Image.fromarray(img)

if image is not None:
    if st.button("🔍 Classify Waste"):
        label, conf, t = predict(image)
        st.image(draw_box(image,label,conf), use_column_width=True)

        bin_class = "green" if label=="Organic Waste" else "blue"
        bin_name = "Green Bin" if label=="Organic Waste" else "Blue Bin"

        st.markdown(f"<div class='result'>🗑️ Waste Type: {label}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='result'>📊 Confidence: {conf*100:.2f}%</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='{bin_class}'>🚮 {bin_name}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='result'>⏱️ Inference Time: {t:.2f} ms</div>", unsafe_allow_html=True)
