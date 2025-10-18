import streamlit as st
import torch
import torch.nn as nn
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import models, transforms, datasets
from torchvision.models import ResNet34_Weights
from torchcam.methods import SmoothGradCAMpp
from PIL import Image
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from skimage.feature import hog, local_binary_pattern
from skimage import color
import matplotlib

# ─── Constants ────────────────────────────────────────────────────────────────
CLASSES   = ["glioma", "meningioma", "notumor", "pituitary"]
MEAN      = [0.2326623350, 0.2326614708, 0.2326712310]
STD       = [0.2030916810, 0.2030913085, 0.2031048685314171]
BASE_DIR  = Path(__file__).resolve().parent.parent

# HOG & LBP params
PIXELS_PER_CELL = (8,8)
CELLS_PER_BLOCK = (1,1)
LBP_P = 8
LBP_R = 1

# ─── Helpers ──────────────────────────────────────────────────────────────────
def preprocess_dl(img: Image.Image) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Lambda(lambda x: x.convert("RGB")),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return tf(img).unsqueeze(0)

def extract_features_single(img: Image.Image) -> np.ndarray:
    """
    Resize to 128x128, compute raw HOG+LBP (no PCA/scaler)
    so it matches your trained SVM's 2314-feature input.
    """
    im = img.convert("RGB").resize((128,128))
    arr = np.array(im)/255.0               # [128,128,3]
    gray = color.rgb2gray(arr)             # [128,128]
    hog_feat = hog(
        gray,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        feature_vector=True
    )
    lbp = local_binary_pattern(
        (gray*255).astype(np.uint8),
        P=LBP_P,
        R=LBP_R,
        method="uniform"
    )
    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, LBP_P+3),
        range=(0, LBP_P+2)
    )
    lbp_hist = lbp_hist.astype(float) / (lbp_hist.sum()+1e-7)
    return np.concatenate([hog_feat, lbp_hist])  # length=16*16*9 + (LBP_P+2)=2314

# ─── Load DL models ───────────────────────────────────────────────────────────
@st.cache_resource
def load_resnet():
    ckpt   = BASE_DIR/"notebooks"/"checkpoints"/"final_resnet34"/"best_resnet34_final.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m      = models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    nf     = m.fc.in_features
    m.fc   = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, len(CLASSES)))
    for n,p in m.named_parameters():
        p.requires_grad = n.startswith(("layer3","layer4","fc"))
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval().to(device), device

@st.cache_resource
def load_densenet():
    ckpt   = BASE_DIR/"notebooks"/"checkpoints"/"final_densenet"/"best_densenet121.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m      = models.densenet121(weights=None)
    nf     = m.classifier.in_features
    m.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(nf, len(CLASSES)))
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval().to(device), device

@st.cache_resource
def load_efficientnet():
    ckpt   = BASE_DIR/"notebooks"/"checkpoints"/"final_efficientnet"/"efficientnet_b0_best.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m      = models.efficientnet_b0(weights=None)
    nf     = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, len(CLASSES)))
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval().to(device), device

# ─── App UI ──────────────────────────────────────────────────────────────────
st.title("🧠 Brain MRI Classifier")
choice = st.sidebar.radio(
    "Choose model",
    ["ResNet-34", "DenseNet-121", "EfficientNet-B0", "SVM Baseline"]
)

uploaded = st.file_uploader("Upload an MRI scan", type=["jpg","jpeg","png"])
if not uploaded:
    st.info("Please upload an MRI scan to continue.")
    st.stop()

img = Image.open(uploaded)
st.image(img, caption="Input scan", use_container_width=True)

# ─── SVM Baseline branch ──────────────────────────────────────────────────────
if choice == "SVM Baseline":
    svc    = joblib.load(BASE_DIR/"models"/"svm_best.joblib")
    y_test = np.load(BASE_DIR/"models"/"y_test.npy")
    proba  = np.load(BASE_DIR/"models"/"proba_svm.npy")
    y_pred = proba.argmax(axis=1)

    # Top-3 on this scan
    feat    = extract_features_single(img).reshape(1, -1)
    proba1  = svc.predict_proba(feat)[0]
    top3_1  = proba1.argsort()[::-1][:3]

    st.subheader("🏅 Top-3 SVM Predictions (this scan)")
    for i in top3_1:
        st.write(f"**{CLASSES[i]}** — {proba1[i]*100:.1f}%")

    # Overall test-set metrics
    st.subheader("🔢 SVM Baseline — Test-set Metrics")
    rpt = classification_report(
        y_test, y_pred, target_names=CLASSES,
        output_dict=True, zero_division=0
    )
    df  = pd.DataFrame(rpt).T
    st.dataframe(df.style.format({
        "precision":"{:.3f}",
        "recall":"{:.3f}",
        "f1-score":"{:.3f}",
        "support":"{:.0f}"
    }))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5,5))
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("SVM Confusion Matrix")
    st.pyplot(fig)

# ─── CNN branches ─────────────────────────────────────────────────────────────
else:
    if choice == "ResNet-34":
        model, device = load_resnet()
        cam_ex = SmoothGradCAMpp(model, target_layer="layer4")
    elif choice == "DenseNet-121":
        model, device = load_densenet()
        cam_ex = SmoothGradCAMpp(model, target_layer=model.features.denseblock4)
    else:
        model, device = load_efficientnet()
        cam_ex = SmoothGradCAMpp(model, target_layer=model.features[-1])

    inp    = preprocess_dl(img).to(device)
    logits = model(inp)
    probs  = torch.softmax(logits, dim=1)[0].cpu().detach().numpy()

    topk = probs.argsort()[::-1][:3]
    st.subheader(f"🏅 Top-3 Predictions ({choice})")
    for i in topk:
        st.write(f"**{CLASSES[i]}** — {probs[i]*100:.1f}%")

    cam_map  = cam_ex(int(topk[0]), logits)[0].cpu().squeeze(0).numpy()
    cam_norm = (cam_map - cam_map.min())/(cam_map.max()-cam_map.min()+1e-8)

    cmap     = matplotlib.colormaps["jet"]
    heat     = cmap(cam_norm)[:,:,:3]
    heat_img = Image.fromarray((heat*255).astype(np.uint8)).resize((224,224), Image.BILINEAR)
    base_img = img.convert("RGB").resize((224,224))
    overlay  = Image.blend(base_img, heat_img, alpha=0.5)

    st.subheader(f"🔍 Grad-CAM: {CLASSES[topk[0]]}")
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Original Image", use_container_width=True)
    with col2:
        st.image(overlay, caption="Grad-CAM Heatmap", use_container_width=True)

# to run this app:
# streamlit run src/app.py --server.fileWatcherType none