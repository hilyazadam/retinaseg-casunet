import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os
import io
from PIL import Image

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_icon="👁️",
    page_title="RetinaVesselSegmentation - CAS-UNet with CFCA",
    layout="wide",
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""

<link href="https://fonts.googleapis.com/css2?family=Nunito:wght@300;400;600;700&display=swap" rel="stylesheet">

<style>
body {
    font-family: 'Nunito', sans-serif;
}

#MainMenu, footer, header { visibility: hidden; }

/* Remove sidebar resize handle */
[data-testid="stSidebarResizeHandle"] {
    display: none !important;
    pointer-events: none !important;
}

button[kind="header"] {
    display: none !important;
}
            
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 960px;
}

/* Sidebar fixed, not resizable */
[data-testid="stSidebar"] {
    background: #F2F5F2;
    border-right: 1px solid #D8E4D8;
    min-width: 210px !important;
    max-width: 210px !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.4rem 0.9rem;
}
button[kind="header"] {
    display: none !important;
}

.nav-label {
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #5A7A5A;
    margin: 0 0 0.4rem 0.2rem;
}

/* Nav buttons */
.stButton > button {
    width: 100%;
    text-align: left !important;
    display: flex;
    justify-content: flex-start;

    background: transparent;
    border: none;
    border-radius: 8px;

    padding: 0.55rem 0.75rem;
    font-family: 'Nunito', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #1A1A1A;
    
    cursor: pointer;
    transition: background 0.15s;
    margin-bottom: 3px;
}
.stButton > button:hover {
    background: #DFF0DF !important;
    color: #0F2E0F !important;
    border: none !important;
}
.stButton > button:focus {
    box-shadow: none !important;
    border: none !important;
    outline: none !important;
}

/* Active nav highlight */
.nav-active .stButton > button {
    background: #C6E5C6 !important;
    color: #0F2E0F !important;
    font-weight: 600 !important;
}

/* Page titles */
.page-title {
    font-size: 2rem;
    font-weight: 700;
    color: #111111;
    margin-bottom: 0.3rem;
    line-height: 1.2;
}
.green { color: #1B5E1B; }
.page-subtitle {
    font-size: 0.97rem;
    color: #333333;
    margin-bottom: 1.8rem;
    line-height: 1.65;
}

/* Cards */
.info-card {
    background: #FFFFFF;
    border: 1px solid #E0EAE0;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.9rem;
}
.metric-card {
    background: #F5FAF5;
    border: 1px solid #D4E8D4;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    text-align: center;
}
.metric-val {
    font-size: 1.5rem;
    font-weight: 700;
    color: #1B5E1B;
    font-family: 'Nunito', sans-serif;
}
.metric-lbl {
    font-size: 0.74rem;
    color: #4A7A4A;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 2px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    border: 2px dashed #B8D4B8;
    border-radius: 14px;
    padding: 7rem;
    background: #F8FBF8;
}
[data-testid="stFileUploader"]:hover {
    border-color: #4A8C4A;
    background: #F0F7F0;
}

/* Hide ALL deprecation/warning alerts */
div[data-testid="stAlert"] { display: none !important; }
.stAlert { display: none !important; }

/* Green segmentasi button */
.seg-btn-wrap .stButton > button {
    background: #1B5E20 !important;
    color: #FFFFFF !important;
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    padding: 0.72rem 2rem !important;
    border-radius: 50px !important;
    border: none !important;
    box-shadow: 0 3px 12px rgba(27,94,32,0.35);
    transition: all 0.2s;
}
.seg-btn-wrap .stButton > button:hover {
    background: #145214 !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(27,94,32,0.45) !important;
}

/* Download button */
.dl-btn-wrap .stDownloadButton > button {
    background: #1565C0 !important;
    color: white !important;
    border-radius: 50px !important;
    font-weight: 600 !important;
    border: none !important;
}

/* Inference status */
.infer-box {
    background: #E8F5E9;
    border: 1.5px solid #4CAF50;
    border-radius: 10px;
    padding: 0.85rem 1.2rem;
    margin: 0.6rem 0;
    font-size: 0.95rem;
    color: #1B5E1B;
    font-weight: 600;
}
.infer-box-done {
    background: #E3F2FD;
    border: 1.5px solid #1565C0;
    border-radius: 10px;
    padding: 0.85rem 1.2rem;
    margin: 0.6rem 0;
    font-size: 0.95rem;
    color: #0D47A1;
    font-weight: 600;
}

/* Progress bar green */
.stProgress > div > div {
    background: #1B5E20 !important;
}

/* Divider */
.soft-divider {
    height: 1px;
    background: linear-gradient(
        to right, transparent, #C0DCC0, transparent);
    margin: 1.3rem 0;
}

/* Badge */
.badge {
    display: inline-block;
    background: #E8F5E9;
    color: #1B5E1B;
    border: 1px solid #C8E6C9;
    border-radius: 20px;
    padding: 3px 11px;
    font-size: 0.76rem;
    font-weight: 600;
}

/* Step cards — no hyperlink style */
.step-card {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    background: #FFFFFF;
    border: 1px solid #E0EAE0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.65rem;
}
.step-num {
    min-width: 33px;
    height: 33px;
    border-radius: 50%;
    background: #1B5E20;
    color: white;
    font-weight: 700;
    font-size: 0.9rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-content h4 {
    margin: 0 0 3px 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: #111111;
    text-decoration: none !important;
}
.step-content p {
    margin: 0;
    font-size: 0.86rem;
    color: #333333;
    line-height: 1.55;
}
/* Explicitly kill any hyperlinks inside steps */
.step-content a, .step-card a {
    color: inherit !important;
    text-decoration: none !important;
    pointer-events: none !important;
    cursor: default !important;
}

.img-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #2D6A2D;
    text-align: center;
    margin-top: 0.35rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.legend-row {
    display: flex;
    gap: 1.5rem;
    justify-content: center;
    margin-top: 0.5rem;
}
.legend-item {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.83rem;
    color: #222222;
}
.legend-dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    flex-shrink: 0;
}
.info-card {
    transition: all 0.2s ease;
}
.info-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.06);
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #F2F5F2; }
::-webkit-scrollbar-thumb {
    background: #B0CBB0; border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL DEFINITION
# (nama layer disesuaikan dengan checkpoint)
# ==========================================

class CrossFusionChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels*4,
                      channels//reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels//reduction,
                      channels, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg = self.avg_pool(x).view(b, c)
        mx  = self.max_pool(x).view(b, c)
        aw  = self.sigmoid(avg)
        mw  = self.sigmoid(mx)
        cat = torch.cat([mx*aw, avg*mw,
                         mx*mw, avg*aw], 1)
        return x * self.sigmoid(
            self.fc(cat)).view(b, c, 1, 1)


class DCConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch,
                 att="cfca", drop=0.1, red=16):
        super().__init__()
        self.conv1     = nn.Conv2d(
            in_ch, out_ch, 3, padding=1)
        self.bn1       = nn.BatchNorm2d(out_ch)
        self.relu1     = nn.ReLU(inplace=True)
        self.drop1     = nn.Dropout2d(drop)
        self.conv2     = nn.Conv2d(
            out_ch, out_ch, 3, padding=1)
        self.bn2       = nn.BatchNorm2d(out_ch)
        self.relu2     = nn.ReLU(inplace=True)
        self.drop2     = nn.Dropout2d(drop)
        self.attention = CrossFusionChannelAttention(
            out_ch, red)

    def forward(self, x):
        x = self.drop1(
            self.relu1(self.bn1(self.conv1(x))))
        x = self.drop2(
            self.relu2(self.bn2(self.conv2(x))))
        return self.attention(x)


class AdditiveAttentionGate(nn.Module):
    def __init__(self, Fg, Fl, Fi):
        super().__init__()
        self.W_g  = nn.Sequential(
            nn.Conv2d(Fg, Fi, 1),
            nn.BatchNorm2d(Fi))
        self.W_x  = nn.Sequential(
            nn.Conv2d(Fl, Fi, 1),
            nn.BatchNorm2d(Fi))
        self.psi  = nn.Sequential(
            nn.Conv2d(Fi, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return self.relu(
            x * self.psi(
                self.relu(self.W_g(g) + self.W_x(x))
            ) + g)


class SoftPool2d(nn.Module):
    def __init__(self, ks=2, st=2):
        super().__init__()
        self.ks = ks; self.st = st

    def forward(self, x):
        ex = torch.exp(x)
        return (F.avg_pool2d(x*ex, self.ks, self.st) /
                (F.avg_pool2d(ex,  self.ks, self.st)+1e-8))


class CASUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, att="cfca"):
        super().__init__()
        self.enc1       = DCConvBlock(in_ch, 64,  att)
        self.p1         = SoftPool2d()
        self.enc2       = DCConvBlock(64,  128, att)
        self.p2         = SoftPool2d()
        self.enc3       = DCConvBlock(128, 256, att)
        self.p3         = SoftPool2d()
        self.bottleneck = DCConvBlock(256, 512, att)
        self.up3  = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.ag3  = AdditiveAttentionGate(256, 256, 128)
        self.dec3 = DCConvBlock(256, 256, att)
        self.up2  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.ag2  = AdditiveAttentionGate(128, 128,  64)
        self.dec2 = DCConvBlock(128, 128, att)
        self.up1  = nn.ConvTranspose2d(128,  64, 2, stride=2)
        self.ag1  = AdditiveAttentionGate( 64,  64,  32)
        self.dec1 = DCConvBlock( 64,  64, att)
        self.out  = nn.Conv2d(64, out_ch, 1)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        e1 = self.enc1(x);  p1 = self.p1(e1)
        e2 = self.enc2(p1); p2 = self.p2(e2)
        e3 = self.enc3(p2); p3 = self.p3(e3)
        b  = self.bottleneck(p3)
        d3 = self.dec3(self.ag3(self.up3(b),  e3))
        d2 = self.dec2(self.ag2(self.up2(d3), e2))
        d1 = self.dec1(self.ag1(self.up1(d2), e1))
        return self.sig(self.out(d1))


# ==========================================
# CONFIG & MODEL LOADER
# ==========================================

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
MODEL_PATH  = os.path.join(BASE_DIR, "best_model.pth")

@st.cache_resource(show_spinner=False)
def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {
        "attention_type": "cfca", "best_epoch": 20,
        "test_metrics": {
            "accuracy": 0.9669, "sensitivity": 0.8050,
            "specificity": 0.9812, "f1_score": 0.7942,
            "iou": 0.6718},
        "model_config": {
            "in_channels": 1, "out_channels": 1,
            "patch_size": 48, "stride": 10,
            "target_size": [584, 565],
            "gamma": 0.8, "clip_limit": 2.0}
    }

@st.cache_resource(show_spinner=False)
def load_model():
    cfg = load_config()
    att = cfg.get("attention_type", "cfca")
    model = CASUNet(1, 1, att)
    if os.path.exists(MODEL_PATH):
        try:
            ckpt = torch.load(MODEL_PATH,
                              map_location="cpu")
            model.load_state_dict(
                ckpt["model_state_dict"])
            model.eval()
            return model, cfg, True
        except Exception as e:
            return model, cfg, False
    model.eval()
    return model, cfg, False


# ==========================================
# PREPROCESSING & INFERENCE
# ==========================================

def preprocess_image(img_array,
                     target_h=584, target_w=565,
                     clip_limit=2.0, gamma=0.8):
    if len(img_array.shape) == 3:
        img = cv2.resize(img_array,
                         (target_w, target_h),
                         interpolation=cv2.INTER_AREA)
        gray = (0.2989*img[:,:,0].astype(np.float32) +
                0.5870*img[:,:,1].astype(np.float32) +
                0.1140*img[:,:,2].astype(np.float32))
    else:
        gray = cv2.resize(
            img_array.astype(np.float32),
            (target_w, target_h))
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=(8,8))
    norm      = gray / 255.0
    clahe_img = clahe.apply(
        (norm*255).astype(np.uint8))
    return np.power(
        clahe_img.astype(np.float32)/255.0, gamma)


def sliding_window(model, image,
                   patch_size=48, stride=10):
    model.eval()
    h, w   = image.shape
    output = np.zeros((h, w), dtype=np.float32)
    wmap   = np.zeros((h, w), dtype=np.float32)

    ys    = list(range(0, h-patch_size+1, stride))
    xs    = list(range(0, w-patch_size+1, stride))
    total = len(ys) * len(xs)
    done  = 0

    status_ph = st.empty()
    prog_ph   = st.empty()

    with torch.no_grad():
        for y in ys:
            for x in xs:
                t = torch.from_numpy(
                    image[y:y+patch_size,
                          x:x+patch_size])\
                    .unsqueeze(0).unsqueeze(0).float()
                pred = model(t).squeeze().numpy()
                output[y:y+patch_size,
                       x:x+patch_size] += pred
                wmap  [y:y+patch_size,
                       x:x+patch_size] += 1
                done += 1
                if done % 80 == 0 or done == total:
                    pct = done / total
                    status_ph.markdown(
                        f'<div class="infer-box">'
                        f'🔬 &nbsp; Menjalankan Inferensi'
                        f' &nbsp;—&nbsp; Patch '
                        f'{done:,} / {total:,} &nbsp; '
                        f'({pct*100:.1f}%)'
                        f'</div>',
                        unsafe_allow_html=True)
                    prog_ph.progress(
                        pct,
                        text="Memproses area retina...")

    status_ph.markdown(
        '<div class="infer-box-done">'
        '✅ &nbsp; Inferensi selesai! '
        'Menyiapkan hasil...'
        '</div>',
        unsafe_allow_html=True)

    import time; time.sleep(0.5)
    status_ph.empty(); prog_ph.empty()

    return output / (wmap + 1e-8)


def make_overlay(gray, pred_bin):
    mn, mx = gray.min(), gray.max()
    g_n = (gray - mn) / (mx - mn + 1e-8)
    rgb = np.stack([g_n]*3, axis=-1).copy()
    rgb[pred_bin == 1] = [0.0, 0.82, 0.35]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# ==========================================
# SESSION STATE
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "Beranda"
if "result" not in st.session_state:
    st.session_state.result = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;
                margin-bottom:1.4rem;
                margin-top: 50px;
                padding-bottom:1rem;
                border-bottom:1px solid #CCE0CC;">
        <div style="font-weight:700; font-size:1.08rem;
                    color:#111111;">
            Retina Vessel
            Segmentation
        </div>
        <div style="font-size:0.9rem; color:#5A7A5A;
                    font-family:'Nunito',sans-serif;
                    margin-top:2px;">
            CAS-UNet · CFCA
        </div>
    </div>
    <div class="nav-label">Menu Utama</div>
    """, unsafe_allow_html=True)

    pages = [
        ("Beranda",    "🏠"),
        ("Segmentasi", "🔬"),
        ("Petunjuk",   "📋"),
    ]
    
    for page, icon in pages:
        is_active = st.session_state.page == page
        if is_active:
            st.markdown(
                '<div class="nav-active">',
                unsafe_allow_html=True)
        if st.button(f"{icon}  {page}",
                     key=f"nav_{page}",
                     use_container_width=True):
            st.session_state.page = page
            st.session_state.result = None
            st.rerun()
        if is_active:
            st.markdown("</div>",
                        unsafe_allow_html=True)


# ==========================================
# PAGE: BERANDA
# ==========================================

if st.session_state.page == "Beranda":
    cfg = load_config()
    m   = cfg.get("test_metrics", {})

    st.markdown("""
    <div class="page-title">
        <span class="green">Segmentasi Pembuluh Darah Retina</span>
    </div>
    <div class="page-subtitle">
        Selamat datang di sistem segmentasi pembuluh darah
        retina sebagai sistem bantu diagnosis perubahan
        struktur morfologi pada pembuluh darah retina
        menggunakan model <b>CAS-UNet</b>.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "🧠", "Deep Learning",
         "Model CAS-UNet dengan Cross-Fusion Channel "
         "Attention untuk segmentasi akurat pembuluh "
         "darah retina pada citra fundus."),
        (c2, "⚡", "Real-time Inferensi",
         "Proses segmentasi otomatis dengan sliding "
         "window untuk hasil prediksi konsisten "
         "pada seluruh area citra."),
        (c3, "📊", "Evaluasi Terukur",
         "Diuji pada dataset DRIVE & CHASE_DB1 "
         "dengan metrik Accuracy, Sensitivity, "
         "Specificity, F1-Score, dan IoU."),
    ]:
        with col:
            st.markdown(f"""
            <div class="info-card">
                <div style="font-size:1.45rem;
                            margin-bottom:0.45rem;">
                    {icon}</div>
                <div style="font-weight:700;
                            font-size:0.95rem;
                            color:#111111;
                            margin-bottom:5px;">
                    {title}</div>
                <div style="font-size:0.85rem;
                            color:#333333;
                            line-height:1.6;">
                    {desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="soft-divider"></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="font-weight:700; font-size:1.03rem;
                color:#111111; margin-bottom:0.9rem;">
        Performa Model pada Dataset Uji
    </div>
    """, unsafe_allow_html=True)

    metrics_list = [
        ("Accuracy",    m.get("accuracy",    0.9669)),
        ("Sensitivity", m.get("sensitivity", 0.8050)),
        ("Specificity", m.get("specificity", 0.9812)),
        ("F1-Score",    m.get("f1_score",    0.7942)),
        ("IoU",         m.get("iou",         0.6718)),
    ]
    for col, (lbl, val) in zip(st.columns(5),
                                metrics_list):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">
                    {val*100:.2f}%</div>
                <div class="metric-lbl">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="soft-divider"></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="font-weight:700; font-size:1.03rem;
                color:#111111; margin-bottom:0.8rem;">
        Dataset yang Digunakan
    </div>
    """, unsafe_allow_html=True)

    for col, title, badge, desc in [
        (st.columns(2)[0],
         "DRIVE Dataset", "20 Train · 20 Test",
         "Digital Retinal Images for Vessel Extraction. "
         "Citra fundus berwarna resolusi 565×584 piksel "
         "dari 40 subjek."),
        (st.columns(2)[1] if False else None, "", "", ""),
    ]:
        pass

    dc1, dc2 = st.columns(2)
    for col, title, badge, desc in [
        (dc1, "DRIVE Dataset", "20 Train · 20 Test",
         "Digital Retinal Images for Vessel Extraction. "
         "Citra fundus berwarna resolusi 565×584 piksel "
         "dari 40 subjek."),
        (dc2, "CHASE_DB1 Dataset", "20 Train · 8 Test",
         "Child Heart and Health Study in England. "
         "Citra fundus dari 14 anak sekolah, "
         "setiap mata kiri dan kanan."),
    ]:
        with col:
            st.markdown(f"""
            <div class="info-card">
                <div style="display:flex;
                            justify-content:space-between;
                            align-items:center;
                            margin-bottom:0.45rem;">
                    <span style="font-weight:700;
                                 color:#111111;">
                        {title}</span>
                    <span class="badge">{badge}</span>
                </div>
                <div style="font-size:0.86rem;
                            color:#333333;
                            line-height:1.6;">
                    {desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div style="margin-top:1.1rem;"></div>',
        unsafe_allow_html=True)
    bc1, bc2, bc3 = st.columns([1,1,1])
    with bc2:
        st.markdown('<div class="seg-btn-wrap">',
                    unsafe_allow_html=True)
        if st.button("🔬  Mulai Segmentasi",
                     use_container_width=True):
            st.session_state.page = "Segmentasi"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# PAGE: SEGMENTASI
# ==========================================

elif st.session_state.page == "Segmentasi":
    model, cfg, model_loaded = load_model()
    mc     = cfg.get("model_config", {})
    th     = mc.get("target_size",  [584, 565])
    ps     = mc.get("patch_size",   48)
    st_val = mc.get("stride",       10)
    gamma  = mc.get("gamma",        0.8)
    clip   = mc.get("clip_limit",   2.0)

    # --- UPLOAD ---
    if st.session_state.result is None:
        st.markdown("""
        <div class="page-title">
            <span class="green">Upload Citra Fundus Retina!</span>
        </div>
        <div class="page-subtitle">
            Silakan mengunggah citra fundus retina
            yang ingin Anda segmentasi.
        </div>
        """, unsafe_allow_html=True)

        if not model_loaded:
            st.error(
                "⚠️ File best_model.pth tidak ditemukan. "
                "Letakkan file model di folder yang sama "
                "dengan app.py.")

        uploaded = st.file_uploader(
            "Upload File",
            type=["jpg","jpeg","png",
                  "tif","tiff","bmp"],
            label_visibility="visible")

        if uploaded:
            file_bytes = np.frombuffer(
                uploaded.read(), dtype=np.uint8)
            img_bgr = cv2.imdecode(
                file_bytes, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(
                img_bgr, cv2.COLOR_BGR2RGB)

            st.markdown("""
            <div style="font-weight:700;
                        font-size:0.97rem;
                        color:#111111;
                        margin:1.1rem 0 0.5rem;">
                Preview
            </div>
            """, unsafe_allow_html=True)

            pc1, pc2, pc3 = st.columns([1,2,1])
            with pc2:
                # width= menggantikan
                # use_column_width (tidak deprecated)
                st.image(img_rgb,
                         width=380,
                         caption=uploaded.name)

            st.markdown(
                '<div style="margin:0.9rem 0;"></div>',
                unsafe_allow_html=True)

            sc1, sc2, sc3 = st.columns([1,1,1])
            with sc2:
                st.markdown(
                    '<div class="seg-btn-wrap">',
                    unsafe_allow_html=True)
                run = st.button(
                    "🔬  Segmentasi Citra",
                    use_container_width=True)
                st.markdown("</div>",
                            unsafe_allow_html=True)

            if run:
                with st.spinner(
                        "Preprocessing citra..."):
                    img_p = preprocess_image(
                        img_rgb,
                        target_h   = th[0],
                        target_w   = th[1],
                        clip_limit = clip,
                        gamma      = gamma)

                raw = sliding_window(
                    model, img_p,
                    patch_size = ps,
                    stride     = st_val)

                pred_bin = (raw > 0.5).astype(
                    np.float32)
                overlay  = make_overlay(img_p, pred_bin)

                st.session_state.result = {
                    "original"    : img_rgb,
                    "preprocessed": img_p,
                    "pred_bin"    : pred_bin,
                    "overlay"     : overlay,
                    "filename"    : uploaded.name,
                }
                st.rerun()

    # --- HASIL ---
    else:
        res      = st.session_state.result
        pred_bin = res["pred_bin"]
        img_p    = res["preprocessed"]
        overlay  = res["overlay"]
        vessel_px  = int(pred_bin.sum())
        total_px   = pred_bin.size
        vessel_pct = vessel_px / total_px * 100

        st.markdown("""
        <div class="page-title">
            <span class="green">Hasil Segmentasi Pembuluh Darah Retina!</span>
        </div>
        <div class="page-subtitle">
            Segmentasi selesai. Berikut hasil prediksi
            model CAS-UNet pada citra yang diunggah.
        </div>
        """, unsafe_allow_html=True)

        for col, lbl, val in zip(
            st.columns(4),
            ["Piksel Vessel","Total Piksel",
             "Rasio Vessel","Ukuran Output"],
            [f"{vessel_px:,}", f"{total_px:,}",
             f"{vessel_pct:.2f}%",
             f"{pred_bin.shape[0]}×{pred_bin.shape[1]}"]
        ):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-val"
                         style="font-size:1.1rem;">
                        {val}</div>
                    <div class="metric-lbl">{lbl}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('<div class="soft-divider"></div>',
                    unsafe_allow_html=True)

        rc1, rc2 = st.columns(2)
        for col, title, img_data, caption in [
            (rc1, "Hasil Preprocessing",
             (img_p*255).astype(np.uint8),
             "Grayscale + CLAHE + Gamma"),
            (rc2, "Hasil Segmentasi",
             (pred_bin*255).astype(np.uint8),
             "Mask Biner Pembuluh Darah"),
        ]:
            with col:
                st.markdown(f"""
                <div style="text-align:center;
                            font-weight:700;
                            font-size:0.97rem;
                            color:#111111;
                            margin-bottom:0.4rem;">
                    {title}</div>
                """, unsafe_allow_html=True)
                # use_container_width tidak deprecated
                st.image(img_data,
                         use_container_width=True,
                         clamp=True)
                st.markdown(
                    f'<div class="img-label">'
                    f'{caption}</div>',
                    unsafe_allow_html=True)

        st.markdown('<div class="soft-divider"></div>',
                    unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align:center; font-weight:700;
                    font-size:0.97rem; color:#111111;
                    margin-bottom:0.4rem;">
            Overlay Hasil Segmentasi</div>
        """, unsafe_allow_html=True)

        oc1, oc2, oc3 = st.columns([1,2,1])
        with oc2:
            st.image(overlay,
                     use_container_width=True)
            st.markdown("""
            <div class="legend-row">
                <div class="legend-item">
                    <div class="legend-dot"
                         style="background:#00D159;">
                    </div>Pembuluh Darah Terdeteksi
                </div>
                <div class="legend-item">
                    <div class="legend-dot"
                         style="background:#1A1A1A;
                                border:1px solid #555;">
                    </div>Background Retina
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="soft-divider"></div>',
                    unsafe_allow_html=True)

        pred_pil = Image.fromarray(
            (pred_bin*255).astype(np.uint8))
        buf = io.BytesIO()
        pred_pil.save(buf, format="PNG")
        fname = res['filename'].rsplit('.', 1)[0]

        dl1, dl2, dl3 = st.columns([1,1,1])
        with dl2:
            st.markdown('<div class="dl-btn-wrap">',
                        unsafe_allow_html=True)
            st.download_button(
                "Download Hasil Segmentasi",
                data=buf.getvalue(),
                file_name=f"segmentasi_{fname}.png",
                mime="image/png",
                use_container_width=True)
            st.markdown("</div>",
                        unsafe_allow_html=True)

        st.markdown(
            '<div style="margin:0.35rem 0;"></div>',
            unsafe_allow_html=True)

        ul1, ul2, ul3 = st.columns([1,1,1])
        with ul2:
            if st.button(
                    "Segmentasi Gambar Lain",
                    use_container_width=True):
                st.session_state.result = None
                st.rerun()


# ==========================================
# PAGE: PETUNJUK
# ==========================================

elif st.session_state.page == "Petunjuk":
    cfg3 = load_config()
    m3   = cfg3.get("test_metrics", {})
    ep3  = cfg3.get("best_epoch", 20)

    st.markdown("""
    <div class="page-title">
        <span class="green">Petunjuk Penggunaan</span>
    </div>
    <div class="page-subtitle">
        Panduan lengkap penggunaan sistem segmentasi
        pembuluh darah retina berbasis CAS-UNet.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-weight:700; font-size:1.03rem;
                color:#111111; margin-bottom:0.9rem;">
        Langkah Penggunaan Sistem
    </div>
    """, unsafe_allow_html=True)

    # Step cards — plain text, no links
    for i, (title, desc) in enumerate([
        ("Buka Halaman Segmentasi",
         "Klik menu Segmentasi pada sidebar kiri "
         "untuk membuka halaman upload citra."),
        ("Upload Citra Fundus Retina",
         "Klik area upload atau drag dan drop citra "
         "fundus retina dalam format JPG, JPEG, PNG, "
         "TIF, TIFF, atau BMP. Preview citra akan "
         "ditampilkan setelah upload berhasil."),
        ("Jalankan Segmentasi",
         "Klik tombol Segmentasi Citra untuk memulai "
         "proses. Sistem akan otomatis menjalankan "
         "preprocessing dan inferensi model."),
        ("Pantau Proses Inferensi",
         "Progress inferensi ditampilkan secara "
         "real-time beserta persentase patch yang "
         "telah diproses. Tunggu hingga selesai."),
        ("Lihat Hasil Segmentasi",
         "Hasil ditampilkan dalam tiga format: "
         "Preprocessing (grayscale + CLAHE + gamma), "
         "Mask Biner pembuluh darah, dan Overlay "
         "pada citra asli."),
        ("Download Hasil",
         "Klik tombol Download Hasil Segmentasi "
         "untuk menyimpan mask biner ke perangkat "
         "Anda dalam format PNG."),
        ("Segmentasi Gambar Lain",
         "Klik tombol Segmentasi Gambar Lain untuk "
         "kembali ke halaman upload dan memproses "
         "citra baru."),
    ], 1):
        st.markdown(f"""
        <div class="step-card">
            <div class="step-num">{i}</div>
            <div class="step-content">
                <h4>{title}</h4>
                <p>{desc}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="soft-divider"></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="font-weight:700; font-size:1.03rem;
                color:#111111; margin-bottom:0.8rem;">
        Format dan Spesifikasi Citra
    </div>
    """, unsafe_allow_html=True)

    spec1, spec2 = st.columns(2)
    with spec1:
        st.markdown("""
        <div class="info-card">
            <div style="font-weight:700; color:#111111;
                        margin-bottom:0.65rem;">
                Format yang Didukung</div>
            <div style="font-size:0.87rem; color:#333333;
                        line-height:2.1;">
                JPEG / JPG — Citra standar kamera<br/>
                PNG — Citra tanpa kompresi lossy<br/>
                TIF / TIFF — Format dataset medis<br/>
                BMP — Bitmap image
            </div>
        </div>
        """, unsafe_allow_html=True)
    with spec2:
        st.markdown("""
        <div class="info-card">
            <div style="font-weight:700; color:#111111;
                        margin-bottom:0.65rem;">
                Spesifikasi Teknis</div>
            <div style="font-size:0.87rem; color:#333333;
                        line-height:2.1;">
                Input: Citra fundus retina berwarna (RGB)<br/>
                Resize otomatis ke 584 × 565 piksel<br/>
                Patch size: 48 × 48 piksel<br/>
                Stride sliding window: 10 piksel
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="soft-divider"></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="font-weight:700; font-size:1.03rem;
                color:#111111; margin-bottom:0.8rem;">
        Cara Membaca Hasil Segmentasi
    </div>
    """, unsafe_allow_html=True)

    for col, icon, title, desc in zip(
        st.columns(3),
        ["⚫", "🟢", "📊"],
        ["Mask Biner", "Overlay Hijau", "Statistik"],
        ["Piksel putih = pembuluh darah terdeteksi. "
         "Piksel hitam = background retina.",
         "Area hijau menandai pembuluh darah yang "
         "berhasil disegmentasi oleh model.",
         "Rasio Vessel = persentase area pembuluh "
         "darah terhadap total piksel citra."]
    ):
        with col:
            st.markdown(f"""
            <div class="info-card"
                 style="text-align:center;">
                <div style="font-size:1.65rem;
                            margin-bottom:0.45rem;">
                    {icon}</div>
                <div style="font-weight:700;
                            font-size:0.93rem;
                            color:#111111;
                            margin-bottom:5px;">
                    {title}</div>
                <div style="font-size:0.84rem;
                            color:#333333;
                            line-height:1.6;
                            text-align:left;">
                    {desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="soft-divider"></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="font-weight:700; font-size:1.03rem;
                color:#111111; margin-bottom:0.8rem;">
        Tentang Model CAS-UNet
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-card">
        <div style="display:grid;
                    grid-template-columns:1fr 1fr;
                    gap:1.2rem; font-size:0.87rem;
                    color:#333333; line-height:1.75;">
            <div>
                <b style="color:#111111;">Arsitektur</b><br/>
                CAS-UNet berbasis U-Net dengan
                Cross-Fusion Channel Attention (CFCA)
                untuk meningkatkan deteksi pembuluh
                darah halus pada citra retina.
            </div>
            <div>
                <b style="color:#111111;">
                    Mekanisme Attention</b><br/>
                CFCA menggabungkan average pooling
                dan max pooling untuk menghasilkan
                attention map yang representatif
                pada struktur vaskular retina.
            </div>
            <div>
                <b style="color:#111111;">
                    Preprocessing Pipeline</b><br/>
                Grayscale → Normalisasi (÷255) →
                CLAHE (clip=2.0, tile=8×8) →
                Gamma correction (γ=0.8) untuk
                meningkatkan kontras pembuluh darah.
            </div>
            <div>
                <b style="color:#111111;">
                    Konfigurasi Terbaik</b><br/>
                Epoch: {ep3} &nbsp;|&nbsp;
                F1: {m3.get('f1_score',0)*100:.2f}%
                &nbsp;|&nbsp;
                Acc: {m3.get('accuracy',0)*100:.2f}%
                &nbsp;|&nbsp;
                IoU: {m3.get('iou',0)*100:.2f}%
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)