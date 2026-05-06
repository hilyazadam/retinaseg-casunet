# 👁️ RetinaSeg — CAS-UNet Retinal Vessel Segmentation

Sistem segmentasi pembuluh darah retina berbasis **CAS-UNet** dengan mekanisme
*Cross-Fusion Channel Attention (CFCA)*, dibangun menggunakan **Streamlit**.

---

## 🗂 Struktur Folder

```
streamlit_app/
├── app.py                  ← Aplikasi utama Streamlit
├── model_config.json       ← Konfigurasi model & metrik
├── best_model.pth          ← Bobot model (letakkan manual)
├── requirements.txt        ← Dependensi Python
├── .gitignore
└── README.md
```

---

## ⚙️ Cara Menjalankan Lokal (VS Code)

### 1. Clone repository
```bash
git clone https://github.com/username/retinaseg.git
cd retinaseg
```

### 2. Buat virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependensi
```bash
pip install -r requirements.txt
```

### 4. Letakkan file model
Salin `best_model.pth` dan `model_config.json` ke folder yang sama dengan `app.py`.

> ⚠️ File `.pth` tidak di-push ke GitHub karena ukurannya besar.
> Simpan di Google Drive dan download manual.

### 5. Jalankan aplikasi
```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

---

## 🚀 Deploy ke Streamlit Cloud

### 1. Push ke GitHub
```bash
git add .
git commit -m "feat: add streamlit app"
git push origin main
```

### 2. Upload model ke Streamlit Secrets atau gunakan `st.cache_resource`

Karena file `.pth` besar, ada 2 pilihan:

**Opsi A — Google Drive (simple)**
- Upload `best_model.pth` ke Google Drive
- Download otomatis saat app startup (tambahkan kode download di `app.py`)

**Opsi B — Git LFS**
```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes best_model.pth
git commit -m "add model with LFS"
git push
```

### 3. Deploy di streamlit.io
1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Connect GitHub repository
3. Set main file: `app.py`
4. Klik **Deploy**

---

## 📊 Performa Model

| Metrik      | Nilai  |
|-------------|--------|
| Accuracy    | 96.69% |
| Sensitivity | 80.50% |
| Specificity | 98.12% |
| F1-Score    | 79.42% |
| IoU         | 67.18% |

**Dataset**: DRIVE (20 train, 20 test) + CHASE_DB1 (20 train, 8 test)

---

## 🧠 Arsitektur

- **Model**: CAS-UNet + CFCA (Cross-Fusion Channel Attention)
- **Encoder**: SoftPool2d + DCConvBlock (64→128→256→512)
- **Decoder**: ConvTranspose2d + AdditiveAttentionGate
- **Loss**: Combined (BCE + Dice)
- **Patch**: 48×48 piksel, Sliding window stride=10

---

## 📋 Preprocessing Pipeline

```
Citra RGB Input
    ↓ Resize ke 584×565
    ↓ Grayscale (0.299R + 0.587G + 0.114B)
    ↓ Normalisasi ÷ 255 → [0, 1]
    ↓ CLAHE (clip=2.0, tile=8×8)
    ↓ Gamma Correction (γ=0.8)
    ↓ Sliding Window Prediction
Mask Biner Output
```

---

## 👤 Peneliti

Skripsi — Segmentasi Pembuluh Darah Retina Menggunakan CAS-UNet  
Dataset: DRIVE & CHASE_DB1