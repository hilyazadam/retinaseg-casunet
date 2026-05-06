# RetinaSeg — CAS-UNet Retinal Vessel Segmentation

Sistem segmentasi pembuluh darah retina berbasis **CAS-UNet** dengan mekanisme
*Cross-Fusion Channel Attention (CFCA)*, dibangun menggunakan **Streamlit**.

---


## Performa Model

| Metrik      | Nilai  |
|-------------|--------|
| Accuracy    | 97.10% |
| Sensitivity | 82.45% |
| Specificity | 98.39% |
| F1-Score    | 82.11% |
| IoU         | 69.65% |

**Dataset**: DRIVE (20 train, 20 test) + CHASE_DB1 (20 train, 8 test)

---

## Arsitektur

- **Model**: CAS-UNet + CFCA (Cross-Fusion Channel Attention)
- **Encoder**: SoftPool2d + DCConvBlock (64→128→256→512)
- **Decoder**: ConvTranspose2d + AdditiveAttentionGate
- **Loss**: Combined (BCE + Dice)
- **Patch**: 48×48 piksel, Sliding window stride=10

---

## Preprocessing Pipeline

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

## Peneliti

Skripsi — Segmentasi Pembuluh Darah Retina Menggunakan CAS-UNet  
Dataset: DRIVE & CHASE_DB1
