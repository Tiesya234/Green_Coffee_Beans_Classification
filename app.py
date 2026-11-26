import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import time
import base64
import os
import urllib.request


# ── Konfigurasi halaman ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Green Bean Arabika Classifier",
    page_icon="🫘",
    layout="wide",
)


# ── Nama kelas & deskripsi ───────────────────────────────────────────────────
CLASS_NAMES = ["Defect", "Longberry", "Peaberry", "Premium"]

CLASS_INFO = {
    "Defect": {
        "emoji": "⚠️",
        "desc": "Bentuk tidak utuh, ukuran tidak seragam, terdapat kerusakan struktur biji (pecah, berlubang, atau tidak sempurna).",
        "color": "#C0392B",
        "bg": "#FDEDEC",
    },
    "Longberry": {
        "emoji": "🟤",
        "desc": "Bentuk memanjang dan ramping, ukuran relatif besar dengan rasio panjang-lebar tinggi, warna hijau cenderung lebih terang.",
        "color": "#784212",
        "bg": "#FAE5D3",
    },
    "Peaberry": {
        "emoji": "🟡",
        "desc": "Bentuk bulat, padat, dan simetris — terbentuk dari satu biji tunggal dalam buah kopi, tergolong relatif langka.",
        "color": "#B7950B",
        "bg": "#FEF9E7",
    },
    "Premium": {
        "emoji": "⭐",
        "desc": "Bentuk seragam, ukuran cenderung lebih besar, permukaan lebih halus — hasil proses pengolahan semi-washed.",
        "color": "#1E8449",
        "bg": "#EAFAF1",
    },
}

# ── Input size model ─────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)

# ── Konfigurasi model ────────────────────────────────────────────────────────
MODEL_URL = "https://github.com/Tiesya234/Green_Coffee_Beans_Classification/releases/download/v1.0/hybrid_model.keras"
MODEL_PATH = "models/hybrid_model.keras"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs("models", exist_ok=True)

        with st.spinner("Mengunduh model (sekali saja)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()
# ── Path gambar background header ─────────────────────────────────────────────
HEADER_BG_PATH = "assets/header_bg.jpg"


@st.cache_data
def get_base64_image(path):
    """Encode gambar jadi base64 supaya bisa dipakai langsung di CSS background-image."""
    with open(path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()


try:
    _header_bg_b64 = get_base64_image(HEADER_BG_PATH)
    _header_bg_css = f"""
        background-image: linear-gradient(rgba(247,245,236,0.50), rgba(247,245,236,0.50)),
                           url('data:image/jpeg;base64,{_header_bg_b64}');
        background-size: cover;
        background-position: center 35%;
    """
except FileNotFoundError:
    _header_bg_css = "background-color: #F7F5EC;"

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Background halaman warna cream, biar tidak putih polos */
    .stApp {
        background-color: #FBF6ED;
    }

    /* Area upload jadi putih, biar kontras dengan background cream */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF;
        border: 1px solid #E8DFCE;
    }

    /* Batasi lebar konten utama & beri jarak dari toolbar atas */
    .block-container {
        max-width: 1100px;
        padding-top: 3.5rem;
    }

    /* Header utama dengan background image */
    .main-header-wrap {
        border-radius: 14px;
        padding: 2.5rem 1.5rem 2rem;
        margin-bottom: 1rem;
    }
    .main-header {
        text-align: center;
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 800;
        color: #3E1F00;
        margin-bottom: 0.2rem;
        text-shadow: 0 1px 3px rgba(255,255,255,0.8), 0 2px 8px rgba(255,255,255,0.6);
    }
    .main-header p {
        color: #5A3E28;
        font-size: 0.95rem;
        font-weight: 600;
        margin-top: 0;
        text-shadow: 0 1px 2px rgba(255,255,255,0.8), 0 1px 6px rgba(255,255,255,0.6);
    }

    /* Badge akurasi */
    .accuracy-badge {
        display: inline-block;
        background: #FFF3E0;
        border: 1px solid #E6A817;
        color: #7D4E00;
        border-radius: 20px;
        padding: 6px 18px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 1.2rem;
        max-width: 90%;
        line-height: 1.4;
    }

    /* Card hasil prediksi */
    .result-card {
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
        border: 1.5px solid;
    }
    .result-label {
        font-size: 1.4rem;
        font-weight: 700;
    }
    .result-desc {
        font-size: 0.88rem;
        margin-top: 0.3rem;
        opacity: 0.85;
    }

    /* Tabel probabilitas */
    .prob-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .prob-label {
        width: 90px;
        font-weight: 500;
        color: #3E1F00;
    }
    .prob-bar-wrap {
        flex: 1;
        background: #F0E6DA;
        border-radius: 6px;
        height: 12px;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.5s ease;
    }
    .prob-pct {
        width: 42px;
        text-align: right;
        color: #5A3E2B;
        font-weight: 600;
    }

    /* Upload area */
    .upload-hint {
        text-align: center;
        color: #A0856B;
        font-size: 0.82rem;
        margin-top: 0.5rem;
    }

    /* Legenda kelas */
    .legend-box {
        background: #FDFBF7;
        border: 1px solid #EFE6D8;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-top: 1.2rem;
    }
    .legend-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #7D5A3C;
        margin-bottom: 0.7rem;
    }
    .legend-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 0.55rem;
        font-size: 0.86rem;
        color: #3E1F00;
    }
    .legend-row:last-child { margin-bottom: 0; }
    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    /* Divider */
    hr { border-color: #F0E6DA; }
</style>
""", unsafe_allow_html=True)

# ── Generate edge map dari gambar RGB (PERSIS seperti fungsi training) ───────
def canny_from_tensor(image, low_threshold=70, high_threshold=120):
    """
    Replikasi persis dari canny_from_tensor() saat training.
    Input: array RGB float (range 0-255, belum di-preprocess_input).
    Output: edge map float32, range 0-1, shape (H, W, 3).
    """
    image = np.clip(image, 0, 255).astype("uint8")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(
        gray,
        low_threshold,
        high_threshold,
        apertureSize=3
    )
    edges = edges.astype("float32") / 255.0       # normalisasi ke 0-1
    edges = np.expand_dims(edges, axis=-1)         # (H, W, 1)
    edges = np.repeat(edges, 3, axis=-1)           # (H, W, 3)
    return edges


# ── Preprocessing untuk dua cabang (RGB & Edge) — PERSIS seperti val pipeline ─
def preprocess(image: Image.Image):
    # 1. Resize ke IMG_SIZE, samakan dengan tf.image.resize saat training
    img_arr = np.array(image.convert("RGB"), dtype=np.float32)
    img_tensor = tf.image.resize(img_arr, IMG_SIZE)   # masih range 0-255
    img_resized = img_tensor.numpy()

    # 2. Edge dihitung dari gambar resize MENTAH (sebelum preprocess_input)
    edge_arr = canny_from_tensor(img_resized)          # range 0-1, TANPA preprocess_input
    edge_batch = np.expand_dims(edge_arr, axis=0)

    # 3. RGB baru di-preprocess_input SETELAH edge dihitung
    rgb_arr = tf.keras.applications.resnet.preprocess_input(img_resized.copy())
    rgb_batch = np.expand_dims(rgb_arr, axis=0)

    # Untuk preview di UI (biar terlihat wajar sebagai gambar, dikembalikan ke 0-255)
    edge_preview = (edge_arr * 255.0).astype(np.uint8)

    return rgb_batch, edge_batch, edge_preview


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="main-header-wrap" style="{_header_bg_css}">
    <div class="main-header">
        <h1>🫘 Green Bean Arabika Classifier</h1>
        <p>Klasifikasi jenis green bean kopi arabika menggunakan Hybrid ResNet101 (RGB + Edge)</p>
    </div>
    <div style="text-align:center">
        <span class="accuracy-badge">🔬 Implementasi model Hybrid ResNet101 untuk klasifikasi jenis green bean</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Memuat model..."):
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Gagal memuat model: {e}", icon="❌")
        st.info(f"Pastikan file model tersedia di `{MODEL_PATH}`")
        st.stop()

st.divider()

# ── Baris atas: kiri (upload) — kanan (preview gambar) ───────────────────────
col_upload, col_preview = st.columns([1, 1], gap="large")

with col_upload:
    st.subheader("📤 Upload Gambar Green Bean")
    uploaded = st.file_uploader(
        "Pilih gambar green bean kopi arabika",
        type=["jpg", "jpeg", "png"],
        help="Format yang didukung: JPG, JPEG, PNG",
    )
    st.markdown('<p class="upload-hint">Gunakan foto close-up green bean (biji kopi belum disangrai) untuk hasil terbaik</p>',
                unsafe_allow_html=True)

    if uploaded is not None:
        # Tombol reset
        if st.button("🔄 Upload gambar baru", use_container_width=True):
            st.rerun()

        # Legenda kelas — mengisi ruang di bawah, sekaligus panduan referensi
        legend_rows = ""
        for cls in CLASS_NAMES:
            info_leg = CLASS_INFO[cls]
            legend_rows += (
                f'<div class="legend-row">'
                f'<span class="legend-dot" style="background:{info_leg["color"]};"></span>'
                f'<span class="legend-name">{info_leg["emoji"]} {cls}</span>'
                f'</div>'
            )
        st.markdown(
            f'<div class="legend-box"><div class="legend-title">Kelas yang dikenali model</div>{legend_rows}</div>',
            unsafe_allow_html=True,
        )

with col_preview:
    if uploaded is not None:
        image = Image.open(uploaded)
        st.image(image, caption="Gambar yang diupload", use_container_width=True)
    else:
        st.markdown("""
        <div style="
            border: 2px dashed #C8A98A;
            border-radius: 12px;
            padding: 3rem 2rem;
            text-align: center;
            color: #A0856B;
            height: 100%;
        ">
            <div style="font-size: 2.5rem;">🫘</div>
            <div style="font-weight: 600; margin-top: 0.5rem;">Belum ada gambar</div>
            <div style="font-size: 0.85rem; margin-top: 0.3rem;">
                Preview gambar akan muncul di sini
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Baris bawah: hasil klasifikasi (full width) ──────────────────────────────
if uploaded is not None:
    st.divider()

    with st.spinner("Menganalisis gambar..."):
        time.sleep(0.4)  # sedikit delay agar spinner terlihat
        rgb_batch, edge_batch, edge_preview = preprocess(image)
        preds = model.predict(
            {"rgb_input": rgb_batch, "edge_input": edge_batch},
            verbose=0,
        )[0]  # shape: (4,)

    predicted_idx = int(np.argmax(preds))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(preds[predicted_idx]) * 100
    info = CLASS_INFO[predicted_class]

    st.subheader("🔎 Hasil Klasifikasi")

    # Card hasil (full width)
    st.markdown(f"""
    <div class="result-card" style="
        background:{info['bg']};
        border-color:{info['color']};
        color:{info['color']};
    ">
        <div class="result-label">{info['emoji']} {predicted_class}</div>
        <div class="result-desc">{info['desc']}</div>
        <div style="margin-top:0.8rem;font-size:1.1rem;font-weight:700;">
            Confidence: {confidence:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Bar probabilitas semua kelas (full width)
    st.markdown("<br>**Probabilitas semua kelas:**", unsafe_allow_html=True)
    bar_colors = {
        "Defect":    "#C0392B",
        "Longberry": "#784212",
        "Peaberry":  "#B7950B",
        "Premium":   "#1E8449",
    }
    for cls, prob in zip(CLASS_NAMES, preds):
        pct = prob * 100
        color = bar_colors[cls]
        is_top = cls == predicted_class
        label_style = "font-weight:700;" if is_top else ""
        st.markdown(f"""
        <div class="prob-row">
            <span class="prob-label" style="{label_style}">{cls}</span>
            <div class="prob-bar-wrap">
                <div class="prob-bar-fill" style="width:{pct:.1f}%;background:{color};"></div>
            </div>
            <span class="prob-pct">{pct:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)

    # # Preview edge map (opsional, untuk transparansi ke user)
    # with st.expander("🔍 Lihat Edge Map yang digunakan model"):
    #     st.image(edge_preview, caption="Edge Map (Canny)", use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#C8A98A; font-size:0.78rem; margin-top:2rem;">
    Green Bean Arabika Classifier · Hybrid ResNet101 (RGB + Edge) · TensorFlow/Keras
</div>
""", unsafe_allow_html=True)

# Header bawaan streamlit
st.markdown("""
<style>
    header[data-testid="stHeader"] {
        background-color: #FBF6ED;
    }
</style>
""", unsafe_allow_html=True)
