import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch
import timm
import gc
import os
import plotly.express as px
import plotly.graph_objects as go
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="FishVision | Research Studio", page_icon="🐟", layout="wide")
ROOT = Path(__file__).parent
DATA = ROOT / "data"
CLASSES = ["Kembung", "Malaja", "Putih", "Tongkol"]
MODELS = ["ViT-B/16", "ViT-B/32", "ResNet-50"]

MODEL_CONFIG = {
    "ViT-B/16": {"timm": "vit_base_patch16_224.augreg_in21k_ft_in1k", "folder": "vit_b16", "prefix": "model_ViT-B16"},
    "ViT-B/32": {"timm": "vit_base_patch32_224.augreg_in21k_ft_in1k", "folder": "vit_b32", "prefix": "model_ViT-B32"},
    "ResNet-50": {"timm": "resnet50.a1_in1k", "folder": "resnet50", "prefix": "model_ResNet-50"},
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Repo Hugging Face yang menyimpan checkpoint (Private).
HF_REPO_ID = "nirnadewi3/fishvision-checkpoints"


def get_hf_token():
    """Ambil token dari Streamlit Secrets atau environment variable."""
    token = os.getenv("HF_TOKEN")
    try:
        token = token or st.secrets.get("HF_TOKEN")
    except Exception:
        pass
    return token



# ---------- DESIGN SYSTEM ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
 --bg:#07131D; --panel:#102331; --panel2:#142D3C; --line:#234252;
 --text:#E7F1F5; --muted:#91A8B4; --teal:#35D0C1; --cyan:#63C8E8;
}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif}
.stApp {background:radial-gradient(ellipse at 80% 0%,#123548 0%,#091923 42%,#07131D 78%);color:var(--text)}
.block-container {max-width:1580px;padding:1.35rem 2.4rem 3.2rem}
[data-testid="stHeader"] {background:rgba(7,19,29,.82)}
[data-testid="stToolbar"] {right:1rem}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0B1C29 0%,#102B3A 100%);border-right:1px solid #1D3B4A}
[data-testid="stSidebar"] * {color:#DCEAF0}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.55rem .65rem;border-radius:10px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#18394A}
[data-testid="stSidebar"] hr {border-color:#294757}
[data-testid="stSidebar"] [aria-checked="true"] {background:#174454;border-radius:10px}
.hero {background:linear-gradient(112deg,#102A3B 0%,#12485B 55%,#087E83 100%);border:1px solid #286274;border-radius:24px;padding:2.25rem 2.4rem;color:#fff;position:relative;overflow:hidden;margin:.35rem 0 1.5rem;box-shadow:0 18px 55px rgba(0,0,0,.24)}
.hero:after {content:'🐟';position:absolute;right:5%;top:4%;font-size:7.5rem;opacity:.13;filter:grayscale(.15)}
.hero-kicker,.eyebrow {font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;color:#70E2D4;font-weight:800}
.hero h1 {font-family:Manrope,sans-serif;color:white;font-size:2.55rem;line-height:1.15;margin:.55rem 0}
.hero p {color:#D2E7EE;max-width:850px;font-size:1rem;margin:0}
.hero-meta {display:flex;gap:.5rem;flex-wrap:wrap;margin-top:1.25rem}
.hero-chip {background:rgba(5,24,34,.28);border:1px solid #4D8996;color:#E4F8F4;border-radius:30px;padding:.32rem .78rem;font-size:.75rem}
.page-title {font-family:Manrope,sans-serif;font-size:1.7rem;font-weight:800;color:#F0F7FA;margin:.18rem 0 .35rem}
.page-desc {color:var(--muted);font-size:.92rem;margin-bottom:1.25rem}
.kpi,.surface {background:linear-gradient(145deg,#132B3A,#0E2230);border:1px solid #254555;border-radius:17px;padding:1.15rem 1.25rem;box-shadow:0 10px 28px rgba(0,0,0,.16)}
.kpi {min-height:124px;position:relative;overflow:hidden}
.kpi:after {content:'';position:absolute;width:85px;height:85px;border-radius:50%;right:-25px;top:-30px;background:rgba(53,208,193,.08)}
.kpi-label {font-size:.69rem;letter-spacing:.09em;text-transform:uppercase;color:#8DAAB7;font-weight:800}
.kpi-value {font-family:Manrope,sans-serif;font-size:1.85rem;font-weight:800;color:#F2FAFC;margin:.28rem 0}
.kpi-note,.small {font-size:.78rem;color:#91A8B4}
.surface h3 {font-family:Manrope,sans-serif;color:#EAF5F8;font-size:1.02rem;margin:.2rem 0 .55rem}
.section-head {display:flex;align-items:center;gap:.65rem;margin:1.45rem 0 .8rem;color:#EAF5F8;font-family:Manrope,sans-serif;font-weight:800;font-size:1.15rem}
.section-head span {background:#153F4A;color:#5BE0D0;border:1px solid #28616A;border-radius:9px;padding:.38rem .55rem;font-size:.9rem}
.callout {background:#102F3B;border:1px solid #28616A;border-left:4px solid #35D0C1;border-radius:11px;padding:.9rem 1.05rem;color:#C6E2E7;font-size:.88rem}
.model-tag {display:inline-block;background:#143F49;color:#65E3D2;border:1px solid #28636A;border-radius:20px;padding:.22rem .62rem;font-size:.68rem;font-weight:800;letter-spacing:.04em}
div[data-testid="stFileUploader"] {background:#102331;border:1px dashed #397080;border-radius:14px;padding:.85rem}
div[data-testid="stFileUploader"] section {background:transparent}
.stTabs [data-baseweb="tab-list"] {gap:.45rem;background:transparent;border-bottom:1px solid #294858}
.stTabs [data-baseweb="tab"] {background:#102331;border:1px solid #234252;border-bottom:0;border-radius:10px 10px 0 0;padding:.62rem 1rem;color:#AFC3CC}
.stTabs [aria-selected="true"] {background:#17404C !important;color:#6BE2D2 !important}
.stSelectbox label,.stFileUploader label,.stRadio label,.stTextInput label {color:#D8E8ED !important}
.stButton>button {border-radius:11px;border:1px solid #2D7D80;background:linear-gradient(100deg,#087E83,#16A99C);color:white;font-weight:800;padding:.65rem 1rem;transition:.2s}
.stButton>button:hover {border-color:#65E3D2;box-shadow:0 0 0 3px rgba(53,208,193,.13);color:white}
[data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid #294858;border-radius:12px;overflow:hidden}
[data-testid="stMetric"] {background:#122B39;border:1px solid #294858;padding:1rem;border-radius:13px}
[data-testid="stMetricLabel"] {color:#91A8B4}
[data-testid="stMetricValue"] {color:#F2FAFC}
hr {border-color:#294858}
.stAlert {border-radius:12px}
footer {visibility:hidden}
</style>
""", unsafe_allow_html=True)


def csv(name):
    p = DATA / name
    if not p.exists(): return None
    try: return pd.read_csv(p)
    except Exception as e:
        st.warning(f"{name} tidak dapat dibaca: {e}")
        return None

def img(name, caption=None):
    p = DATA / name
    if p.exists(): st.image(str(p), caption=caption or name, use_container_width=True)
    else: st.info(f"File `{name}` belum tersedia di folder data.")

def num(s):
    return pd.to_numeric(s.astype(str).str.split("±").str[0].str.strip(), errors="coerce")

def page_heading(kicker, title, desc):
    st.markdown(f'<div class="eyebrow">{kicker}</div><div class="page-title">{title}</div><div class="page-desc">{desc}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def checkpoint_paths(model_name):
    """
    Unduh lima checkpoint model terpilih dari repositori Hugging Face Private.
    huggingface_hub menyimpan cache lokal sehingga unduhan tidak diulang
    pada setiap interaksi aplikasi.
    """
    token = get_hf_token()
    if not token:
        raise RuntimeError(
            "Token Hugging Face belum diatur. Tambahkan HF_TOKEN pada "
            "Streamlit Cloud > App > Settings > Secrets."
        )

    cfg = MODEL_CONFIG[model_name]
    paths = []
    for fold in range(1, 6):
        filename = f'models/{cfg["folder"]}/{cfg["prefix"]}_fold{fold}.pt'
        downloaded_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="model",
            token=token,
        )
        paths.append(Path(downloaded_path))
    return paths


def checkpoint_status(model_name):
    try:
        paths = checkpoint_paths(model_name)
        st.session_state.pop("checkpoint_error", None)
        return all(p.is_file() for p in paths), paths
    except Exception as exc:
        st.session_state["checkpoint_error"] = str(exc)
        return False, []


def _safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch versions before weights_only
        return torch.load(path, map_location="cpu")


def _load_state_dict(path):
    state = _safe_torch_load(path)
    # Support either a raw state_dict or a checkpoint wrapper.
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Format checkpoint tidak dikenali: {path.name}")
    cleaned = {}
    for key, value in state.items():
        new_key = key.replace("_orig_mod.", "", 1) if key.startswith("_orig_mod.") else key
        cleaned[new_key] = value
    return cleaned


def _prepare_image(uploaded_file):
    # Follow notebook preprocessing: EXIF correction, RGB, thumbnail, median-color square pad.
    im = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    sample = im.resize((32, 32), Image.Resampling.BICUBIC)
    arr = np.asarray(sample, dtype=np.uint8)
    fill = tuple(int(x) for x in np.median(arr.reshape(-1, 3), axis=0))
    square = ImageOps.pad(im, (256, 256), method=Image.Resampling.BICUBIC, color=fill)
    return square


def _to_model_tensor(square_image, model):
    # Resize to 224 and normalize using the selected timm architecture's data config.
    resized = square_image.resize((224, 224), Image.Resampling.BICUBIC)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    data_cfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(data_cfg.get("mean", (0.485, 0.456, 0.406)), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(data_cfg.get("std", (0.229, 0.224, 0.225)), dtype=torch.float32).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def _predict_one_fold(model_name, checkpoint, square_image):
    model = timm.create_model(MODEL_CONFIG[model_name]["timm"], pretrained=False, num_classes=len(CLASSES))
    state = _load_state_dict(checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval().to(DEVICE)
    x = _to_model_tensor(square_image, model).to(DEVICE)
    with torch.inference_mode():
        p_original = torch.softmax(model(x).float(), dim=1)
        p_flip = torch.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)
        probs = (p_original + p_flip) / 2.0
    result = probs[0].detach().cpu()
    del model, x, state
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result


def predict_ensemble(model_name, square_image, progress=None):
    complete, paths = checkpoint_status(model_name)
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Checkpoint belum lengkap: " + ", ".join(missing))
    fold_probabilities = []
    for index, path in enumerate(paths, start=1):
        fold_probabilities.append(_predict_one_fold(model_name, path, square_image))
        if progress is not None:
            progress.progress(index / 5, text=f"Memproses fold {index}/5...")
    return torch.stack(fold_probabilities).mean(dim=0), torch.stack(fold_probabilities)

# ---------- HEADER ----------
st.markdown("""
<div class="hero">
 <div class="hero-kicker">Computer Vision · Research Studio</div>
 <h1>FishVision</h1>
 <p>Eksplorasi hasil penelitian klasifikasi jenis ikan dan analisis pengaruh ukuran patch pada Vision Transformer.</p>
 <div class="hero-meta"><span class="hero-chip">4 Kelas Ikan</span><span class="hero-chip">3 Arsitektur Model</span><span class="hero-chip">5-Fold Evaluation</span><span class="hero-chip">Image Classification</span></div>
</div>
""", unsafe_allow_html=True)

comparison = csv("tabel_perbandingan.csv")
with st.sidebar:
    st.markdown("## 🐟 FishVision")
    st.caption("RESEARCH DASHBOARD")
    st.divider()
    nav = st.radio("MENU UTAMA", ["Ikhtisar Penelitian", "Perbandingan Model", "Galeri Visualisasi", "Uji Citra", "Metodologi"])
    st.divider()
    st.markdown("**KELAS DATASET**")
    for fish in CLASSES: st.markdown(f"• {fish}")
    st.divider()
    st.caption("ViT-B/16 · ViT-B/32 · ResNet-50")

# ---------- OVERVIEW ----------
if nav == "Ikhtisar Penelitian":
    page_heading("01 / OVERVIEW", "Ikhtisar hasil penelitian", "Ringkasan performa model dan peta visual hasil eksperimen.")
    if comparison is not None and {"Model","Akurasi (%)"}.issubset(comparison.columns):
        acc = num(comparison["Akurasi (%)"])
        best_i = acc.idxmax()
        best_model = comparison.loc[best_i,"Model"]
        best_acc = acc.loc[best_i]
        c1,c2,c3,c4 = st.columns(4)
        kpis = [
            ("AKURASI TERTINGGI",f"{best_acc:.2f}%",str(best_model)),
            ("MODEL DIBANDINGKAN",str(len(comparison)),"ViT-B/16 · ViT-B/32 · ResNet-50"),
            ("KATEGORI IKAN","04","Kembung · Malaja · Putih · Tongkol"),
            ("SKEMA VALIDASI","5-Fold","Sesuai konfigurasi notebook")
        ]
        for c,(label,value,note) in zip([c1,c2,c3,c4],kpis):
            c.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',unsafe_allow_html=True)
        st.markdown('<div class="section-head"><span>↗</span>Perbandingan akurasi utama</div>',unsafe_allow_html=True)
        plot = comparison[["Model","Akurasi (%)"]].copy()
        plot["Akurasi"] = num(plot["Akurasi (%)"])
        fig = px.bar(plot,x="Model",y="Akurasi",text="Akurasi (%)",color="Model",
                     color_discrete_sequence=["#087E83","#54A6A4","#9BC9C6"])
        fig.update_traces(textposition="outside",marker_line_width=0)
        fig.update_layout(template="plotly_dark",height=370,showlegend=False,yaxis_title="Akurasi (%)",xaxis_title="",
                          yaxis_range=[0,108],margin=dict(l=15,r=20,t=35,b=15),font=dict(family="DM Sans", color="#DCEAF0"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('<div class="callout">Interpretasi awal: nilai akurasi tertinggi pada tabel evaluasi ditunjukkan oleh <b>'+str(best_model)+'</b>. Perbandingan akhir tetap perlu dibaca bersama presisi, recall, F1-score, variasi antar-fold, dan hasil uji statistik.</div>',unsafe_allow_html=True)
    else:
        st.warning("tabel_perbandingan.csv belum tersedia atau kolomnya berbeda.")
    st.markdown('<div class="section-head"><span>▦</span>Dataset dan contoh citra</div>',unsafe_allow_html=True)
    a,b = st.columns([1,1])
    with a: img("distribusi_data.png","Distribusi data berdasarkan hasil notebook")
    with b: img("contoh_citra.png","Contoh citra dataset")
    st.markdown('<div class="section-head"><span>◎</span>Model yang diteliti</div>',unsafe_allow_html=True)
    m1,m2,m3 = st.columns(3)
    for c,name,sub,detail in [
        (m1,"ViT-B/16","Vision Transformer","Ukuran patch 16 × 16"),
        (m2,"ViT-B/32","Vision Transformer","Ukuran patch 32 × 32"),
        (m3,"ResNet-50","Convolutional Neural Network","Model pembanding")
    ]:
        c.markdown(f'<div class="surface"><span class="model-tag">{sub}</span><h3 style="margin-top:.65rem">{name}</h3><div class="small">{detail}</div></div>',unsafe_allow_html=True)

# ---------- COMPARISON ----------
elif nav == "Perbandingan Model":
    page_heading("02 / MODEL BENCHMARK", "Perbandingan performa model", "Bandingkan metrik evaluasi, variasi hasil fold, dan ringkasan statistik.")
    if comparison is not None:
        st.markdown('<div class="section-head"><span>▤</span>Tabel metrik evaluasi</div>',unsafe_allow_html=True)
        st.dataframe(comparison,use_container_width=True,hide_index=True)
        metric_cols = [x for x in ["Akurasi (%)","Presisi (%)","Recall (%)","F1 (%)"] if x in comparison.columns]
        if metric_cols:
            chosen = st.selectbox("Pilih metrik yang ingin dianalisis",metric_cols)
            d = comparison[["Model",chosen]].copy()
            d["Nilai"] = num(d[chosen])
            fig = px.bar(d,x="Model",y="Nilai",text=chosen,color="Model",color_discrete_sequence=["#087E83","#54A6A4","#9BC9C6"])
            fig.update_traces(textposition="outside")
            fig.update_layout(template="plotly_dark",height=350,showlegend=False,yaxis_title=chosen,xaxis_title="",yaxis_range=[0,108])
            st.plotly_chart(fig,use_container_width=True)
    else: st.warning("tabel_perbandingan.csv belum ditemukan.")
    st.markdown('<div class="section-head"><span>⌁</span>Performa per fold</div>',unsafe_allow_html=True)
    fold = csv("hasil_per_fold.csv")
    if fold is not None: st.dataframe(fold,use_container_width=True,hide_index=True)
    img("akurasi_per_fold.png","Grafik akurasi per fold")
    st.markdown('<div class="section-head"><span>∑</span>Uji statistik dan efisiensi</div>',unsafe_allow_html=True)
    x,y = st.columns(2)
    with x:
        st.markdown('<div class="surface"><h3>Uji McNemar</h3></div>',unsafe_allow_html=True)
        d = csv("uji_mcnemar.csv")
        if d is not None: st.dataframe(d,use_container_width=True,hide_index=True)
    with y:
        st.markdown('<div class="surface"><h3>Efisiensi model</h3></div>',unsafe_allow_html=True)
        d = csv("efisiensi.csv")
        if d is not None: st.dataframe(d,use_container_width=True,hide_index=True)

# ---------- VISUAL GALLERY ----------
elif nav == "Galeri Visualisasi":
    page_heading("03 / VISUAL EXPLORER", "Galeri visualisasi eksperimen", "Telusuri bukti visual dari dataset, pelatihan, arsitektur patch, dan interpretasi model.")
    tabs = st.tabs(["Matriks kesalahan","Proses training","Interpretabilitas","Patch transformer","Dataset"])
    with tabs[0]:
        img("confusion_matrix.png","Confusion matrix untuk ketiga model")
        st.caption("Matriks memperlihatkan hubungan label sebenarnya dengan label prediksi pada setiap kelas.")
    with tabs[1]:
        img("kurva_pelatihan.png","Kurva pelatihan")
        img("akurasi_per_fold.png","Akurasi per fold")
    with tabs[2]:
        img("attention_gradcam.png","Attention dan Grad-CAM")
        st.caption("Visualisasi ini membantu mengamati area citra yang menjadi perhatian model; bukan pengganti evaluasi kuantitatif.")
    with tabs[3]:
        a,b = st.columns(2)
        with a: img("posisi_ViT-B16.png","Posisi patch ViT-B/16")
        with b: img("posisi_ViT-B32.png","Posisi patch ViT-B/32")
        img("representasi_patch.png","Representasi patch")
    with tabs[4]:
        a,b = st.columns(2)
        with a: img("distribusi_data.png","Distribusi data")
        with b: img("contoh_citra.png","Contoh citra")
        img("contoh_augmentasi.png","Contoh augmentasi")
        for name in ["pembagian_data.csv","akurasi_per_sumber.csv","analisis_posisi.csv","citra_dibuang.csv"]:
            d=csv(name)
            if d is not None:
                with st.expander(f"Lihat data: {name}"): st.dataframe(d,use_container_width=True,hide_index=True)

# ---------- LIVE INFERENCE ----------
elif nav == "Uji Citra":
    page_heading("04 / IMAGE TESTING", "Uji citra ikan", "Uji citra menggunakan checkpoint hasil pelatihan dan ensemble lima fold.")
    col_left, col_right = st.columns([1.02, .98], gap="large")
    with col_left:
        uploaded = st.file_uploader("Pilih gambar ikan (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"], key="fish_upload")
        model_name = st.selectbox("Pilih model klasifikasi", MODELS, index=0)
        complete, paths = checkpoint_status(model_name)
        if complete:
            st.success(f"5/5 checkpoint {model_name} tersedia dari Hugging Face.")
        else:
            st.error("Checkpoint model belum dapat dimuat.")
            if st.session_state.get("checkpoint_error"):
                st.caption(st.session_state["checkpoint_error"])
        st.caption("Inferensi menggunakan horizontal-flip TTA dan rata-rata probabilitas dari lima fold.")
        if uploaded:
            try:
                preview = _prepare_image(uploaded)
                st.image(preview, caption="Citra setelah orientasi dan square padding", use_container_width=True)
            except Exception as e:
                st.error(f"Gambar tidak dapat dibaca: {e}")
                preview = None
        else:
            preview = None
            st.markdown('<div class="surface"><h3>📷 Area unggah citra</h3><p class="small">Unggah foto salah satu kelas ikan penelitian: Kembung, Malaja, Putih, atau Tongkol.</p></div>', unsafe_allow_html=True)
        run_prediction = st.button("🔍 Analisis gambar", type="primary", use_container_width=True, disabled=(preview is None or not complete))
    with col_right:
        st.markdown('<div class="surface"><span class="model-tag">PREDICTION PANEL</span><h3 style="margin-top:.7rem">Hasil klasifikasi</h3><p class="small">Hasil prediksi kelas, confidence score, dan distribusi probabilitas akan muncul di sini.</p></div>', unsafe_allow_html=True)
        if run_prediction and preview is not None:
            progress = st.progress(0, text="Menyiapkan model...")
            try:
                probs, fold_probs = predict_ensemble(model_name, preview, progress)
                progress.empty()
                best_idx = int(torch.argmax(probs).item())
                confidence = float(probs[best_idx].item())
                predicted_class = CLASSES[best_idx]
                st.markdown(f'''<div class="surface" style="margin-top:1rem"><div class="eyebrow">PREDIKSI MODEL</div><div style="font-family:Manrope,sans-serif;font-size:2rem;font-weight:800;color:#087E83">{predicted_class}</div><div class="small">Model: {model_name} · Ensemble 5-fold + TTA</div><div style="font-size:1.6rem;font-weight:800;color:#17394B;margin-top:.55rem">{confidence*100:.2f}%</div><div class="small">Confidence score</div></div>''', unsafe_allow_html=True)
                if confidence < 0.60:
                    st.warning("Confidence di bawah 60%. Sistem menandai hasil ini sebagai prediksi yang belum meyakinkan. Periksa kualitas citra dan kesesuaian kelas.")
                else:
                    st.success("Confidence mencapai atau melebihi ambang 60%.")
                prob_df = pd.DataFrame({"Kelas": CLASSES, "Probabilitas (%)": (probs.numpy() * 100).round(3)})
                fig = px.bar(prob_df, x="Probabilitas (%)", y="Kelas", orientation="h", text="Probabilitas (%)", color="Kelas", color_discrete_sequence=["#087E83", "#54A6A4", "#9BC9C6", "#B9D8D5"])
                fig.update_traces(texttemplate="%{x:.2f}%", textposition="outside")
                fig.update_layout(template="plotly_dark", height=300, showlegend=False, xaxis_range=[0, 110], margin=dict(l=10,r=30,t=15,b=10), yaxis_title="", xaxis_title="Probabilitas (%)")
                st.markdown("#### Probabilitas setiap kelas")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(prob_df.sort_values("Probabilitas (%)", ascending=False), use_container_width=True, hide_index=True)
                with st.expander("Lihat probabilitas setiap fold"):
                    fold_df = pd.DataFrame(fold_probs.numpy() * 100, columns=CLASSES, index=[f"Fold {i}" for i in range(1,6)])
                    st.dataframe(fold_df.round(3), use_container_width=True)
            except Exception as e:
                progress.empty()
                st.error("Prediksi gagal dijalankan. Periksa kesesuaian checkpoint, versi timm, dan dependensi.")
                st.exception(e)
        else:
            st.info("Pilih gambar, pilih model, lalu tekan **Analisis gambar** untuk menjalankan prediksi.")
    st.markdown('<div class="callout">Catatan: model hanya mengenali empat kelas yang dipelajari. Jika gambar berasal dari kelas lain (misalnya ikan pari), sistem tetap dapat mengeluarkan skor untuk empat kelas tersebut; skor itu tidak berarti ikan tersebut benar-benar termasuk salah satu kelas penelitian.</div>', unsafe_allow_html=True)

# ---------- METHODS ----------
else:
    page_heading("05 / RESEARCH NOTES", "Metodologi penelitian", "Ringkasan konfigurasi eksperimen dan definisi komponen sistem.")
    a,b = st.columns(2)
    with a:
        st.markdown('<div class="surface"><h3>Tujuan analisis</h3><p class="small">Menganalisis pengaruh ukuran patch pada ViT-B/16 dan ViT-B/32 terhadap akurasi klasifikasi jenis ikan, dengan ResNet-50 sebagai model pembanding.</p></div>',unsafe_allow_html=True)
        st.markdown('<div class="surface" style="margin-top:1rem"><h3>Kelas klasifikasi</h3><p class="small">Kembung · Malaja · Putih · Tongkol</p></div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="surface"><h3>Konfigurasi dari notebook</h3><ul class="small"><li>Ukuran input: 224 × 224</li><li>Validasi: 5-fold</li><li>Test-time augmentation: horizontal flip</li><li>Ambang prediksi ragu: 0,60</li></ul></div>',unsafe_allow_html=True)
        st.markdown('<div class="surface" style="margin-top:1rem"><h3>Catatan interpretasi</h3><p class="small">Akurasi perlu dibaca bersama presisi, recall, F1-score, variasi fold, confusion matrix, dan uji statistik.</p></div>',unsafe_allow_html=True)

st.divider()
st.caption("FishVision · Prediksi memakai checkpoint pelatihan asli, ensemble lima fold, dan TTA horizontal flip. Metrik evaluasi dibaca dari file hasil eksperimen di folder data.")
