from pathlib import Path
import time
import pandas as pd
import streamlit as st

from engine import naive_string, rabin_karp
from evaluasi import hitung_akurasi_naive, hitung_akurasi_rk
from preprocessing import preprocessing

# ==========================================================
# KONFIGURASI EKSTERNAL, PEMUATAN DATA, & FUNGSI PEMANGGILAN
# ==========================================================
PATH_DATASETS = Path("datasets")
PATH_ABUSIVE = PATH_DATASETS / "abusive.csv"
PATH_DATA = PATH_DATASETS / "data.csv"

# 1. Muat & bersihkan kamus kata kasar
raw_abusive = (pd.read_csv(PATH_ABUSIVE, encoding="utf-8", header=None)[0].dropna().astype(str).tolist())

if raw_abusive and raw_abusive[0].strip().lower() == "abusive":
    raw_abusive = raw_abusive[1:]

CLEAN_ABUSIVE = list({p.strip().lower() for p in raw_abusive if p.strip()})

# 2. Inisialisasi preprocessor & index Rabin-Karp
PREP = preprocessing()
RK_INDEX = rabin_karp.rabin_index(CLEAN_ABUSIVE)


# 3. Fungsi pembantu pemanggilan modul eksternal (engine, preprocessing, evaluasi)
def bersihkan_teks(teks):
    return PREP.slang_cleaned(PREP.clean_karakter(teks))


def jalankan_naive(daftar_teks):
    kata_terdeteksi = []
    jumlah_tweet_kasar = 0
    mulai = time.perf_counter()

    for t in daftar_teks:
        res = naive_string(pattern=CLEAN_ABUSIVE, text=t).search()
        if res:
            jumlah_tweet_kasar += 1
            if isinstance(res, dict):
                kata_terdeteksi.extend(res.keys())
            elif isinstance(res, (list, tuple, set)):
                for item in res:
                    kata_terdeteksi.append(
                        item[0] if isinstance(item, tuple) else item
                    )
            else:
                kata_terdeteksi.append(res)

    durasi = time.perf_counter() - mulai
    return kata_terdeteksi, jumlah_tweet_kasar, durasi


def jalankan_rabin_karp(daftar_teks):
    kata_terdeteksi = []
    jumlah_tweet_kasar = 0
    mulai = time.perf_counter()

    for t in daftar_teks:
        res = rabin_karp.rabin_karp_multi(t, RK_INDEX)
        if res:
            jumlah_tweet_kasar += 1
            if isinstance(res, dict):
                kata_terdeteksi.extend(res.keys())
            elif isinstance(res, (list, tuple, set)):
                for item in res:
                    kata_terdeteksi.append(
                        item[0] if isinstance(item, tuple) else item
                    )
            else:
                kata_terdeteksi.append(res)

    durasi = time.perf_counter() - mulai
    return kata_terdeteksi, jumlah_tweet_kasar, durasi


def jalankan_evaluasi_dataset():
    dataset = pd.read_csv(PATH_DATA, encoding="utf-8")
    data_clean = dataset[["Tweet", "HS"]].dropna().reset_index(drop=True).copy()
    data_clean["Tweet"] = data_clean["Tweet"].apply(bersihkan_teks)

    _, _, durasi_naive = jalankan_naive(data_clean["Tweet"])
    _, _, durasi_rk = jalankan_rabin_karp(data_clean["Tweet"])

    eval_naive = hitung_akurasi_naive(data_clean, "Tweet", "HS", CLEAN_ABUSIVE)
    eval_rk = hitung_akurasi_rk(data_clean, "Tweet", "HS", RK_INDEX)

    return {
        "durasi_naive": durasi_naive,
        "durasi_rk": durasi_rk,
        "eval_naive": eval_naive,
        "eval_rk": eval_rk,
    }


# ==============================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================
st.set_page_config(page_title="Deteksi Hate Speech", page_icon="🔍", layout="wide")

st.title("🔍 DETEKSI HATE SPEECH")
st.caption("Perbandingan Algoritma Naive / Linear dan Rabin-Karp")
st.divider()

# ==============================
# INPUT DATA
# ==============================
st.subheader("📝 Input Data")

uploaded_file = st.file_uploader("Upload file TXT atau CSV", type=["txt", "csv"])

input_text = ""
df_csv = None

if uploaded_file is not None:
    if uploaded_file.name.endswith(".txt"):
        input_text = uploaded_file.read().decode("utf-8", errors="replace")

    elif uploaded_file.name.endswith(".csv"):
        try:
            df_csv = pd.read_csv(uploaded_file)
            st.success("File CSV berhasil dibaca!")
            st.write("Jumlah baris:", len(df_csv))
            st.write("Kolom:", list(df_csv.columns))
            st.dataframe(df_csv, use_container_width=True)
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")

input_text = st.text_area(
    "Masukkan komentar yang ingin diperiksa:",
    value=input_text,
    height=150,
    placeholder="Ketik komentar di sini...",
)

# ==============================
# PILIH ALGORITMA
# ==============================
st.subheader("⚙️ Metode Deteksi")

method = st.selectbox(
    "Pilih algoritma:", ["Naive / Linear", "Rabin-Karp", "Kedua Algoritma"]
)

# ==============================
# TOMBOL DETEKSI
# ==============================
naive_result = []
rk_result = []
naive_count = 0
rk_count = 0
time_naive = None
time_rk = None
status_teks = ""

if st.button("🔍 MULAI DETEKSI", use_container_width=True):
    if df_csv is not None and "Tweet" in df_csv.columns:
        daftar_teks = (
            df_csv["Tweet"].dropna().astype(str).apply(bersihkan_teks).tolist()
        )
        status_teks = f"Batch CSV ({len(daftar_teks)} baris)"
    elif input_text.strip():
        teks_bersih = bersihkan_teks(input_text)
        daftar_teks = [teks_bersih]
        status_teks = f"Teks bersih: `{teks_bersih}`"
    else:
        daftar_teks = []
        st.warning("Masukkan komentar terlebih dahulu!")

    if daftar_teks:
        if method in ["Naive / Linear", "Kedua Algoritma"]:
            naive_result, naive_count, time_naive = jalankan_naive(daftar_teks)

        if method in ["Rabin-Karp", "Kedua Algoritma"]:
            rk_result, rk_count, time_rk = jalankan_rabin_karp(daftar_teks)

# ==============================
# HASIL DETEKSI
# ==============================
st.divider()
st.subheader("📋 Hasil Deteksi")

if time_naive is not None or time_rk is not None:
    st.write(status_teks)

    if time_naive is not None:
        if naive_count > 0:
            st.error(
                f"🚨 **[Naive / Linear]** Terdeteksi hate speech pada **{naive_count}** dari {len(daftar_teks)} teks (total kecocokan pola: {len(naive_result)})."
            )
        else:
            st.success("✅ **[Naive / Linear]** Tidak ditemukan hate speech.")

    if time_rk is not None:
        if rk_count > 0:
            st.error(
                f"🚨 **[Rabin-Karp]** Terdeteksi hate speech pada **{rk_count}** dari {len(daftar_teks)} teks."
            )
        else:
            st.success("✅ **[Rabin-Karp]** Tidak ditemukan hate speech.")
else:
    st.info("Hasil deteksi akan ditampilkan setelah menekan tombol MULAI DETEKSI.")

# ==============================
# RUNNING TIME & PERBANDINGAN
# ==============================
st.subheader("⏱️ Running Time")
col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Naive / Linear",
        f"{time_naive:.6f} detik" if time_naive is not None else "Belum dijalankan",
    )

with col2:
    st.metric(
        "Rabin-Karp",
        f"{time_rk:.6f} detik" if time_rk is not None else "Belum dijalankan",
    )

st.subheader("📊 Perbandingan Algoritma")

comparison = pd.DataFrame({
    "Algoritma": ["Naive / Linear", "Rabin-Karp"],
    "Running Time": [
        f"{time_naive:.6f} detik" if time_naive is not None else "-",
        f"{time_rk:.6f} detik" if time_rk is not None else "-",
    ],
    "Jumlah Tweet Terdeteksi": [
        naive_count if time_naive is not None else "-",
        rk_count if time_rk is not None else "-",
    ],
})

st.dataframe(comparison, use_container_width=True, hide_index=True)

# ==============================
# EVALUASI
# ==============================
st.divider()
st.subheader("📈 Evaluasi Algoritma")

if st.button("EVALUASI ALGORITMA", use_container_width=True):
    with st.spinner("Membaca data.csv dan menghitung evaluasi..."):
        hasil_eval = jalankan_evaluasi_dataset()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Naive / Linear")
            st.write(f"Waktu Benchmark: `{hasil_eval['durasi_naive']:.4f} detik`")
            st.write(hasil_eval["eval_naive"])
        with c2:
            st.markdown("#### Rabin-Karp")
            st.write(f"Waktu Benchmark: `{hasil_eval['durasi_rk']:.10f} detik`")
            st.write(hasil_eval["eval_rk"])

st.caption("Proyek Deteksi Hate Speech | Naive / Linear vs Rabin-Karp")