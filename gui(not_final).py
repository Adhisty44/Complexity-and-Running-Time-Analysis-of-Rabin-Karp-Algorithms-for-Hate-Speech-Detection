import streamlit as st
import pandas as pd
import time

# ==============================
# KONFIGURASI HALAMAN
# ==============================

st.set_page_config(
    page_title="Deteksi Hate Speech",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 DETEKSI HATE SPEECH")
st.caption("Perbandingan Algoritma Naive / Linear dan Rabin-Karp")

st.divider()

# ==============================
# INPUT DATA
# ==============================

st.subheader("📝 Input Data")

uploaded_file = st.file_uploader(
    "Upload file TXT atau CSV",
    type=["txt", "csv"]
)

input_text = ""

if uploaded_file is not None:

    if uploaded_file.name.endswith(".txt"):
        input_text = uploaded_file.read().decode(
            "utf-8",
            errors="replace"
        )

    elif uploaded_file.name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded_file)

            st.success("File CSV berhasil dibaca!")
            st.write("Jumlah baris:", len(df))
            st.write("Kolom:", list(df.columns))
            st.dataframe(df, use_container_width=True)

        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")

input_text = st.text_area(
    "Masukkan komentar yang ingin diperiksa:",
    value=input_text,
    height=150,
    placeholder="Ketik komentar di sini..."
)

# ==============================
# PILIH ALGORITMA
# ==============================

st.subheader("⚙️ Metode Deteksi")

method = st.selectbox(
    "Pilih algoritma:",
    [
        "Naive / Linear",
        "Rabin-Karp",
        "Kedua Algoritma"
    ]
)

# ==============================
# TOMBOL DETEKSI
# ==============================

if st.button("🔍 MULAI DETEKSI", use_container_width=True):

    if not input_text.strip():
        st.warning("Masukkan komentar terlebih dahulu!")

    else:
        st.info(
            "GUI sudah siap. Algoritma akan dihubungkan "
            "setelah engine.py selesai."
        )

# ==============================
# HASIL DETEKSI
# ==============================

st.divider()
st.subheader("📋 Hasil Deteksi")

st.info("Hasil deteksi akan ditampilkan setelah algoritma diintegrasikan.")

# ==============================
# RUNNING TIME
# ==============================

st.subheader("⏱️ Running Time")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Naive / Linear",
        "Belum dijalankan"
    )

with col2:
    st.metric(
        "Rabin-Karp",
        "Belum dijalankan"
    )

# ==============================
# PERBANDINGAN ALGORITMA
# ==============================

st.subheader("📊 Perbandingan Algoritma")

comparison = pd.DataFrame({
    "Algoritma": ["Naive / Linear", "Rabin-Karp"],
    "Running Time": ["-", "-"],
    "Jumlah Operasi": ["-", "-"]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

# ==============================
# EVALUASI
# ==============================

st.divider()
st.subheader("📈 Evaluasi Algoritma")

if st.button("EVALUASI ALGORITMA", use_container_width=True):
    st.info(
        "Evaluasi akan diaktifkan setelah algoritma "
        "dan dataset berlabel diintegrasikan."
    )

st.caption("Proyek Deteksi Hate Speech | Naive / Linear vs Rabin-Karp")