from pathlib import Path
import time
import re
import html
import pandas as pd
import streamlit as st

from engine import naive_string, rabin_karp
from preprocessing import preprocessing


# KONFIGURASI
st.set_page_config(
    page_title="Hate Speech Detection",
    page_icon="🛡️",
    layout="wide"
)

PATH_DATASETS = Path("datasets")
PATH_ABUSIVE = PATH_DATASETS / "abusive.csv"
PATH_DATA = PATH_DATASETS / "data.csv"


# STYLE
st.markdown("""
<style>
:root {
    --navy: #142b4a;
    --blue: #2563eb;
    --light: #f4f7fc;
}

.stApp {
    background-color: var(--light);
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #142b4a, #24518a);
}

[data-testid="stSidebar"] * {
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 650;
    padding: 10px 18px;
}

.stButton > button[kind="primary"] {
    background: #2563eb;
    color: white;
    border: none;
}

.stTextArea textarea {
    border-radius: 12px;
}

.header-box {
    background: linear-gradient(115deg, #142b4a, #2563eb);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 20px;
}

.header-title {
    font-size: 30px;
    font-weight: 800;
}

.header-subtitle {
    font-size: 14px;
    opacity: 0.9;
    margin-top: 8px;
}

h1, h2, h3 {
    color: #142b4a;
}

div[data-testid="stExpander"] {
    background: white;
    border-radius: 12px;
}

.small-note {
    color: #64748b;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# MEMUAT KAMUS
if not PATH_ABUSIVE.exists():
    st.error("File datasets/abusive.csv tidak ditemukan.")
    st.stop()

raw_abusive = (
    pd.read_csv(PATH_ABUSIVE, encoding="utf-8", header=None)[0]
    .dropna()
    .astype(str)
    .tolist()
)

if raw_abusive and raw_abusive[0].strip().lower() == "abusive":
    raw_abusive = raw_abusive[1:]

CLEAN_ABUSIVE = list({
    kata.strip().lower()
    for kata in raw_abusive
    if kata.strip()
})

PREP = preprocessing()
RK_INDEX = rabin_karp.rabin_index(CLEAN_ABUSIVE)


# PREPROCESSING
def bersihkan_teks(teks):
    return PREP.slang_cleaned(
        PREP.clean_karakter(str(teks))
    )


# MENDETEKSI KATA DARI KAMUS
def cari_kata_terdeteksi(teks):
    return [
        kata for kata in CLEAN_ABUSIVE
        if kata and kata in teks
    ]


# ALGORITMA NAIVE
def jalankan_naive(daftar_teks):
    kata_terdeteksi = []
    jumlah_tweet = 0
    detail = []

    mulai = time.perf_counter()

    for teks in daftar_teks:
        hasil = naive_string(
            pattern=CLEAN_ABUSIVE,
            text=teks
        ).search()

        if hasil:
            kata = cari_kata_terdeteksi(teks)

            if kata:
                jumlah_tweet += 1
                kata_terdeteksi.extend(kata)

                detail.append({
                    "Teks": teks,
                    "Kata terdeteksi": ", ".join(kata)
                })

    durasi = time.perf_counter() - mulai

    return kata_terdeteksi, jumlah_tweet, durasi, detail


# ALGORITMA RABIN-KARP
def jalankan_rabin_karp(daftar_teks):
    kata_terdeteksi = []
    jumlah_tweet = 0
    detail = []

    mulai = time.perf_counter()

    for teks in daftar_teks:
        hasil = rabin_karp.rabin_karp_multi(
            teks,
            RK_INDEX
        )

        if hasil:
            kata = cari_kata_terdeteksi(teks)

            if kata:
                jumlah_tweet += 1
                kata_terdeteksi.extend(kata)

                detail.append({
                    "Teks": teks,
                    "Kata terdeteksi": ", ".join(kata)
                })

    durasi = time.perf_counter() - mulai

    return kata_terdeteksi, jumlah_tweet, durasi, detail


# HIGHLIGHT KATA KASAR
def tampilkan_teks_dengan_highlight(teks):
    pola_kata = sorted(
        CLEAN_ABUSIVE,
        key=len,
        reverse=True
    )

    pola_kata = [
        re.escape(kata)
        for kata in pola_kata if kata
    ]

    if not pola_kata:
        st.write(teks)
        return

    pola = re.compile(
        "|".join(pola_kata),
        flags=re.IGNORECASE
    )

    bagian = []
    posisi = 0

    for cocok in pola.finditer(teks):
        bagian.append(
            html.escape(teks[posisi:cocok.start()])
        )

        bagian.append(
            '<mark style="background:#ef4444;color:white;'
            'padding:3px 6px;border-radius:5px;font-weight:bold;">'
            + html.escape(cocok.group())
            + '</mark>'
        )

        posisi = cocok.end()

    bagian.append(html.escape(teks[posisi:]))

    st.markdown(
        '<div style="background:white;padding:14px;'
        'border:1px solid #e2e8f0;border-radius:10px;'
        'line-height:2;">'
        + "".join(bagian)
        + '</div>',
        unsafe_allow_html=True
    )


# FUNGSI EVALUASI (DIPINDAHKAN LANGSUNG KE APP.PY)
def evaluasi(df, kolom_teks, kolom_label, daftar_abusive, metode="rk"):
    pola_bersih = [
        str(kata).strip().lower()
        for kata in daftar_abusive
        if not pd.isna(kata) and str(kata).strip()
    ]

    rk_index = (
        rabin_karp.rabin_index(pola_bersih)
        if metode == "rk"
        else None
    )

    total_data = len(df)
    jumlah_benar = 0
    total_terdeteksi = 0
    terdeteksi_benar = 0

    for _, row in df.iterrows():
        teks = (
            ""
            if pd.isna(row[kolom_teks])
            else str(row[kolom_teks]).lower()
        )

        label_asli = 1 if row[kolom_label] == 1 else 0

        if metode == "naive":
            hasil = naive_string(pola_bersih, teks).search()
            prediksi = 1 if hasil else 0
        else:
            prediksi = rabin_karp.rabin_karp_multi(teks, rk_index)

        if prediksi == label_asli:
            jumlah_benar += 1

        if prediksi == 1:
            total_terdeteksi += 1
            if label_asli == 1:
                terdeteksi_benar += 1

    akurasi = (
        jumlah_benar / total_data * 100
        if total_data > 0 else 0
    )
    precision = (
        terdeteksi_benar / total_terdeteksi * 100
        if total_terdeteksi > 0 else 0
    )

    return {
        "Metode": metode.upper(),
        "Total Data": total_data,
        "Cocok": jumlah_benar,
        "Akurasi keseluruhan (%)": round(akurasi, 2),
        "Total terdeteksi (prediksi = 1 / hatespeech)": total_terdeteksi,
        "Terdeteksi dan aslinya memang 1 / hatespeech": terdeteksi_benar,
        "Ketepatan deteksi / precision (%)": round(precision, 2)
    }

    return kata_terdeteksi, jumlah_tweet, durasi, detail


# HIGHLIGHT KATA KASAR
def tampilkan_teks_dengan_highlight(teks):
    pola_kata = sorted(
        CLEAN_ABUSIVE,
        key=len,
        reverse=True
    )

    pola_kata = [
        re.escape(kata)
        for kata in pola_kata if kata
    ]

# EVALUASI DATASET
def jalankan_evaluasi_dataset():
    if not PATH_DATA.exists():
        raise FileNotFoundError(
            "File datasets/data.csv tidak ditemukan."
        )

    dataset = pd.read_csv(
        PATH_DATA,
        encoding="utf-8"
    )

    if not {"Tweet", "HS"}.issubset(dataset.columns):
        raise ValueError(
            "Dataset harus memiliki kolom Tweet dan HS."
        )

    # Mengikuti main.py: gunakan seluruh baris yang memiliki Tweet dan HS.
    data_clean = (
        dataset[["Tweet", "HS"]]
        .dropna()
        .reset_index(drop=True)
        .copy()
    )

    data_clean["Tweet"] = data_clean["Tweet"].apply(
        bersihkan_teks
    )

    mulai = time.perf_counter()
    eval_naive = evaluasi(
        data_clean, "Tweet", "HS", CLEAN_ABUSIVE, metode="naive"
    )
    durasi_naive = time.perf_counter() - mulai

    mulai = time.perf_counter()
    eval_rk = evaluasi(
        data_clean, "Tweet", "HS", CLEAN_ABUSIVE, metode="rk"
    )
    durasi_rk = time.perf_counter() - mulai

    return {
        "durasi_naive": durasi_naive,
        "durasi_rk": durasi_rk,
        "eval_naive": eval_naive,
        "eval_rk": eval_rk,
        "jumlah_data": len(data_clean)
    }


# SIDEBAR
st.sidebar.markdown("# 🛡️ HATE SPEECH")
st.sidebar.caption("TEXT ANALYSIS SYSTEM")
st.sidebar.divider()

st.sidebar.markdown("### ⚙️ Pengaturan Deteksi")

method = st.sidebar.radio(
    "Pilih Algoritma",
    [
        "Naive / Linear",
        "Rabin-Karp",
        "Kedua Algoritma"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### 📚 Informasi Sistem")
st.sidebar.write("🔹 Naive String Matching")
st.sidebar.write("🔹 Rabin-Karp Algorithm")
st.sidebar.write("🔹 Text Preprocessing")
st.sidebar.write("🔹 Abusive Word Dictionary")

st.sidebar.divider()
st.sidebar.caption("Proyek UAS Desain dan Analisis Algoritma")
st.sidebar.caption("S1 Kecerdasan Artifisial | UNESA")


# HEADER
st.markdown("""
<div class="header-box">
    <div style="font-size:13px;letter-spacing:2px;font-weight:700;">
        TEXT ANALYSIS • STRING MATCHING
    </div>
    <div class="header-title">
        🛡️ Hate Speech Detection
    </div>
    <div class="header-subtitle">
        Sistem deteksi kata kasar menggunakan perbandingan
        algoritma Naive String Matching dan Rabin-Karp.
    </div>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Sistem mendeteksi kata berdasarkan kamus abusive. "
    "Hasil merupakan penyaringan awal dan belum memahami konteks kalimat."
)


# TAB MENU
tab_cek, tab_perbandingan, tab_evaluasi, tab_info = st.tabs([
    "🔍 Deteksi Teks",
    "📊 Perbandingan",
    "📈 Evaluasi",
    "📚 Informasi Sistem"
])


# TAB 1: DETEKSI TEKS
with tab_cek:
    st.subheader("📝 Input Data")

    uploaded_file = st.file_uploader(
        "Upload file TXT atau CSV",
        type=["txt", "csv"]
    )

    input_text = ""
    df_csv = None

    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith(".txt"):
            input_text = uploaded_file.read().decode(
                "utf-8",
                errors="replace"
            )

        elif uploaded_file.name.lower().endswith(".csv"):
            try:
                df_csv = pd.read_csv(uploaded_file)
                st.success("File CSV berhasil dibaca.")

                c1, c2 = st.columns(2)
                c1.metric("Jumlah Baris", len(df_csv))
                c2.metric("Jumlah Kolom", len(df_csv.columns))

                st.dataframe(
                    df_csv.head(10),
                    width="stretch"
                )

                if "Tweet" not in df_csv.columns:
                    st.warning(
                        "CSV tidak memiliki kolom Tweet. "
                        "Silakan masukkan teks secara manual."
                    )
                    df_csv = None

            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")
                df_csv = None

    input_text = st.text_area(
        "Masukkan komentar yang ingin diperiksa:",
        value=input_text,
        height=150,
        placeholder="Contoh: Kamu anjing banget, jangan begitu!"
    )

    st.info(f"Algoritma aktif: **{method}**")

    if st.button(
        "🔍 MULAI DETEKSI",
        type="primary",
        use_container_width=True
    ):
        if df_csv is not None:
            daftar_teks = (
                df_csv["Tweet"]
                .dropna()
                .astype(str)
                .apply(bersihkan_teks)
                .tolist()
            )
            status_teks = f"Batch CSV ({len(daftar_teks)} baris)"

        elif input_text.strip():
            daftar_teks = [bersihkan_teks(input_text)]
            status_teks = daftar_teks[0]

        else:
            daftar_teks = []
            status_teks = ""
            st.warning(
                "Masukkan komentar atau upload file terlebih dahulu."
            )

        if daftar_teks:
            hasil = {
                "naive_result": [],
                "rk_result": [],
                "naive_detail": [],
                "rk_detail": [],
                "naive_count": 0,
                "rk_count": 0,
                "time_naive": None,
                "time_rk": None,
                "jumlah_data": len(daftar_teks),
                "status_teks": status_teks
            }

            if method in [
                "Naive / Linear",
                "Kedua Algoritma"
            ]:
                (
                    hasil["naive_result"],
                    hasil["naive_count"],
                    hasil["time_naive"],
                    hasil["naive_detail"]
                ) = jalankan_naive(daftar_teks)

            if method in [
                "Rabin-Karp",
                "Kedua Algoritma"
            ]:
                (
                    hasil["rk_result"],
                    hasil["rk_count"],
                    hasil["time_rk"],
                    hasil["rk_detail"]
                ) = jalankan_rabin_karp(daftar_teks)

            st.session_state["hasil_deteksi"] = hasil

    # HASIL DETEKSI
    if "hasil_deteksi" in st.session_state:
        hasil = st.session_state["hasil_deteksi"]

        st.divider()
        st.subheader("📋 Hasil Deteksi")

        st.caption(
            f"Data yang diperiksa: {hasil['jumlah_data']} teks"
        )

        col1, col2, col3 = st.columns(3)

        if hasil["time_naive"] is not None:
            col1.metric(
                "Naive Terdeteksi",
                hasil["naive_count"]
            )

        if hasil["time_rk"] is not None:
            col2.metric(
                "Rabin-Karp Terdeteksi",
                hasil["rk_count"]
            )

        semua_kata = (
            hasil["naive_result"] + hasil["rk_result"]
        )

        col3.metric(
            "Kata Berbeda Ditemukan",
            len(set(semua_kata))
        )

        if hasil["time_naive"] is not None:
            if hasil["naive_count"] > 0:
                st.error(
                    f"Naive / Linear mendeteksi "
                    f"{hasil['naive_count']} teks yang mengandung kata abusive."
                )
                st.write(
                    "**Kata ditemukan:** "
                    + ", ".join(sorted(set(hasil["naive_result"])))
                )
            else:
                st.success(
                    "Naive / Linear tidak menemukan kata abusive."
                )

        if hasil["time_rk"] is not None:
            if hasil["rk_count"] > 0:
                st.error(
                    f"Rabin-Karp mendeteksi "
                    f"{hasil['rk_count']} teks yang mengandung kata abusive."
                )
                st.write(
                    "**Kata ditemukan:** "
                    + ", ".join(sorted(set(hasil["rk_result"])))
                )
            else:
                st.success(
                    "Rabin-Karp tidak menemukan kata abusive."
                )

        st.divider()
        st.subheader("🔎 Detail Kata yang Terdeteksi")

        def tampilkan_detail(judul, detail):
            with st.expander(judul, expanded=True):
                if not detail:
                    st.success(
                        "Tidak ditemukan kata dari kamus abusive."
                    )
                    return

                for nomor, item in enumerate(detail, start=1):
                    st.markdown(f"**Teks ke-{nomor}**")
                    st.write(
                        "**Kata terdeteksi:** "
                        + item["Kata terdeteksi"]
                    )
                    tampilkan_teks_dengan_highlight(
                        item["Teks"]
                    )

        if hasil["time_naive"] is not None:
            tampilkan_detail(
                "📌 Detail hasil Naive / Linear",
                hasil["naive_detail"]
            )

        if hasil["time_rk"] is not None:
            tampilkan_detail(
                "📌 Detail hasil Rabin-Karp",
                hasil["rk_detail"]
            )


# TAB 2: PERBANDINGAN
with tab_perbandingan:
    st.subheader("⏱️ Running Time")

    if "hasil_deteksi" not in st.session_state:
        st.info(
            "Jalankan deteksi terlebih dahulu untuk melihat perbandingan."
        )

    else:
        hasil = st.session_state["hasil_deteksi"]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Naive / Linear",
                (
                    f"{hasil['time_naive']:.8f} detik"
                    if hasil["time_naive"] is not None
                    else "Tidak dijalankan"
                )
            )

        with col2:
            st.metric(
                "Rabin-Karp",
                (
                    f"{hasil['time_rk']:.8f} detik"
                    if hasil["time_rk"] is not None
                    else "Tidak dijalankan"
                )
            )

        st.divider()
        st.subheader("📊 Analisis Kompleksitas")

        st.markdown(
            "Misalkan **n** adalah panjang teks, **m** panjang pola, "
            "**k** jumlah pola pada kamus, dan **L** jumlah panjang pola "
            "yang berbeda pada kamus."
        )

        kompleksitas = pd.DataFrame({
            "Analisis": [
                "Waktu, kasus rata-rata",
                "Waktu, kasus terburuk",
                "Ruang tambahan"
            ],
            "Naive": [
                "O(n · k) pada praktiknya "
                "(perbandingan biasanya berhenti di karakter pertama)",
                "O(n · m · k)",
                "O(1) di luar daftar hasil"
            ],
            "Rabin-Karp (implementasi ini)": [
                "O(n · L + total panjang kamus)",
                "O(n · m · L) bila banyak hash collision",
                "O(k + n), untuk himpunan hash, "
                "himpunan kata, dan array kode karakter"
            ]
        })

        st.dataframe(
            kompleksitas,
            width="stretch",
            hide_index=True,
            column_config={
                "Analisis": st.column_config.TextColumn(width="medium"),
                "Naive": st.column_config.TextColumn(width="large"),
                "Rabin-Karp (implementasi ini)": st.column_config.TextColumn(width="large")
            }
        )

        st.info(
            "Karena pola dikelompokkan berdasarkan panjangnya, Rabin-Karp "
            "melakukan satu kali pemindaian teks untuk setiap panjang pola "
            "yang berbeda. Pada setiap posisi, hash digunakan untuk menyaring "
            "kandidat, lalu kata diverifikasi agar hasilnya tepat. Jika terjadi "
            "banyak hash collision, proses verifikasi dapat menambah waktu."
        )

        st.divider()
        st.subheader("📋 Hasil Pengujian")

        perbandingan = pd.DataFrame({
            "Algoritma": [
                "Naive / Linear",
                "Rabin-Karp"
            ],
            "Running Time": [
                (
                    f"{hasil['time_naive']:.8f} detik"
                    if hasil["time_naive"] is not None else "-"
                ),
                (
                    f"{hasil['time_rk']:.8f} detik"
                    if hasil["time_rk"] is not None else "-"
                )
            ],
            "Tweet Terdeteksi": [
                (
                    hasil["naive_count"]
                    if hasil["time_naive"] is not None else "-"
                ),
                (
                    hasil["rk_count"]
                    if hasil["time_rk"] is not None else "-"
                )
            ]
        })

        st.dataframe(
            perbandingan,
            width="stretch",
            hide_index=True
        )

        if (
            hasil["time_naive"] is not None
            and hasil["time_rk"] is not None
        ):
            st.subheader("💡 Kesimpulan")

            if hasil["time_naive"] < hasil["time_rk"]:
                st.success(
                    "Naive / Linear lebih cepat pada pengujian ini."
                )
            elif hasil["time_rk"] < hasil["time_naive"]:
                st.success(
                    "Rabin-Karp lebih cepat pada pengujian ini."
                )
            else:
                st.info(
                    "Kedua algoritma memiliki waktu eksekusi yang sama."
                )

        st.caption(
            "Running time adalah hasil pengukuran aktual, "
            "sedangkan kompleksitas merupakan analisis teoritis."
        )


# TAB 3: EVALUASI
with tab_evaluasi:
    st.subheader("📈 Evaluasi Algoritma")

    st.write(
        "Evaluasi menggunakan datasets/data.csv untuk membandingkan "
        "hasil deteksi dengan label asli pada kolom HS."
    )

    st.info(
        "Pastikan data.csv memiliki kolom Tweet dan HS. "
        "Label HS menggunakan angka 1 untuk hate speech dan 0 untuk bukan hate speech."
    )

    if st.button(
        "📊 MULAI EVALUASI",
        type="primary",
        use_container_width=True
    ):
        try:
            with st.spinner("Sedang membaca dataset dan menghitung evaluasi..."):
                hasil_eval = jalankan_evaluasi_dataset()

            st.success("Evaluasi berhasil diselesaikan!")

            st.metric(
                "Total Data Evaluasi",
                hasil_eval["jumlah_data"]
            )

            col1, col2 = st.columns(2)

            metrik_tampil = [
                "Cocok",
                "Akurasi keseluruhan (%)",
                "Total terdeteksi (prediksi = 1 / hatespeech)",
                "Terdeteksi dan aslinya memang 1 / hatespeech",
                "Ketepatan deteksi / precision (%)"
            ]

            with col1:
                st.markdown("### 🔵 Naive / Linear")
                st.metric(
                    "Running Time",
                    f"{hasil_eval['durasi_naive']:.6f} detik"
                )

                for nama in metrik_tampil:
                    st.metric(nama, hasil_eval["eval_naive"][nama])

            with col2:
                st.markdown("### 🟢 Rabin-Karp")
                st.metric(
                    "Running Time",
                    f"{hasil_eval['durasi_rk']:.6f} detik"
                )

                for nama in metrik_tampil:
                    st.metric(nama, hasil_eval["eval_rk"][nama])

            st.divider()
            st.subheader("📊 Perbandingan Metrik")

            tabel_eval = pd.DataFrame([
                {
                    "Metrik": nama,
                    "Naive": hasil_eval["eval_naive"][nama],
                    "Rabin-Karp": hasil_eval["eval_rk"][nama]
                }
                for nama in metrik_tampil
            ])

            st.dataframe(
                tabel_eval,
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Akurasi keseluruhan = jumlah prediksi yang cocok dengan label asli "
                "dibagi total data. Precision = jumlah prediksi hate speech yang benar "
                "dibagi seluruh data yang diprediksi hate speech."
            )

        except Exception as e:
            st.error(f"Terjadi kesalahan saat evaluasi: {e}")


# TAB 4: INFORMASI SISTEM
with tab_info:
    st.subheader("📚 Informasi Sistem")

    st.markdown("""
    ### 🛡️ Hate Speech Detection

    Aplikasi ini merupakan sistem pendeteksi kata kasar
    menggunakan pendekatan String Matching.

    ### 1. Naive String Matching

    Algoritma Naive melakukan pencocokan pola dengan
    memeriksa setiap kemungkinan posisi karakter pada teks.

    ### 2. Rabin-Karp

    Algoritma Rabin-Karp menggunakan nilai hash untuk
    membantu proses pencocokan pola. Algoritma ini
    memanfaatkan teknik rolling hash.

    ### 3. Text Preprocessing

    Preprocessing digunakan untuk membersihkan teks,
    seperti mengubah huruf menjadi lowercase dan
    melakukan normalisasi kata tidak baku.

    ### 4. Abusive Dictionary

    Sistem menggunakan abusive.csv sebagai kamus
    kata yang menjadi acuan proses deteksi.

    ### 5. Keterbatasan

    Sistem mendeteksi kata berdasarkan pencocokan kamus.
    Sistem belum memahami konteks atau maksud kalimat.
    Oleh karena itu, hasil deteksi masih membutuhkan
    pemeriksaan manusia.
    """)

    col1, col2 = st.columns(2)

    col1.metric(
        "Jumlah Kata dalam Kamus",
        len(CLEAN_ABUSIVE)
    )

    col2.metric(
        "Jumlah Algoritma",
        2
    )


# FOOTER
st.divider()

st.markdown("""
<div style="text-align:center;padding:15px;color:#64748b;">
    <b>Hate Speech Detection System</b><br>
    Naive String Matching vs Rabin-Karp<br>
    S1 Kecerdasan Artifisial | UNESA
</div>
""", unsafe_allow_html=True)
