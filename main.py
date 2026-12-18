from pathlib import Path
import pandas as pd
import time

from engine import naive_string, rabin_karp
from preprocessing import preprocessing
from evaluasi import evaluasi

PATH = Path("datasets")
ABUSIVE = pd.read_csv(PATH / "abusive.csv", encoding="utf-8", header=None)[0].dropna().astype(str).tolist()
DATASET = pd.read_csv(PATH / "data.csv", encoding="utf-8")


def persiapkan_data(dataset, abusive):
    # 1. Bersihkan daftar kata kasar (kamus)
    if abusive and abusive[0].strip().lower() == "abusive":
        abusive = abusive[1:]

    clean_abusive = list({p.strip().lower() for p in abusive if p.strip()})
    patterns = list({f" {p.strip().lower()} " for p in abusive if p.strip()})

    # 2. Ambil hanya kolom 'Tweet' dan 'HS', buang baris yang kosong
    data_clean = dataset[["Tweet", "HS"]].dropna().reset_index(drop=True).copy()

    # 3. Preprocessing khusus pada kolom 'Tweet'
    prep = preprocessing()
    data_clean["Tweet"] = data_clean["Tweet"].apply(prep.clean_karakter).apply(prep.slang_cleaned)

    # 4. Ambil Series kolom 'Tweet' untuk kebutuhan loop benchmark
    text_tweet = data_clean["Tweet"]

    # 5. Generate Rabin-Karp index
    rk_index = rabin_karp.rabin_index(clean_abusive)

    return data_clean, text_tweet, clean_abusive, patterns, rk_index


# Panggil fungsi persiapan data
data_clean, text_tweet, clean_abusive, patterns, rk_index = persiapkan_data(DATASET, ABUSIVE)

# Benchmark Naive String Matching
start_naive = time.perf_counter()
naive_results = []
for t in text_tweet:
    pencari = naive_string(pattern=clean_abusive, text=t)
    hasil = pencari.search()
    naive_results.append(hasil)

time_naive = time.perf_counter() - start_naive

# Benchmark Rabin-Karp
start_rk = time.perf_counter()
rk_results = []
for t in text_tweet:
    rk_result = rabin_karp.rabin_karp_multi(t, rk_index)
    rk_results.append(rk_result)

time_rk = time.perf_counter() - start_rk

print(f"Jumlah kata kamus = {len(patterns)}")
print(f"Jumlah tweet = {len(text_tweet)}")
print(f"Jumlah hasil naive = {len(naive_results)}")
print(f"Jumlah hasil rk = {len(rk_results)}")
print(f"waktu naive = {time_naive:.4f} detik")
print(f"waktu rk = {time_rk:.10f} detik")

# Ringkasan deteksi
naive_detected = sum(1 for res in naive_results if res)
naive_clean = len(naive_results) - naive_detected

rk_detected = sum(1 for res in rk_results if res)
rk_clean = len(rk_results) - rk_detected

print("\n Ringkasan Hasil Deteksi ")
print(f"Naive      -> Terdeteksi Kasar: {naive_detected} | Bersih: {naive_clean}")
print(f"Rabin-Karp -> Terdeteksi Kasar: {rk_detected} | Bersih: {rk_clean}")

# Evaluasi akurasi (menggunakan data_clean yg sdh dibersihkan)
hasil_naive = evaluasi(data_clean, "Tweet", "HS", clean_abusive, metode = "naive")
hasil_rk = evaluasi(data_clean, "Tweet", "HS", clean_abusive, metode = "rk")

print("\n" + "-" * 80)
print("                 TABEL HASIL EVALUASI ALGORITMA")
print("-" * 80)

tabel_evaluasi = pd.DataFrame([
    {
        "Algoritma": "Naive",
        "Data": hasil_naive["Total Data"],
        "Cocok": hasil_naive["Cocok"],
        "Akurasi (%)": hasil_naive["Akurasi keseluruhan (%)"],
        "Terdeteksi": hasil_naive["Total terdeteksi (prediksi = 1 / hatespeech)"],
        "Benar": hasil_naive["Terdeteksi dan aslinya memang 1 / hatespeech"],
        "Precision (%)": hasil_naive["Ketepatan deteksi / precision (%)"],
        "Waktu (s)": round(time_naive, 4)
    },
    {
        "Algoritma": "Rabin-Karp",
        "Data": hasil_rk["Total Data"],
        "Cocok": hasil_rk["Cocok"],
        "Akurasi (%)": hasil_rk["Akurasi keseluruhan (%)"],
        "Terdeteksi": hasil_rk["Total terdeteksi (prediksi = 1 / hatespeech)"],
        "Benar": hasil_rk["Terdeteksi dan aslinya memang 1 / hatespeech"],
        "Precision (%)": hasil_rk["Ketepatan deteksi / precision (%)"],
        "Waktu (s)": round(time_rk, 4)
    }
])

print(tabel_evaluasi.to_string(index=False))
print("-" * 80)