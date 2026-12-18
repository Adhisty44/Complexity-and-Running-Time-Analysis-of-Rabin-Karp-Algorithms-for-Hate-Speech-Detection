import pandas as pd
from engine import naive_string, rabin_karp

    ### evaluasi punya habib WOI WOI WOI WOI WOI INI PUNYA GUEEEEE

def evaluasi(df, kolom_teks, kolom_label, daftar_abusive, metode = "rk") :
    pola_bersih = [
        str(kata).strip().lower()
        for kata in daftar_abusive
        if not pd.isna(kata) and str(kata).strip()
    ]

    rk_index = rabin_karp.rabin_index(pola_bersih) if metode == "rk" else None

    total_data = len(df)
    jumlah_benar = 0    # prediksi == label asli (1==1 / 0==0)
    total_terdeteksi = 0    # berapa baris yang ditebak 1 (hatespeech) oleh algo
    terdeteksi_benar = 0    # ditebak 1 dan emang aslinya 1 

    for idx, row in df.iterrows() :
        teks = "" if pd.isna(row[kolom_teks]) else str(row[kolom_teks]).lower()

        label_asli = 1 if row[kolom_label] == 1 else 0 # kl 1 brrti ketemu HS, kl 0 brrti engga

        if metode == "naive" :
            hasil = naive_string(pola_bersih, teks).search()
            prediksi = 1 if hasil else 0
        else :
            prediksi = rabin_karp.rabin_karp_multi(teks, rk_index)


        if prediksi == label_asli :
            jumlah_benar += 1

        if prediksi == 1 :
            total_terdeteksi += 1
            if label_asli == 1 :
                terdeteksi_benar += 1

    akurasi = (jumlah_benar / total_data * 100) if total_data > 0 else 0
    akurasi_deteksi = (terdeteksi_benar / total_terdeteksi * 100) if total_terdeteksi > 0 else 0

    return {
        "Metode" : metode.upper(),
        "Total Data" : total_data,
        "Cocok" : jumlah_benar,
        "Akurasi keseluruhan (%)" : round(akurasi, 2),
        "Total terdeteksi (prediksi = 1 / hatespeech)" : total_terdeteksi,
        "Terdeteksi dan aslinya memang 1 / hatespeech" : terdeteksi_benar,
        "Ketepatan deteksi / precision (%)" : round(akurasi_deteksi, 2)
    }
