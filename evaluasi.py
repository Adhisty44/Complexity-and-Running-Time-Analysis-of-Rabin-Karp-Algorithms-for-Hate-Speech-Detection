import pandas as pd
from engine import naive_string, rabin_karp


def ubah_label_ke_angka(nilai):
    if pd.isna(nilai):
        return 0
    teks = str(nilai).strip().lower()
    if teks in {"1", "hs", "hate speech", "hatespeech", "true", "ya", "yes", "abusive"}:
        return 1
    return 0


def _bersihkan_daftar_kata(daftar_abusive):
    if isinstance(daftar_abusive, dict):
        kata_set = set()
        for val in daftar_abusive.values():
            kata_set.update(val[2])
        return list(kata_set)
    return [
        str(kata).strip().lower()
        for kata in daftar_abusive
        if not pd.isna(kata) and str(kata).strip()
    ]


def prediksi_naive_per_teks(teks, pola_bersih):
    teks_cek = "" if pd.isna(teks) else str(teks).lower()
    return 1 if len(naive_string(pola_bersih, teks_cek).search()) > 0 else 0


def _ringkas_metrik(y_true_list, y_pred_list):
    total_hs = 0
    cocok_hs = 0

    for y_true, y_pred in zip(y_true_list, y_pred_list):
        if y_true == 1:
            total_hs += 1
            if y_pred == 1:
                cocok_hs += 1

    akurasi_hs = (cocok_hs / total_hs * 100) if total_hs > 0 else 0.0

    return {
        "total_data": len(y_true_list),
        "total_label_1_hs": total_hs,
        "terdeteksi_cocok": cocok_hs,
        "akurasi_persen": round(akurasi_hs, 2),
    }


def hitung_akurasi_naive(df, kolom_teks, kolom_label, daftar_abusive):
    pola_bersih = _bersihkan_daftar_kata(daftar_abusive)
    y_true_list = [ubah_label_ke_angka(val) for val in df[kolom_label]]
    y_pred_list = [prediksi_naive_per_teks(val, pola_bersih) for val in df[kolom_teks]]
    return _ringkas_metrik(y_true_list, y_pred_list)


def hitung_akurasi_rk(df, kolom_teks, kolom_label, daftar_abusive):
    pola_bersih = _bersihkan_daftar_kata(daftar_abusive)
    rk_index = rabin_karp.rabin_index(pola_bersih)
    y_true_list = [ubah_label_ke_angka(val) for val in df[kolom_label]]
    y_pred_list = [
        1 if rabin_karp.rabin_karp_multi("" if pd.isna(val) else str(val).lower(), rk_index) == 1 else 0
        for val in df[kolom_teks]
    ]
    return _ringkas_metrik(y_true_list, y_pred_list)