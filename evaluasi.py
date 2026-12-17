import pandas as pd
from engine import naive_string, rabin_karp


def ubah_label_ke_angka(nilai):
    if pd.isna(nilai):
        return 0

    teks = str(nilai).strip().lower()

    if teks in {
        "1", "hs", "hate speech", "hatespeech",
        "true", "ya", "yes", "abusive"
    }:
        return 1

    return 0


def bersihkan_daftar_kata(daftar_abusive):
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

    hasil = naive_string(
        pola_bersih,
        teks_cek
    ).search()

    return 1 if hasil else 0


def hitung_metrik(y_true, y_pred):
    tp = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 1 and b == 1
    )

    tn = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 0 and b == 0
    )

    fp = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 0 and b == 1
    )

    fn = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 1 and b == 0
    )

    total = len(y_true)

    accuracy = (tp + tn) / total * 100 if total else 0
    precision = tp / (tp + fp) * 100 if tp + fp else 0
    recall = tp / (tp + fn) * 100 if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "Total Data": total,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy (%)": round(accuracy, 2),
        "Precision (%)": round(precision, 2),
        "Recall (%)": round(recall, 2),
        "F1-Score (%)": round(f1, 2)
    }


def hitung_akurasi_naive(df, kolom_teks, kolom_label, daftar_abusive):
    pola_bersih = bersihkan_daftar_kata(daftar_abusive)

    y_true = [
        ubah_label_ke_angka(nilai)
        for nilai in df[kolom_label]
    ]

    y_pred = [
        prediksi_naive_per_teks(teks, pola_bersih)
        for teks in df[kolom_teks]
    ]

    return hitung_metrik(y_true, y_pred)


def hitung_akurasi_rk(df, kolom_teks, kolom_label, daftar_abusive):
    pola_bersih = bersihkan_daftar_kata(daftar_abusive)

    rk_index = rabin_karp.rabin_index(pola_bersih)

    y_true = [
        ubah_label_ke_angka(nilai)
        for nilai in df[kolom_label]
    ]

    y_pred = [
        rabin_karp.rabin_karp_multi(
            "" if pd.isna(teks) else str(teks).lower(),
            rk_index
        )
        for teks in df[kolom_teks]
    ]

    return hitung_metrik(y_true, y_pred)