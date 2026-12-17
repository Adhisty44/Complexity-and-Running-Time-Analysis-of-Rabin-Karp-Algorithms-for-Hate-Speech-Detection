# Complexity and Running Time Analysis of Rabin-Karp Algorithms for Hate Speech Detection

Analisis kompleksitas dan *running time* algoritma **Rabin-Karp** dan **Naïve String Matching** untuk mendeteksi kata hate speech / abusive pada teks Twitter (X) berbahasa Indonesia, menggunakan pendekatan *lexicon-based filtering*.

Proyek akhir mata kuliah **Desain dan Analisis Algoritma**, S1 Kecerdasan Artifisial, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya (2026).


---

## Daftar Isi

- [Latar Belakang](#latar-belakang)
- [Fitur](#fitur)
- [Cara Kerja](#cara-kerja)
- [Analisis Kompleksitas](#analisis-kompleksitas)
- [Struktur Proyek](#struktur-proyek)
- [Dataset](#dataset)
- [Instalasi](#instalasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Contoh Hasil](#contoh-hasil)
- [Batasan](#batasan)
- [Tim Pengembang](#tim-pengembang)
- [Sumber dan Referensi](#sumber-dan-referensi)

---

## Latar Belakang

Tingginya volume konten yang dihasilkan pengguna media sosial membuka peluang munculnya kata atau frasa yang mengandung ujaran kebencian. Salah satu cara penyaringan awal adalah *lexicon-based filtering*, yaitu mencocokkan teks dengan kamus kata terlarang. Proses pencocokan ini pada dasarnya adalah masalah **string matching**.

Proyek ini mengimplementasikan dan membandingkan dua algoritma:

| Algoritma | Ide utama |
|---|---|
| **Naïve String Matching** | Membandingkan pola dengan teks karakter demi karakter pada setiap posisi. |
| **Rabin-Karp-Algorithm** | Membandingkan nilai *hash* pola dengan *rolling hash* dari potongan teks, lalu memverifikasi bila hash cocok. |

Perbandingan difokuskan pada *running time*, kompleksitas waktu, dan kompleksitas ruang.

## Fitur

- Implementasi **Naïve String Matching** dan **Rabin-Karp multi-pattern** dari nol (`engine.py`).
- **Preprocessing** teks: *case folding*, pembersihan tanda baca, dan normalisasi kata slang/alay memakai kamus (`preprocessing.py`).
- **Evaluasi** hasil deteksi terhadap label `HS` pada dataset (`evaluasi.py`).
- **Benchmark** *running time* kedua algoritma lewat skrip CLI (`main.py`).
- **Antarmuka web** berbasis Streamlit untuk input teks, unggah file `.txt` / `.csv`, dan membandingkan kedua algoritma (`app.py`).

## Cara Kerja

```
Tweet mentah
   │
   ▼
Preprocessing ── lowercase → hapus tanda baca → normalisasi slang (kamus alay)
   │
   ▼
Pencocokan terhadap kamus abusive (125 kata)
   ├── Naïve String Matching
   └── Rabin-Karp (rolling hash)
   │
   ▼
Label deteksi (mengandung kata kasar / bersih) + waktu eksekusi
   │
   ▼
Evaluasi terhadap label HS pada dataset
```

### Preprocessing

1. Mengubah teks menjadi huruf kecil.
2. Mengganti tanda baca dan simbol (`. , ! ? @ # ...`) dengan spasi, lalu merapikan spasi berlebih.
3. Menormalisasi kata slang/alay menggunakan `new_kamusalay.csv` ditambah beberapa pemetaan manual (misalnya `gak → tidak`, `krn → karena`).

### Naïve String Matching

Untuk setiap kata pada kamus, algoritma menggeser pola di sepanjang teks dan membandingkan karakter satu per satu. Pencarian dilakukan terhadap **seluruh** kata kamus dan mengembalikan semua indeks kecocokan.

### Rabin-Karp (multi-pattern)

1. **Pengindeksan kamus** (`rabin_index`): kata-kata kamus dikelompokkan berdasarkan panjangnya. Untuk tiap panjang disimpan nilai `base^(m-1) mod MOD`, himpunan nilai hash, dan himpunan kata aslinya.
2. **Pencarian** (`rabin_karp_multi`): untuk tiap panjang pola, hash jendela pertama dihitung, lalu digeser dengan *rolling hash* dalam waktu konstan per posisi.
3. **Verifikasi**: bila hash jendela ada di himpunan hash, potongan teks dibandingkan langsung dengan himpunan kata asli untuk menyingkirkan *hash collision*.
4. Pencarian berhenti dan mengembalikan `1` pada kecocokan pertama, atau `0` bila tidak ada.

Parameter: `ASCII = 256` sebagai basis dan `MOD = 1000000000007`.

## Analisis Kompleksitas

Misalkan `n` adalah panjang teks, `m` panjang pola, `k` jumlah pola pada kamus, dan `L` jumlah panjang pola yang berbeda pada kamus.

| | Naïve | Rabin-Karp (implementasi ini) |
|---|---|---|
| Waktu, kasus rata-rata | O(n · k) pada praktiknya (pembandingan biasanya berhenti di karakter pertama) | O(n · L + total panjang kamus) |
| Waktu, kasus terburuk | O(n · m · k) | O(n · m · L) bila banyak *hash collision* |
| Ruang tambahan | O(1) di luar daftar hasil | O(k + n), untuk himpunan hash, himpunan kata, dan array kode karakter |

Karena pola dikelompokkan per panjang, Rabin-Karp hanya melakukan satu kali *scan* teks untuk setiap panjang yang berbeda, bukan untuk setiap kata kamus. Inilah sumber keuntungan utamanya saat `k` besar.

## Struktur Proyek

```
.
├── app.py                    # Aplikasi web Streamlit
├── main.py                   # Skrip benchmark & evaluasi (CLI)
├── engine.py                 # Implementasi Naïve String Matching dan Rabin-Karp
├── preprocessing.py          # Pembersihan teks dan normalisasi slang
├── evaluasi.py               # Perhitungan metrik terhadap label HS
├── gui(not_final).py         # Prototipe awal GUI (belum terhubung ke engine)
├── final project proposal.pdf
└── datasets/
    ├── data.csv              # Dataset tweet berlabel (13.169 baris)
    ├── abusive.csv           # Kamus kata kasar / abusive (125 kata)
    └── new_kamusalay.csv     # Kamus normalisasi kata alay/slang (15.167 entri)
```

## Dataset

Dataset pada folder `datasets/` bersumber dari Kaggle:

**Indonesian Abusive and Hate Speech Twitter Text**
🔗 https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text

Informasi sitasi lengkap tersedia pada berkas [`citation.bib`](https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text?select=citation.bib) di halaman dataset tersebut.

| Berkas | Isi |
|---|---|
| `data.csv` | 13.169 tweet berbahasa Indonesia dengan label `HS`, `Abusive`, dan sub-kategori hate speech (individu, grup, agama, ras, fisik, gender, dll.). Proyek ini memakai kolom `Tweet` dan `HS`. |
| `abusive.csv` | Daftar 125 kata abusive yang digunakan sebagai pola pencarian. |
| `new_kamusalay.csv` | Kamus pemetaan kata alay/slang ke bentuk baku (15.167 entri). |

Seluruh hak atas dataset dimiliki oleh pembuat aslinya. Gunakan sesuai lisensi dan ketentuan yang tertera pada halaman Kaggle.

## Instalasi

Prasyarat: **Python 3.10+**.

```bash
# 1. Clone repositori
git clone https://github.com/Adhisty44/Complexity-and-Running-Time-Analysis-of-Rabin-Karp-Algorithms-for-Hate-Speech-Detection.git
cd Complexity-and-Running-Time-Analysis-of-Rabin-Karp-Algorithms-for-Hate-Speech-Detection

# 2. (Opsional) Buat virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Pasang dependensi
pip install pandas numpy streamlit
```

## Cara Menjalankan

### Benchmark lewat CLI

```bash
python main.py
```

Skrip ini memuat dataset, melakukan preprocessing, menjalankan kedua algoritma pada seluruh tweet, lalu mencetak jumlah tweet yang terdeteksi, waktu eksekusi, dan hasil evaluasi.

### Aplikasi web (Streamlit)

```bash
streamlit run app.py
```

Pada aplikasi, pengguna dapat:

1. Mengetik komentar atau mengunggah file `.txt` / `.csv` (CSV harus memiliki kolom `Tweet`).
2. Memilih metode: **Naive / Linear**, **Rabin-Karp**, atau **Kedua Algoritma**.
3. Menekan **MULAI DETEKSI** untuk melihat hasil dan *running time*.
4. Menekan **EVALUASI ALGORITMA** untuk membenchmark seluruh `data.csv`.

> Jalankan perintah dari direktori root proyek agar folder `datasets/` terbaca dengan benar.

## Contoh Hasil

Hasil menjalankan `main.py` pada seluruh dataset (13.169 tweet, 125 kata kamus):

| Metrik | Naïve | Rabin-Karp |
|---|---|---|
| Waktu eksekusi | ≈ 22,24 detik | ≈ 1,89 detik |
| Tweet terdeteksi mengandung kata kasar | 8.505 | 8.505 |
| Tweet bersih | 4.664 | 4.664 |
| Tweet berlabel `HS = 1` yang terdeteksi | 4.093 dari 5.561 | 4.093 dari 5.561 |
| "Akurasi" pada label `HS = 1` | 73,60% | 73,60% |

Catatan pembacaan hasil:

- Kedua algoritma menghasilkan keputusan deteksi yang **identik**. Perbedaan hanya pada kecepatan.
- Waktu eksekusi bergantung pada spesifikasi mesin dan akan berbeda di setiap perangkat.
- "Akurasi" di sini dihitung sebagai proporsi tweet berlabel `HS = 1` yang berhasil terdeteksi (setara *recall* kelas hate speech), **bukan** akurasi klasifikasi keseluruhan.
- Implementasi Rabin-Karp berhenti pada kecocokan pertama (*early exit*), sedangkan Naïve mencari seluruh kecocokan untuk semua kata kamus. Hal ini ikut memengaruhi selisih waktu keduanya.

## Batasan

- Pendekatan **lexicon-based**: tidak menggunakan *machine learning* atau *deep learning*, dan tidak menganalisis konteks, sentimen, ironi, atau makna semantik.
- Pencocokan berbasis **substring**, sehingga kata kamus dapat cocok sebagai bagian dari kata lain.
- Kata kasar tidak selalu berarti hate speech (label `Abusive` dan `HS` pada dataset berbeda), sehingga sebagian tweet berlabel `HS = 0` tetap terdeteksi dan sebagian `HS = 1` tidak memuat kata dari kamus.
- File `gui(not_final).py` hanyalah prototipe awal. Antarmuka yang digunakan adalah `app.py`.

## Sumber dan Referensi

- **Dataset:** Indonesian Abusive and Hate Speech Twitter Text, Kaggle. https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text (sitasi lengkap: [`citation.bib`](https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text?select=citation.bib))
- Dokumen proposal proyek: [`final project proposal.pdf`](./final%20project%20proposal.pdf)

## Lisensi

Belum ditentukan. Tambahkan berkas `LICENSE` sesuai kebutuhan. Perhatikan bahwa dataset memiliki lisensi dan ketentuan penggunaan tersendiri dari pembuat aslinya.
