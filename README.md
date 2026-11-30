# SelarasWarna

Sistem Penunjang Keputusan pemilihan warna hijab berdasarkan undertone kulit
atau seasonal color. Metode yang dipakai adalah TOPSIS (Technique for Order
Preference by Similarity to Ideal Solution) dengan pembobotan Rank Order
Centroid (ROC).

Disusun oleh Laysya Amani Fatihah (Mahae), NPM 10123607, Kelas 3KA31.
Mata kuliah Sistem Penunjang Keputusan, Universitas Gunadarma.

## Cara menjalankan

Aplikasi ini sudah diuji pada Python 3.9 dengan Streamlit 1.50.0.

1. Buka folder ini di VS Code, lalu buka terminal (menu Terminal, New Terminal).
2. Pasang pustaka yang dibutuhkan:

   ```
   python -m pip install -r requirements.txt
   ```

3. Jalankan aplikasi:

   ```
   python -m streamlit run app.py --server.headless true
   ```

4. Buka alamat yang tertulis di terminal (`http://localhost:8501`) di browser.
5. Tekan `Ctrl + C` di terminal untuk menghentikan aplikasi.

Kalau perintah `python` tidak dikenali, ganti dengan `py`.

Jika Anda mengubah `data_warna.csv` saat aplikasi berjalan, hentikan aplikasi
lalu jalankan lagi. Streamlit menyimpan data di cache.

### Catatan versi

Berkas `requirements.txt` mengunci Streamlit pada versi 1.50.0. Versi 1.51 ke
atas membutuhkan Python 3.10 atau lebih baru.

## Isi folder

| Berkas | Keterangan |
| --- | --- |
| `app.py` | Program utama. Berisi antarmuka bertahap dan fungsi perhitungan TOPSIS. |
| `data_warna.csv` | Data 15 warna hijab: kode warna, kedalaman, suhu, skor C1 per undertone dan per musim, dan skor C3. |
| `requirements.txt` | Daftar pustaka yang dibutuhkan. |
| `.streamlit/config.toml` | Warna tema aplikasi. Folder ini tersembunyi, jangan dihapus. |
| `lampiran/` | Tangkapan layar setiap langkah aplikasi. |

## Alur tampilan

Aplikasi memakai alur bertahap (wizard) supaya mudah dipakai orang awam:

1. **Beranda.** Penjelasan singkat dan pilihan tes cepat (undertone) atau
   tes lengkap (seasonal color).
2. **Warna kulit.** 3 pertanyaan (tes lengkap: 4 pertanyaan). Tombol Lanjut
   terkunci sampai semua pertanyaan terjawab.
3. **Gaya warna.** Lembut, Seimbang, atau Tegas, dengan contoh warnanya.
4. **Prioritas.** Pilih hal yang paling penting dan yang kedua. Bobot ROC
   dihitung otomatis. Pengguna mahir bisa mengatur persentase sendiri;
   tombol Lihat hasil terkunci jika totalnya bukan 100%.
5. **Hasil.** Warna nomor 1 tampil paling besar, diikuti 4 pilihan lain,
   urutan lengkap 15 warna, grafik, dan detail perhitungan TOPSIS.

Rancangan ini mengikuti pedoman antarmuka: tanpa istilah teknis di layar
utama, pengguna selalu tahu langkah berikutnya, nilai bawaan tersedia,
kesalahan dicegah sebelum lanjut, dan pesan selalu muncul di tempat yang sama.

## Dua dasar analisis

1. **Undertone (3 kelompok):** Warm, Cool, atau Neutral. Skor C1 memakai
   rubrik 1-5 terhadap palet hijab Aslan dkk. (2026).
2. **Seasonal color (4 musim):** Spring, Summer, Autumn, atau Winter. Musim
   ditentukan dari undertone ditambah kedalaman warna alami (Warm+terang =
   Spring, Warm+gelap = Autumn, Cool+terang = Summer, Cool+gelap = Winter).
   Skor C1 = 1 + nilai suhu (0-2) + nilai kedalaman (0-2).

Metode TOPSIS, bobot ROC, kriteria C2, dan C3 sama pada kedua pendekatan.

## Kriteria

| Kode | Kriteria | Atribut |
| --- | --- | --- |
| C1 | Kecocokan undertone atau musim | Benefit |
| C2 | Kesesuaian kedalaman warna dengan preferensi kontras | Benefit |
| C3 | Kemudahan dipadukan | Benefit |

Bobot ROC bawaan (C1 > C2 > C3): 0,6111; 0,2778; 0,1111.

## Hasil uji (sama dengan perhitungan manual di makalah)

| Profil | Peringkat 1 | Nilai V |
| --- | --- | --- |
| Warm, Seimbang | A3 Olive | 0,9437 |
| Cool, Tegas | A7 Navy | 1,0000 |
| Neutral, Lembut | A12 Soft Sage | 0,9314 |
| Autumn, Seimbang | A3 Olive | 0,9602 |
| Warm, Seimbang, urutan C1 > C3 > C2 | A1 Cream | 0,9547 |

## Catatan

- Kode warna (hex) pada swatch adalah perkiraan penulis dari nama warna.
- Skor C1 diturunkan dari palet Aslan dkk. (2026), Butarbutar dkk. (2025),
  dan aturan musim Farahat (2021). Skor C2 dan C3 adalah penilaian penulis.
- Hasil belum divalidasi oleh responden atau ahli.
