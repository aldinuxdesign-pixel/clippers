# clippers / autoclip: video panjang jadi 10–15 klip vertikal siap posting

Masukkan link YouTube (atau file video), lalu tool ini otomatis:

1. **Mengunduh** video (yt-dlp)
2. **Membuat transkrip per kata** (Whisper, atau caption YouTube kalau mau cepat)
3. **Mencari momen terbaik.** Claude membaca seluruh transkrip, dibantu data
   "Most replayed" YouTube dan titik suara paling keras, lalu memilih momen yang
   punya hook kuat, bisa dipahami tanpa konteks, dan punya payoff. Jumlahnya
   **menyesuaikan isi video**: target 10–15, tapi momen lemah tidak dipaksakan.
   Tanpa API key, ada penilai bawaan sebagai cadangan.
4. **Cek hak cipta:** lisensi video, daftar channel yang sudah memberi izin, dan
   kredit sumber otomatis (lihat bagian *Soal "anti-copyright"* di bawah)
5. **Render klip 9:16 (1080×1920)** dalam satu kali proses ffmpeg:
   - kamera mengikuti wajah, atau latar blur kalau tidak ada wajah
   - caption **per kata** ter-burn-in: kata yang sedang diucapkan menyala kuning,
     kata kunci hijau, dengan animasi "pop"
   - judul hook di 3 detik pertama
   - zoom "punch-in" pada kata penting
   - progress bar, fade in/out, kredit sumber
   - suara dinormalisasi ke −14 LUFS (standar Shorts/TikTok/Reels)
6. **Laporan** `report.html` berisi preview semua klip, skor, alasan dipilih,
   dan caption + hashtag siap salin. Ada juga `clips.json`, serta `.srt` dan `.txt`
   untuk tiap klip.

## Instalasi

Kalau pakai portal, cukup pasang Python dan ffmpeg lalu jalankan
`start-portal` (lihat di bawah). Untuk terminal: butuh Python 3.10+ dan [ffmpeg](https://ffmpeg.org/download.html) (versi yang
mendukung libass; build resmi biasanya sudah).

```bash
pip install -r requirements.txt
```

Untuk pemilihan klip oleh AI (disarankan), masuk ke akun Claude Console:

```bash
ant auth login   # atau set ANTHROPIC_API_KEY
```

Tanpa itu, tool tetap jalan dengan penilai bawaan, tapi hasilnya kurang tajam
dan judulnya hanya kalimat pertama klip.

## Portal web (paling mudah)

Jalankan:

- **Windows:** klik dua kali `start-portal.bat`
- **macOS / Linux:** `./start-portal.sh`

Saat pertama kali, script ini membuat virtual environment dan menginstal semua
paket (beberapa menit). Setelah itu browser terbuka di **http://localhost:8000**.

![Halaman utama portal](docs/portal-beranda.png)

Di portal kamu bisa:

- tempel link YouTube **atau** upload file video (drag & drop)
- atur jumlah dan durasi klip, tata letak, gaya dan warna caption, serta efek
- memantau progres per tahap (unduh, transkrip, pilih momen, cek hak cipta,
  render) dan membatalkan proses
- menonton semua klip di browser, menyalin caption + hashtag, serta mengunduh
  MP4/SRT satuan atau semuanya dalam ZIP

![Halaman hasil](docs/portal-hasil.png)

Proyek diproses satu per satu (antrian), karena render memakan banyak CPU.
Semua data disimpan di folder `portal_data/`. Portal hanya bisa dibuka dari
komputer itu sendiri (`127.0.0.1`). Kalau ingin dibuka dari HP di jaringan yang
sama, jalankan `python -m portal --host 0.0.0.0`, tapi siapa pun di jaringan itu
bisa memakainya.

## Pemakaian lewat terminal

```bash
python -m autoclip "https://www.youtube.com/watch?v=VIDEO_ID" --lang id
```

Hasil ada di `output/<judul-video>/`. Buka `report.html` di browser.

Contoh lain:

```bash
# 5-8 klip pendek, judul & hashtag dalam bahasa Indonesia
python -m autoclip "LINK" --min-clips 5 --max-clips 8 --min-len 15 --max-len 40 --out-lang Indonesian

# lihat dulu daftar momennya tanpa render (cepat dan murah)
python -m autoclip "LINK" --plan-only

# video podcast 2 orang: latar blur saja, caption gaya bersih
python -m autoclip podcast.mp4 --layout blur --style clean
```

| Opsi | Fungsi |
|---|---|
| `--min-clips 10 --max-clips 15` | Rentang jumlah klip |
| `--min-len 20 --max-len 60 --ideal-len 35` | Durasi klip (detik) |
| `--lang id` | Bahasa yang diucapkan (lebih cepat dan akurat daripada deteksi otomatis) |
| `--transcriber captions` | Pakai caption YouTube (cepat) daripada Whisper (akurat) |
| `--whisper-model medium` | Model lebih besar = lebih akurat, lebih lambat |
| `--device auto/cpu/cuda` | Tempat Whisper berjalan (auto = GPU NVIDIA kalau siap) |
| `--layout auto/face/blur/center` | Cara mengubah ke vertikal |
| `--style bold/clean/minimal` | Gaya caption |
| `--highlight FFD60A` | Warna kata aktif (hex) |
| `--words-per-line 3` | Jumlah kata per baris caption |
| `--no-hook --no-zoom --no-progress --no-credit` | Matikan efek tertentu |
| `--no-ai` | Jangan pakai Claude |
| `--cookies-from-browser chrome` | Pakai login YouTube dari browser (kalau diminta "bukan bot") |

**Kecepatan:** transkripsi paling lama. Dengan Whisper `small` di CPU 4 core,
video 10 menit butuh sekitar 2–3 menit (video 1 jam ±15–20 menit; dengan GPU
NVIDIA jauh lebih cepat). Transkrip disimpan di `output/.cache`, jadi menjalankan
ulang video yang sama hanya mengulang pemilihan dan render. Render ±20 detik per klip.

**Pakai GPU NVIDIA (opsional, transkripsi jauh lebih cepat):** tanpa langkah
ini tool otomatis memakai CPU. Untuk memakai GPU, pasang library CUDA ke
virtual environment portal (sekali saja), lalu jalankan ulang portal:

```bash
.venv\Scripts\python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

(Di macOS/Linux: `.venv/bin/python -m pip install ...`.) Driver NVIDIA-nya harus
cukup baru untuk CUDA 12. Log job akan menulis `on CUDA` kalau GPU dipakai.

**Biaya AI (perkiraan):** satu video 1 jam sekitar US$0,10–0,50 dengan
`claude-opus-5-5`.

## Soal "anti-copyright"

Tool ini **sengaja tidak** menyertakan trik untuk mengelabui Content ID (mirror,
ubah pitch, speed-up, noise, frame/border, dll.):

- **Secara hukum tidak menolong.** Hak cipta melindungi karyanya, bukan cuma
  sidik jarinya. Mengubah video tidak membuatnya jadi milik kita. Di Indonesia
  (UU 28/2014 tentang Hak Cipta), memperbanyak dan mengumumkan karya orang
  lain untuk keuntungan perlu izin pemilik. Pengecualian Pasal 44 (kritik,
  ulasan, pendidikan) mensyaratkan sumber disebut dan tidak merugikan
  kepentingan wajar pencipta.
- **Di platform juga makin tidak mempan.** Content ID dan Rights Manager
  (Meta/TikTok) mencocokkan audio dan visual yang tahan terhadap flip, crop,
  dan perubahan kecepatan. Selain itu, kebijakan *reused content* YouTube
  menolak monetisasi channel yang isinya re-upload, walaupun lolos Content ID.
  Risikonya klaim (pendapatan ke pemilik), video diblokir, *copyright strike*
  (3 strike = channel dihapus), dan sengketa yang kalah karena terlihat sengaja
  mengakali.

Yang dilakukan tool ini:

1. **Cek lisensi:** video berlisensi Creative Commons (CC BY) boleh dipakai ulang
   dengan kredit. Di YouTube, cari dengan filter *Fitur → Creative Commons*.
2. **Daftar izin** `permissions.json` (salin dari `permissions.example.json`):
   channel milik sendiri, klien, atau kreator yang membuka **program clipper**.
   Banyak podcaster dan streamer membayar clipper dan memberi izin resmi.
3. **Kredit otomatis:** teks "Source: <channel>" di video, serta atribusi
   lengkap di caption posting.
4. Kalau izin belum terverifikasi, `report.html` menampilkan peringatan merah.

Peluang usaha yang aman dengan tool ini: **jasa clipping untuk kreator**. Mereka
memberi izin dan bayaran, kamu kirim 10–15 klip per episode.

## Klip manual (tanpa AI)

`ytclip.py` tetap ada untuk memotong dengan waktu yang kamu tentukan sendiri:

```bash
python ytclip.py clip "LINK" 1:23-1:45 --vertical
python ytclip.py find "LINK" "kata kunci"
```

## Lisensi font

Font Inter (SIL Open Font License) disertakan di `autoclip/fonts/`.
