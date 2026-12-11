# clippers / autoclip: video panjang jadi 10–15 klip vertikal siap posting

Masukkan link YouTube (atau file video), lalu tool ini otomatis:

1. **Mengunduh** video (yt-dlp)
2. **Membuat transkrip per kata** (Whisper, atau caption YouTube kalau mau cepat)
3. **Mencari momen terbaik.** Sinyal yang dipakai:
   - **Most replayed** YouTube (bagian yang diputar ulang penonton)
   - **komentar bertimestamp** ("5:12:03 💀"): menunjuk detik yang tepat, padahal
     heatmap hanya punya 100 batang (di stream 6 jam, satu batang = 3,6 menit)
   - **chat replay** stream VOD: lonjakan jumlah pesan dan emote tertawa/kaget
   - **lonjakan suara lokal**: jauh lebih keras dari setengah menit di sekitarnya
     (teriakan streamer menonjol walau game-nya memang berisik)
   - **suara**: tawa, teriakan, kaget, ledakan/tembakan, sorakan, mood musik
     (butuh `requirements-music.txt`)
   - mode **cutscene**: potongan adegan cepat, gerak besar, adegan sinematik (letterbox)

   Claude membaca transkrip plus semua sinyal itu, lalu memilih momen yang punya
   hook kuat, bisa dipahami tanpa konteks, dan punya payoff. Jumlahnya
   **menyesuaikan isi video**: momen lemah tidak dipaksakan. Tanpa Claude, ada
   penilai bawaan yang memakai sinyal yang sama.

   **Video panjang** (lebih dari 25 menit) tidak ditranskripsi seluruhnya: hanya
   bagian yang ditunjuk sinyal-sinyal di atas (sekitar 20–90 menit audio). Stream
   6 jam jadi selesai dalam hitungan menit, bukan jam. `--scan full` untuk semuanya.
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

Kalau pakai portal, cukup pasang Python 3.10–3.13 (disarankan 3.12; di Mac:
`brew install python@3.12`) lalu jalankan `start-portal` (lihat di bawah). Saat
pertama jalan, dan setiap kali file `requirements*.txt` berubah setelah `git pull`,
launcher otomatis memasang:

- **ffmpeg 9.1 (GPL, conda-forge)** dengan libass ke folder `.ffmpeg/` di proyek
  (±300 MB, tanpa sudo/Homebrew), lewat `scripts/setup-ffmpeg.sh` (Mac/Linux) atau
  `start-portal.bat` (Windows). Build yang sama di setiap komputer, jadi hasil
  render-nya sama.
- Semua paket Python: `requirements.txt`, `requirements-voice.txt` (narasi Kokoro)
  dan `requirements-music.txt` (detektor suara & musik).
- Model (Whisper, YuNet, Kokoro, detektor suara) diunduh otomatis saat pertama
  dipakai, dengan cek checksum.

Untuk terminal tanpa portal:

```bash
bash scripts/setup-ffmpeg.sh
pip install -r requirements.txt -r requirements-voice.txt -r requirements-music.txt
```

ffmpeg lain juga bisa: `AUTOCLIP_FFMPEG_DIR=/folder/berisi/ffmpeg` (harus mendukung
libass; `brew install ffmpeg` versi baru tidak).

**Yang tidak ikut `git pull`** (data lokal tiap komputer): `portal_data/` (proyek,
logo, cache unduhan), `output/`, `creators.json` dan login Claude. Logo perlu diunggah
lagi di portal PC lain.

Untuk pemilihan klip oleh AI (disarankan), pasang [Claude Code](https://claude.com/claude-code)
dan login dengan akun langganan Claude (`claude` lalu `/login`). autoclip memakai
langganan itu lewat `claude -p` (model Opus, masuk limit langganan, tanpa tagihan API).
Alternatif: API key (`ant auth login` atau `ANTHROPIC_API_KEY`) dengan `--ai-backend api`.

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
| `--content cutscene` | Video game playthrough / cutscene: cari twist, reveal, aksi besar, dialog ikonik; musik game boleh, ditandai (lagu bervokal tidak). Default tata letak **band**: video di-zoom di tengah (1080×960) dengan bar hitam di atas (logo `--logo`) dan di bawah (caption); `--layout fill` = full screen 9:16. Tanpa zoom mendadak: bar hitam & subtitle game dibuang, kamera diam per shot saat subjek diam, dan mengikuti subjek yang bergerak dengan halus seperti gimbal (maks. 45% lebar frame per detik). Wajah dicari dengan YuNet (model OpenCV, ±230 KB, diunduh otomatis ke `models/yunet`); shot tanpa wajah dibingkai ke focal point (saliency, garis/bentuk, gerakan) bukan langit kosong. Komposisi golden ratio: subjek kecil di garis 38,2%/61,8%, close-up di tengah. Wajah utama selalu utuh, tidak ada wajah terpotong setengah (wajah yang tidak muat: frame utuh di latar blur). `--layout blur` = selalu frame utuh |
| `--scan full` | Transkripsi seluruh video panjang (default `auto`: hanya bagian panas) |
| `--no-comments --no-chat` | Jangan baca komentar / chat replay |
| `--credit` | Tampilkan juga teks kredit kreator di bawah video. Default: kredit hanya di deskripsi postingan (`--no-credit`). Di portal: centang *Kredit kreator di video*. Nyalakan kalau program clipper mewajibkan kredit di layar |
| `--logo FILE` | Logo (PNG transparan paling bagus) di atas setiap klip: di tengah bar atas untuk layout band, di atas layar untuk layout lain. Di portal: unggah di bawah *Tata letak* |
| `--no-score` | Ketat: tanpa musik sama sekali. Default: musik instrumental (score game) boleh, klipnya ditandai **potensi copyright**; lagu bervokal selalu dibuang |
| `--min-len 20 --max-len 60 --ideal-len 35` | Durasi klip (detik) |
| `--lang id` | Bahasa yang diucapkan (lebih cepat dan akurat daripada deteksi otomatis) |
| `--transcriber captions` | Pakai caption YouTube (cepat) daripada Whisper (akurat) |
| `--whisper-model large-v3` | Model Whisper. Default `auto`: `large-v3-turbo` di GPU, `small` di CPU |
| `--device cpu` | Paksa Whisper di CPU (`auto` = GPU kalau library CUDA-nya ada) |
| `--layout auto/split/face/blur/center` | Cara mengubah ke vertikal (`auto`: split facecam kalau stream punya facecam) |
| `--no-effects` | Tanpa efek reaksi (teks meme, zoom, shake, flash, SFX, full-face) |
| `--style bold/clean/minimal` | Gaya caption |
| `--highlight FFD60A` | Warna kata aktif (hex) |
| `--words-per-line 3` | Jumlah kata per baris caption |
| `--creator "IShowSpeed" --handle @IShowSpeed` | Kreator yang dikredit (default: dari video) |
| `--stream-url LINK` | Link stream/VOD asli untuk kredit (default: link video yang dipotong) |
| `--no-hook-first` | Tanpa narasi pembuka di atas cuplikan hook |
| `--hook-min 3 --hook-max 10` | Panjang momen hook yang dicari (detik) |
| `--transition fade` | Transisi narasi → klip: `fade`, `fadeblack`, `fadewhite`, `zoomin`, `smoothleft`, … |
| `--music-threshold 0.35 --music-seconds 2` | Kepekaan pendeteksi musik |
| `--no-hook --no-zoom --no-progress` | Matikan efek tertentu |
| `--no-ai` | Jangan pakai Claude |
| `--cookies-from-browser chrome` | Pakai login YouTube dari browser (kalau diminta "bukan bot") |

**Kecepatan:** transkripsi paling lama. Dengan Whisper `small` di CPU 4 core,
video 10 menit butuh sekitar 2–3 menit (video 1 jam ±15–20 menit). Transkrip
disimpan di `output/.cache`, jadi menjalankan ulang video yang sama hanya mengulang
pemilihan dan render. Render ±20 detik per klip.

**GPU NVIDIA (disarankan kalau ada):** Whisper otomatis memakai GPU dan model
`large-v3-turbo` yang jauh lebih akurat, asalkan library CUDA 12 terpasang:

```bash
pip install -r requirements-gpu.txt
```

Kalau library itu tidak ada, tool tetap jalan di CPU dan menulis cara
memasangnya di log. Di portal, lampu **GPU** hijau berarti GPU sedang dipakai.

Model Whisper diunduh sekali ke folder `models/` di dalam proyek (large-v3-turbo
±1,6 GB). Untuk menyimpannya di tempat lain, set `AUTOCLIP_MODELS`. Taruh proyek
di drive yang lega: model, cache video, dan hasil klip cepat memakan ruang.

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

Yang dilakukan tool ini (aturan rumah, berlaku untuk **semua** kreator):

1. **Kredit kreator di setiap klip:** setiap caption/deskripsi memuat nama,
   @handle, dan link stream asli (dengan timestamp momen itu kalau link-nya video
   yang sama). Teks "Credit: Nama (@handle)" di bawah video defaultnya mati;
   nyalakan dengan `--credit` (portal: *Kredit kreator di video*).
2. **Editing sendiri, bukan repost:** narasi Kokoro di awal di atas cuplikan
   momen terbaik (tanpa suara aslinya), lalu langsung masuk ke klip dari awal.
   Ditambah split-screen facecam, efek reaksi, caption per kata, judul, dan kolom
   **komentar kamu** yang masuk ke caption posting.
3. **Tanpa musik pihak ketiga:** pendeteksi musik (PANNs CNN14) memeriksa tiap
   detik audio; momen yang ada musiknya tidak dipilih, dan sisanya ditandai di
   laporan. Footage pihak ketiga (TV, film, video kreator lain) tetap cek manual.
4. **Siap takedown:** catat link tiap posting di portal. Halaman **Postingan &
   takedown** mengumpulkan semuanya per kreator, jadi kalau tim kreator meminta,
   kamu tahu persis apa yang harus diturunkan.

**Kualitas klip: hanya momen bermood.** Tanpa AI, tiap kandidat diberi skor mood
**lucu, sedih, canggung, bingung, kaget, wholesome**. Skornya dari suara (tawa, isak/desah,
teriakan, terkesiap; model PANNs yang sama dengan pendeteksi musik), kata-kata
streamer ("haha", "bro what", "I'm sorry", "wkwk", "huh?"), dan jeda canggung.
Momen tanpa mood yang jelas dibuang (`--mood-min 0.4`, `--moods funny,shocked`,
`--any-mood` untuk mematikan). Narasinya ikut mood. Batasannya: heuristik tidak
mengerti lelucon dan tidak bisa membedakan dialog cutscene game dari reaksi
streamer. Untuk kualitas terbaik, pakai Claude (`ANTHROPIC_API_KEY`), yang membaca
transkripnya dan hanya memilih momen yang benar-benar lucu/sedih/canggung.

**Aman untuk iklan:**
- **Nudity & narkoba:** dicek per detik. NudeNet memeriksa bagian tubuh terbuka,
  OpenCLIP memeriksa joint, bong, pil, suntikan, dan bubuk. Kata narkoba di
  omongan juga dicek. Momen yang kena dibuang (`--no-safety` untuk mematikan,
  `--nudity-threshold 0.5`, `--drug-threshold 0.6`). Butuh
  `pip install -r requirements-safety.txt`.
- **Kata kasar:** suaranya diganti beep 1 kHz dan caption-nya jadi `f***`, juga
  di judul dan deskripsi (`--no-bleep` untuk mematikan). Daftar kata: Inggris +
  Indonesia/Jawa/Melayu.

**Split-screen facecam:** kalau stream punya kotak webcam (facecam), letaknya
dicari otomatis (wajah yang selalu di tempat yang sama + piksel yang tidak
berubah), lalu klip dibuat split: facecam di atas (1080×768), gameplay di bawah
(1080×1152), caption di garis tengah. Saat facecam tertutup (cutscene layar
penuh), klip itu pakai seluruh frame.

**Efek reaksi per momen (beat):** di dalam klip dicari detik saat streamer
bereaksi. Claude menandai baris + jenisnya; suara (teriakan, terkesiap, tawa,
tangis dari PANNs) menentukan detik tepatnya. Tanpa Claude, suara dan kata kunci
yang menemukannya. Tiap jenis punya edit sendiri:

| Beat | Edit |
|---|---|
| shocked | snap zoom 118%, shake 10 px, kilat putih, boom, *shocked* |
| overreact | pindah ke wajah penuh (facecam) selama teriakan, shake 24 px, kilat, boom, *SHOCKED*; kembali ke split sesudahnya |
| hype | sama seperti overreact kalau berteriak, warna lebih tajam, *LET'S GOOO* |
| laugh / confused | zoom halus 110%, boing (confused), *laughing* / *confused* |
| awkward | zoom pelan ke 115%, jangkrik, *awkward silence* |
| sad | hitam-putih + vignette, dorongan pelan, *sad* |
| wholesome | warna hangat + vignette lembut, chime, *wholesome* |

Maksimal satu efek berat per 5 detik dan 4 beat per klip. Semua efek suara
dibuat dari rumus (tanpa sampel, jadi bebas hak cipta).

**Ubah klip yang sudah jadi:** di portal, tiap kartu klip punya *Pengaturan klip ini*:
kredit kreator di video, caption, huruf kapital, judul hook, zoom, progress bar, efek
reaksi, sensor kata kasar, layout, gaya caption, transisi, dan warna kata aktif. Ubah,
lalu klik **↻ Render ulang klip ini** (±1 menit); momennya tetap sama dan pengaturannya
tersimpan untuk klip itu. *Render ulang semua* memakai lagi pengaturan proyek.

**Narasi pembuka (Kokoro):** tiap klip mendapat satu kalimat narator
(±3 detik), misalnya *"Speed was not ready for what happens next!"*. Narasi
tidak menyebut sumber video, karena kredit kreator sudah ada di deskripsi
(dan di layar kalau `--credit` dinyalakan). Suara itu diputar di awal di atas cuplikan reaksi terbesar klip (audio
aslinya diredam ke 18%), lalu langsung masuk ke klip dari awal; hook tidak
diputar ulang. Default suara `am_fenrir` (paling ekspresif) dengan kecepatan 1.15 dan kalimat bersemangat per mood. Script-nya ditulis Claude (atau
template kalau tanpa AI). Di portal kamu bisa mengedit kalimatnya, memilih suara,
lalu klik **Render ulang klip ini** untuk klip itu saja. Butuh
`pip install -r requirements-voice.txt` (Kokoro versi ONNX, tanpa torch, jalan di Mac Intel;
model ±350 MB otomatis ke `models/kokoro-onnx`).
Kokoro belum punya suara bahasa Indonesia, jadi narasi hanya dibuat untuk video
berbahasa Inggris (juga es/fr/hi/it/pt). Opsi: `--no-voiceover`,
`--vo-voice am_michael|am_fenrir|am_puck|af_heart|af_bella|bm_george|bf_emma`,
`--vo-speed 1.05`, `--vo-volume 0.18`.

**Daftar kreator** `creators.json` (salin dari `creators.example.json`, atau isi
dari portal): nama, @handle, link stream, catatan izin, dan link aturan
clipping. Channel yang cocok dengan daftar ini dianggap "Izin tercatat".

Pendeteksi musik butuh `pip install -r requirements-music.txt` (torch CPU).
Model-nya diunduh sekali (±360 MB) ke `models/panns`. Kode model: PANNs
(Kong dkk., 2020, MIT), bobot: Zenodo 3987831 (CC BY 4.0). Tanpa itu, tool
hanya memeriksa tanda [Music]/♪ di transkrip.

Tips sebelum publish: unggah dulu sebagai **private/unlisted** di YouTube.
Pemeriksaan hak cipta YouTube Studio berjalan sebelum video publik, jadi klaim
ketahuan duluan.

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
