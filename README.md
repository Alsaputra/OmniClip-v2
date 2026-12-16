# OmniClip v2

Bot Telegram yang mengubah video panjang (podcast, gaming, vlog) menjadi klip
pendek 9:16 dengan subtitle terbakar dan animasi warna per kata. Kirim link
YouTube ke bot, pilih klip yang mau dirender lewat tombol, dan video jadi
dikirim balik ke chat.

Versi ini adalah port Python penuh dari aplikasi Laravel
[OmniClip](https://github.com/Alsaputra/OmniClip). Alur, prompt, dan aturan
kampanye mengikuti versi aslinya.

---

## Daftar isi

1. [Fitur](#fitur)
2. [Arsitektur](#arsitektur)
3. [Kebutuhan sistem](#kebutuhan-sistem)
4. [Memasang di lokal (development)](#memasang-di-lokal-development)
5. [Memasang di VPS (produksi)](#memasang-di-vps-produksi)
6. [Konfigurasi `.env`](#konfigurasi-env)
7. [Menyiapkan bot Telegram](#menyiapkan-bot-telegram)
8. [Cara memakai bot](#cara-memakai-bot)
9. [API internal](#api-internal)
10. [Cara kerja pipeline](#cara-kerja-pipeline)
11. [n8n (opsional)](#n8n-opsional)
12. [Pengujian](#pengujian)
13. [Pemecahan masalah](#pemecahan-masalah)
14. [Lisensi](#lisensi)

---

## Fitur

- **Analisis otomatis**: transkrip video diambil, lalu AI memilih segmen yang
  paling berpotensi viral beserta judul, hook, dan teks thumbnail.
- **Subtitle presisi**: batas kalimat di-snap ke kata asli di transkrip, jadi
  klip tidak mulai/berhenti di tengah kata.
- **Subtitle multi-bahasa**: audio ditranskripsi dalam bahasa yang benar-benar
  diucapkan, lalu diterjemahkan per kalimat ke bahasa yang dipilih. Kata
  terjemahan disebar ke rentang waktu kalimat aslinya, jadi caption tetap
  menempel ke suara.
- **Animasi karaoke**: setiap kata berwarna putih lalu berubah kuning tepat
  saat diucapkan.
- **Layout per tipe konten**: podcast (background blur), vlog (footage ukuran
  penuh di atas pita blur, caption di pita itu), gaming (split-screen gameplay
  + wajah).
- **Dukungan CJK**: caption Mandarin/Jepang/Korea memakai font yang punya
  glyph-nya, ukuran lebih kecil, dan tanpa spasi antar kata.
- **Keep-segments**: bagian yang membosankan di tengah klip bisa dibuang tanpa
  merusak sinkronisasi subtitle.
- **Kirim ke Telegram**: klip dikirim otomatis; file di atas batas upload
  dikompres atau diunggah ke Google Drive.
- **Antrean Redis**: render berjalan serial di worker supaya VPS kecil tidak
  kehabisan tenaga.
- **Kampanye dengan brief**: aturan durasi, jumlah klip, rasio, bahasa, kata
  terlarang, dan elemen wajib.

## Arsitektur

```
Telegram  ──webhook──▶  FastAPI (omniclip-web)
                             │
                             ├─ enqueue job ──▶ Redis ──▶ arq worker (omniclip-worker)
                             │                               ├─ job_analyze  (transkrip + AI)
                             │                               ├─ job_render   (ffmpeg)
                             │                               └─ job_hunt     (cari trend)
                             └─ SQLite (data/omniclip.sqlite3)
```

| Bagian | Teknologi |
| --- | --- |
| Web | FastAPI + uvicorn |
| Worker | arq + Redis (`max_jobs = 1`, render serial) |
| Database | SQLite (`data/omniclip.sqlite3`) |
| Media | ffmpeg + ffprobe + yt-dlp |
| AI | rantai provider OpenAI-compatible (9router, XXNX, OpenRouter, Ariaseta, Gemini, Groq) |
| Telegram | Bot API lewat webhook, `httpx` |
| Automasi | n8n opsional untuk update yang tidak ditangani Python |

| Path | Fungsi |
| --- | --- |
| `omniclip/app.py` | FastAPI: `/health`, webhook Telegram, API internal |
| `omniclip/worker.py` | arq worker: `job_analyze`, `job_render`, `job_hunt`, cron prune |
| `omniclip/analyze.py` | Transkrip, analisis AI, penjangkaran segmen ke kata asli |
| `omniclip/render.py` | Pipeline ffmpeg: potong, vertical, subtitle, keep-segments |
| `omniclip/subtitles.py` | Caption YouTube, snap batas kalimat, transkripsi, terjemahan, generate ASS |
| `omniclip/webhook.py` | Alur campaign dan perintah Telegram |
| `omniclip/trends.py` | Pencarian video trending YouTube |
| `omniclip/providers.py` | Rantai provider AI |
| `deploy/` | systemd unit, Caddyfile, skrip deploy |
| `scripts/` | Skrip uji end-to-end dan probe manual |
| `tests/` | 108 tes pytest |

## Kebutuhan sistem

- Python **3.11+**
- **Redis** 6+ (worker arq)
- **ffmpeg** dan **ffprobe** di `PATH`, dengan filter `subtitles`/`ass`
  (paket `ffmpeg` dari distro biasanya sudah cukup)
- **yt-dlp** di `PATH` atau lewat `YTDLP_BIN`
- **Node/Deno** untuk download YouTube: yt-dlp butuh runtime JavaScript untuk
  menyelesaikan signature. Tanpa itu hanya caption yang jalan, video tidak bisa
  diunduh.
- Font subtitle (mis. `fonts-dejavu-core` atau Montserrat Bold)
- Kunci API untuk minimal satu provider AI

## Memasang di lokal (development)

```bash
git clone https://github.com/Alsaputra/OmniClip-v2.git
cd OmniClip-v2

python -m venv .venv
# Linux/macOS
.venv/bin/pip install -r requirements.txt
# Windows
.venv\Scripts\pip install -r requirements.txt

cp .env.example .env
# buka .env lalu isi minimal: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
# TELEGRAM_WEBHOOK_SECRET, OMNICLIP_API_TOKEN, dan satu API key provider AI
```

Jalankan Redis (contoh Docker):

```bash
docker run -d --name omniclip-redis -p 6379:6379 redis:7-alpine
```

Jalankan web dan worker di dua terminal:

```bash
# terminal 1
.venv/bin/uvicorn omniclip.app:app --host 127.0.0.1 --port 9120

# terminal 2
.venv/bin/arq omniclip.worker.WorkerSettings
```

Cek aplikasi hidup:

```bash
curl http://127.0.0.1:9120/health
# {"status":"ok","service":"omniclip","jobs":0}
```

> Saat development, Telegram tidak bisa memanggil `127.0.0.1`. Pakai tunnel
> (`cloudflared tunnel --url http://127.0.0.1:9120`) lalu set `APP_URL` ke
> hostname tunnel tersebut. Skrip `scripts/webhook_sync.py` akan mendaftarkan
> webhook otomatis.

## Memasang di VPS (produksi)

Contoh di Ubuntu 22.04/24.04, 2 vCPU / 2 GB sudah cukup untuk pemakaian pribadi.

### 1. Siapkan paket

```bash
sudo apt update
sudo apt install -y python3 python3-venv ffmpeg redis-server caddy \
                    fonts-dejavu-core git curl unzip
# yt-dlp terbaru (versi apt sering ketinggalan)
sudo curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp \
     -o /usr/local/bin/yt-dlp && sudo chmod +x /usr/local/bin/yt-dlp
```

Pasang Deno (runtime JS untuk yt-dlp):

```bash
curl -fsSL https://deno.land/install.sh | sudo DENO_INSTALL=/usr/local sh
```

### 2. Buat user layanan dan salin kode

```bash
sudo useradd --system --create-home --home-dir /opt/omniclip omniclip
sudo git clone https://github.com/Alsaputra/OmniClip-v2.git /opt/omniclip
sudo chown -R omniclip:omniclip /opt/omniclip
```

### 3. Virtualenv dan dependensi

```bash
sudo -u omniclip python3 -m venv /opt/omniclip/.venv
sudo -u omniclip /opt/omniclip/.venv/bin/pip install -U pip
sudo -u omniclip /opt/omniclip/.venv/bin/pip install -r /opt/omniclip/requirements.txt
sudo -u omniclip mkdir -p /opt/omniclip/data/{clips,temp,campaigns/sources}
```

### 4. Konfigurasi

```bash
sudo -u omniclip cp /opt/omniclip/.env.example /opt/omniclip/.env
sudo -u omniclip nano /opt/omniclip/.env
sudo chmod 600 /opt/omniclip/.env
```

Isi variabelnya mengikuti bagian [Konfigurasi `.env`](#konfigurasi-env).

### 5. Pasang unit systemd

```bash
sudo cp /opt/omniclip/deploy/omniclip-web.service \
        /opt/omniclip/deploy/omniclip-worker.service \
        /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now omniclip-web omniclip-worker
sudo systemctl status omniclip-web omniclip-worker
```

### 6. HTTPS di depan aplikasi

Salin `deploy/Caddyfile`, ganti `omniclip.example.com` dengan domain Anda
(atau nama `sslip.io` seperti `omniclip.203.0.113.10.sslip.io` bila belum punya
domain), lalu:

```bash
sudo cp /opt/omniclip/deploy/Caddyfile /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

Caddy mengambil sertifikat Let's Encrypt otomatis. Setelah domain hidup, isi
`APP_URL=https://domain-anda` di `.env` lalu restart layanan.

### 7. Daftarkan webhook Telegram

Bisa manual:

```bash
curl -X POST "https://api.telegram.org/bot<TOKEN>/setWebhook" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://domain-anda/api/telegram/webhook",
       "secret_token":"<TELEGRAM_WEBHOOK_SECRET>",
       "allowed_updates":["message","callback_query"]}'
```

Atau biarkan daemon `scripts/webhook_sync.py` yang mengurus (unit
`deploy/omniclip-webhook-sync.service`, cocok kalau memakai tunnel cloudflared
yang hostname-nya berubah-ubah):

```bash
sudo cp /opt/omniclip/deploy/omniclip-webhook-sync.service \
        /opt/omniclip/deploy/omniclip-tunnel.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now omniclip-tunnel omniclip-webhook-sync
```

### 8. Update kode

```bash
cd /opt/omniclip
sudo -u omniclip git pull
sudo -u omniclip .venv/bin/pip install -r requirements.txt
sudo systemctl restart omniclip-web omniclip-worker
```

Atau pakai `deploy/deploy.sh` (salin lewat SSH dari mesin Anda):

```bash
OMNICLIP_HOST=ubuntu@IP_VPS OMNICLIP_KEY=~/.ssh/kunci_vps bash deploy/deploy.sh
```

## Konfigurasi `.env`

Semua variabel dibaca dari `.env` (fallback) atau environment systemd. Daftar
lengkap ada di `.env.example`. Yang wajib:

| Variabel | Keterangan |
| --- | --- |
| `APP_URL` | URL publik aplikasi, dipakai untuk mendaftarkan webhook |
| `OMNICLIP_API_TOKEN` | Token Bearer untuk `/api/*`; wajib, request tanpa token ditolak 401 |
| `TELEGRAM_BOT_TOKEN` | Token dari BotFather |
| `TELEGRAM_CHAT_ID` | Chat tujuan default (ID pribadi/grup) |
| `TELEGRAM_WEBHOOK_SECRET` | Rahasia header `X-Telegram-Bot-Api-Secret-Token` |
| `TELEGRAM_ALLOWED_CHAT_IDS` | Daftar ID yang boleh memakai bot, pisah koma; kosong = semua boleh |

Provider AI (minimal satu diisi; urutan rantai diatur `AI_PRIMARY_PROVIDER`):

| Variabel | Keterangan |
| --- | --- |
| `AI_PRIMARY_PROVIDER` | `ninerouter` (default), `groq`, `gemini`, `ariaseta`, atau `tokenrouter` |
| `NINEROUTER_API_KEY` / `NINEROUTER_BASE_URL` / `NINEROUTER_MODEL` | provider utama bawaan |
| `XXNXROUTER_API_KEY`, `OPENROUTER_API_KEY`, `ARIASETA_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `TOKENROUTER_API_KEY` | fallback |

Analisis (paralel per potongan transkrip):

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `ANALYSIS_CHUNK_CHARS` | `8000` | karakter transkrip per panggilan AI. Groq free tier membatasi 8.000 token/menit; prompt sistem ~5.500 karakter, jadi 8.000 aman |
| `ANALYSIS_CONCURRENCY` | `3` | potongan yang dianalisis bersamaan |
| `ANALYSIS_CHUNK_RETRIES` | `2` | percobaan ulang per potongan yang gagal |
| `ANALYSIS_RETRY_COOLDOWN` | `60` | jeda dasar antar percobaan (dikali nomor ronde) |
| `CLIP_MAX_SECONDS` | `180` | plafon durasi klip. Ini batas aman, bukan target: prompt meminta model memilih durasi terpendek yang menuntaskan kalimat |

Media dan subtitle:

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `FFMPEG_BIN` / `FFPROBE_BIN` / `YTDLP_BIN` | `ffmpeg` / `ffprobe` / `yt-dlp` | path biner |
| `YTDLP_PROXY` | kosong | proxy untuk yt-dlp, mis. `http://127.0.0.1:40000` |
| `YTDLP_COOKIES` | kosong | file cookie Netscape untuk video yang butuh login |
| `FFMPEG_PROXY` | kosong | proxy untuk unduhan ffmpeg |
| `YTDLP_DOWNLOAD_ATTEMPTS` | `4` | unduhan sumber diulang dari awal sebanyak ini (proxy WARP sering balas 502) |
| `YTDLP_SUBTITLE_ATTEMPTS` | `4` | percobaan ambil track subtitle YouTube |
| `SUBTITLE_TIMING_SOURCE` | `whisper` | `transcript` memakai cue YouTube, `whisper` memakai Groq/OpenAI bila key ada |
| `GROQ_API_KEY` | kosong | Whisper (timing kata) sekaligus model teks Groq untuk koreksi ejaan dan terjemahan |
| `GROQ_CHAT_MODEL` | `openai/gpt-oss-120b` | model teks Groq |
| `SUBTITLE_SOURCE_LANGUAGE` | kosong | bahasa yang diucapkan di audio. Kosong = Whisper mendeteksi sendiri |
| `SUBTITLE_TRANSLATE` | `true` | terjemahkan caption ke bahasa yang dipilih pengguna |
| `SUBTITLE_ARIASETA_EDITOR` | `true` | perbaiki salah ejaan ASR (Groq dulu, Ariaseta cadangan) |
| `CLIP_RETENTION_DAYS` | `7` | klip lebih tua dihapus cron harian |

> **Catatan penting soal subtitle.** Bila `GROQ_API_KEY` kosong, timing kata
> diturunkan dari cue YouTube. Cue YouTube sering mengklaim durasi berlebihan
> (satu kata bisa ditarik 6 detik), jadi kode membatasi durasi per kata dan
> menolak menggabung baris melewati jeda hening. Hasilnya stabil, tetapi timing
> per kata terbaik tetap datang dari Whisper.

Output Whisper tidak langsung dipakai. Dua pola ditolak: frasa yang diulang di
seluruh klip (`is_hallucinated_transcription`) dan transkripsi yang terlalu
jarang untuk panjang klip (`is_sparse_transcription`, diukur terhadap durasi
klip bukan jarak kata pertama ke terakhir). Kalau ditolak, caption jatuh ke
transkrip YouTube yang tersimpan di job bila transkrip itu cukup padat; kalau
tidak, barulah Whisper dipakai apa adanya.

Kirim ke Telegram:

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `TELEGRAM_MAX_UPLOAD_BYTES` | `104857600` | batas unggah file ke Telegram (100 MB) |
| `TELEGRAM_DELETE_LOCAL_AFTER_UPLOAD` | `true` | hapus file lokal setelah terkirim |

Google Drive (opsional, untuk klip besar):

```
GOOGLE_DRIVE_CLIENT_ID=
GOOGLE_DRIVE_CLIENT_SECRET=
GOOGLE_DRIVE_REFRESH_TOKEN=
GOOGLE_DRIVE_FOLDER_ID=
```

## Menyiapkan bot Telegram

1. Chat **@BotFather** → `/newbot` → simpan token ke `TELEGRAM_BOT_TOKEN`.
2. Kirim satu pesan ke bot Anda, lalu buka
   `https://api.telegram.org/bot<TOKEN>/getUpdates` dan ambil `chat.id`.
   Simpan ke `TELEGRAM_CHAT_ID` dan `TELEGRAM_ALLOWED_CHAT_IDS`.
3. Daftarkan webhook (lihat langkah 7 di atas).
4. Uji koneksi:

```bash
.venv/bin/python scripts/check_chat.py       # bot bisa lihat chat?
.venv/bin/python scripts/verify_bot_delivery.py  # kirim + webhook
```

Kalau bot tidak membalas, cek `getWebhookInfo` dan log:
`sudo journalctl -u omniclip-web -f`.

## Cara memakai bot

### Cara tercepat: kirim link

Kirim link YouTube langsung ke bot. Awalan `gaming` atau `vlog` di pesan akan
mengubah gaya layout:

```
gaming https://www.youtube.com/watch?v=xxxxxxxxxxx
vlog https://youtu.be/xxxxxxxxxxx
```

Bot mengantrekan analisis, lalu membalas daftar klip dengan tombol:

```
🇮🇩 ID #7   🇬🇧 EN #7   🌐 Auto #7
```

Tekan salah satu tombol (atau ketik `/render 7 en`) dan klip akan dirender lalu
dikirim ke chat.

### Kampanye dengan brief

```
/campaign <link video> | <link brief atau teks brief> [| opsi]
```

Contoh:

```
/campaign https://youtu.be/xxxx | https://docs.google.com/document/d/xxxx/edit
```

Dengan aturan tambahan (dipisah `;`):

```
/campaign https://youtu.be/xxxx | Tonjolkan momen lucu | clip_count=3; min_duration=20; max_duration=45; aspect_ratio=9:16; subtitle_language=en; banned_words=judi,scam; required_elements=produk x
```

Ketik `/campaign` saja untuk alur bertahap (video dulu, brief kemudian).

| Opsi | Default | Arti |
| --- | --- | --- |
| `clip_count` | 3 | jumlah klip yang diusulkan |
| `min_duration` / `max_duration` | 15 / 60 | detik |
| `aspect_ratio` | `9:16` | `9:16`, `1:1`, `16:9` |
| `subtitle_language` | `id` | `id`, `en` |
| `banned_words` | – | kata yang tidak boleh muncul |
| `required_elements` | – | elemen yang wajib ada di klip |
| `name` | otomatis | nama kampanye |

### Perintah lain

| Perintah | Fungsi |
| --- | --- |
| `/start`, `/help`, `/bantuan` | daftar perintah |
| `/status` | 5 kampanye terakhir |
| `/render <id> [id\|en\|auto]` | render ulang klip tertentu |
| `/trend`, `/hunt`, `/cari <kata>` | cari video trending, mis. `/trend gaming` |
| `/cancel`, `/batal` | batalkan alur |

### Sumber video yang didukung

- Link YouTube (termasuk Shorts)
- Link file Google Drive dengan akses "Siapa saja yang memiliki link"
- Link MP4 publik / Dropbox
- Upload file MP4/MOV/MKV/WebM langsung ke chat (maks 20 MB dari Bot API)

## API internal

Semua endpoint butuh header `Authorization: Bearer $OMNICLIP_API_TOKEN`.

| Endpoint | Fungsi |
| --- | --- |
| `GET /health` | status aplikasi (tanpa token) |
| `POST /api/telegram/webhook` | penerima update Telegram (divalidasi secret) |
| `POST /api/process-video` | antrekan analisis: `{"url": "...", "chat_id": "...", "content_type": "auto"}` |
| `POST /api/render-clip` | render klip: `{"clip_id": 7, "chat_id": "...", "subtitle_language": "en"}` |
| `POST /api/campaign-clip` | buat kampanye: `{"video_url": "...", "brief": "...", "clip_count": 3}` |
| `POST /api/hunt-trends` | cari trend: `{"keyword": "gaming", "mode": "gaming", "limit": 1}` |
| `GET /api/jobs?limit=10` | daftar job terakhir |
| `GET /api/clips/<file>` | unduh klip |
| `GET /api/n8n/workflows` | status integrasi n8n |

Contoh:

```bash
curl -X POST http://127.0.0.1:9120/api/process-video \
  -H "Authorization: Bearer $OMNICLIP_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://www.youtube.com/watch?v=xxxxxxxxxxx","chat_id":"123456789"}'
```

## Cara kerja pipeline

1. **Ambil transkrip.** yt-dlp mengunduh caption (`--write-auto-subs
   --write-subs --sub-format srt`), dengan `--ignore-errors` dan beberapa
   percobaan karena YouTube sering membalas 429 untuk satu track saja. Bila
   `GROQ_API_KEY` diisi, audio diekstrak dan ditranskrip Whisper. Whisper
   diminta menulis bahasa yang **diucapkan** (`SUBTITLE_SOURCE_LANGUAGE`,
   kosong = deteksi otomatis); memaksa bahasa subtitle di sini membuat Whisper
   menerjemahkan dan timing-nya lepas dari suara.
2. **Analisis AI.** Transkrip diberi timestamp (`[HH:MM:SS] kalimat`), dipecah
   jadi potongan `ANALYSIS_CHUNK_CHARS`, lalu `ANALYSIS_CONCURRENCY` potongan
   dikirim bersamaan ke rantai provider. Provider yang gagal diulang di provider
   berikutnya, dan potongan yang tetap gagal dicoba ulang setelah jeda. Bila
   sebagian tetap gagal, pengguna diberi tahu bagian mana yang hilang dan hasil
   bagian lain tetap dipakai.
3. **Penjangkaran segmen.** Timestamp dari AI tidak dipercaya. Setiap segmen
   dicari ulang memakai `start_phrase`/`end_phrase` di daftar kata asli, lalu
   `start_time`, `end_time`, dan `keep_segments` dihitung ulang. Segmen yang
   frasanya tidak ditemukan dibuang.
4. **Pilih klip terbaik.** Setelah penjangkaran, top-N segmen diambil sesuai
   `clip_count` agar segmen halusinasi tidak menghabiskan kuota. Ringkasan
   analisis dikirim satu pesan per klip; satu pesan raksasa rawan ditolak
   Telegram dan menghilangkan seluruh batch tombol.
5. **Render.** ffmpeg memotong rentang, menyusun layout 9:16, membakar ASS,
   dan mengompres bila melebihi batas Telegram. Unduhan sumber diulang dari
   awal bila proxy membalas 502, dan jendela klip diunduh per 60 detik lalu
   disambung tanpa encode ulang: pada live VOD panjang, unduhan section
   tunggal mengembalikan video penuh tetapi audio berhenti di sekitar 100
   detik. Klip dengan audio lebih pendek dari video ditolak, bukan dikirim.
6. **Kirim.** Klip dikirim ke chat; file besar diunggah ke Google Drive bila
   dikonfigurasi. Semua panggilan Bot API memakai transport IPv4 karena
   `api.telegram.org` punya AAAA record yang tidak terjangkau dari sebagian VPS,
   dan handshake IPv6 yang menggantung pernah membuat klip selesai tidak pernah
   terkirim.

Detail subtitle:

- Baris maksimal 5 kata / 32 karakter, dipotong di tanda baca.
- Dua baris hanya digabung kalau jeda antar-fragmen di bawah 600 ms.
- Setiap baris minimal tampil 700 ms dan tidak pernah melewati awal baris
  berikutnya.
- Panjang tiap kata mengikuti panjang kata itu sendiri (±75 ms/karakter) di
  dalam rentang yang benar-benar bersuara. Kalau bahasa target berbeda,
  terjemahan tidak dibagi rata: jumlah kata terjemahan dibagi ke potongan
  kalimat yang ada suaranya menurut durasi potongan, jadi jeda tetap sunyi dan
  kata tidak mendahului pengucapan.
- Warna per kata: putih → kuning lewat `\t(delay,delay+60,\c&H0000D7FF&)`.
- Bahasa: bila bahasa target berbeda dari bahasa yang diucapkan, tiap kalimat
  diterjemahkan lewat model teks Groq, lalu kata hasil terjemahan disebar ke
  rentang waktu kalimat aslinya. Kalau terjemahan gagal total, caption tetap
  memakai teks asli, bukan campuran setengah terjemahan.
- CJK: font diganti otomatis (`fc-match`) karena Montserrat menggambar kotak
  kosong, ukuran 62 (bukan 78), dan kata digabung tanpa spasi.
- Layout vlog menaruh footage ukuran penuh di atas pita blur; margin caption
  dinaikkan ke 560 supaya blok dua baris tetap di pita itu, tidak menutupi
  gambar.

## n8n (opsional)

Telegram hanya mengizinkan satu webhook, jadi webhook tetap diarahkan ke Python.
Update yang tidak ditangani (link YouTube tanpa `/campaign`, perintah trend, chat
umum) bisa diteruskan ke n8n lewat `N8N_FORWARD_URL`. Kalau n8n mati, Python
menyelesaikan sendiri dan pengguna tetap dapat balasan. Detail ada di
[`deploy/n8n/README.md`](deploy/n8n/README.md).

Biarkan `N8N_FORWARD_URL` kosong kalau tidak butuh n8n; semua fitur inti tetap
jalan.

## Pengujian

```bash
.venv/bin/python -m pytest -q
```

Tes mencakup penjangkaran segmen, pemilihan track subtitle, pengelompokan baris
ASS, durasi kata, animasi warna, chunking transkrip, retry potongan analisis,
terjemahan subtitle, transport IPv4 Telegram, retry unduhan sumber, dan alur
webhook.

Beberapa skrip manual berguna saat debugging:

| Skrip | Fungsi |
| --- | --- |
| `scripts/check_chat.py` | validasi token bot + chat |
| `scripts/list_jobs.py` | ringkasan job terakhir |
| `scripts/show_settings.py` | provider dan model yang aktif |
| `scripts/smoke_ai.py` | uji cepat rantai provider |
| `scripts/smoke_api.py` | uji endpoint dengan token |
| `scripts/healthcheck.sh` | probe yt-dlp; kalau YouTube menolak exit IP, WARP di-reconnect. Di VPS dijalankan cron tiap 10 menit (`/etc/cron.d/omniclip-warp-health`) |

## Pemecahan masalah

**`yt-dlp` gagal, `LOGIN_REQUIRED` / `429`**
YouTube membatasi IP datacenter. Pasang proxy (`YTDLP_PROXY`,
`FFMPEG_PROXY`) dan/atau ekspor cookie browser ke file Netscape lalu isi
`YTDLP_COOKIES`. Cookie cepat kedaluwarsa; perbarui bila error kembali.
Proxy WARP bisa tetap "connect" sambil membalas 502 atau "Sign in to confirm
you're not a bot"; `scripts/healthcheck.sh` menangani kasus itu dengan
reconnect.

**Klip selesai tapi tidak sampai ke Telegram**
Host tanpa jalur IPv6 bisa menggantung di handshake ke `api.telegram.org`
karena resolver memilih AAAA record. Kode sudah memaksa IPv4; kalau masih
gagal, cek `journalctl -u omniclip-worker` untuk `sendVideo failed`.

**`Requested format is not available` / signature error**
yt-dlp butuh runtime JS (Deno atau Node). Pasang Deno, lalu pastikan yt-dlp
versi terbaru. Kode juga memakai `--remote-components ejs:github`.

**Subtitle hilang atau tidak sinkron**
Isi `GROQ_API_KEY` untuk timing kata dari Whisper. Tanpa itu, timing mengikuti
cue YouTube yang durasinya tidak akurat, dan log bisa menampilkan
`whisper coverage too low`. Pastikan juga `SUBTITLE_SOURCE_LANGUAGE` kosong atau
berisi bahasa yang benar-benar diucapkan; mengisinya dengan bahasa subtitle
membuat Whisper menerjemahkan, bukan mentranskripsi.

**Caption berhenti di tengah klip, sisa video sunyi**
Unduhan section yt-dlp pada live VOD panjang bisa mengembalikan video penuh
dengan audio yang berhenti di sekitar 100 detik. Render sekarang mengunduh
jendela klip per 60 detik, menyambungnya, dan menolak file yang audionya lebih
pendek dari videonya (`render audio is …s but video is …s`). Kalau pesan itu
muncul, cek `YTDLP_PROXY`/cookie: file sumbernya memang datang tidak lengkap.

**Klip kosong / "tidak bisa dipetakan ke transkrip"**
AI mengembalikan frasa yang tidak ada di transkrip. Naikkan kualitas model
provider atau turunkan `clip_count` agar pilihan lebih longgar.

**Render menggantung**
Worker serial; satu klip 45 detik butuh ±3–5 menit di 2 vCPU. Cek
`sudo journalctl -u omniclip-worker -f`. Waktu di unduhan bisa panjang karena
proxy yang tidak stabil: `YTDLP_DOWNLOAD_ATTEMPTS` mengulang dari awal, dan
percobaan terakhir mengunduh penuh lalu memotong lokal.

**Analisis lama / sebagian potongan gagal**
Rantai provider gratis sering balas 429/413/503. Turunkan
`ANALYSIS_CONCURRENCY` ke 1–2 bila provider menolak karena rate limit, dan
pastikan `ANALYSIS_CHUNK_CHARS` tetap di bawah kapasitas token per menit
penyedia. Potongan yang tetap gagal dilaporkan ke chat dengan nomor bagiannya.

**Webhook 403**
`TELEGRAM_WEBHOOK_SECRET` di server berbeda dengan `secret_token` saat
`setWebhook`. Daftarkan ulang dengan nilai yang sama.

**Bot membalas "Chat ini tidak diizinkan"**
Tambahkan ID chat ke `TELEGRAM_ALLOWED_CHAT_IDS` (pisah koma), atau kosongkan
variabel itu untuk mengizinkan semua.

**Klip tidak terkirim**
Ukuran melebihi `TELEGRAM_MAX_UPLOAD_BYTES` dan Google Drive belum
dikonfigurasi. Isi kredensial Drive, atau pakai `aspect_ratio`/kualitas render
yang lebih kecil.

> Host tanpa jalur IPv6 juga bisa membuat `sendVideo` menggantung sampai
> timeout; kode sudah memaksa IPv4 lewat `_IPv4Transport`.

## Lisensi

MIT — lihat [LICENSE](LICENSE).
