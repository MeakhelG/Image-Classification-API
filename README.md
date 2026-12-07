# Image Classification API

Layanan API untuk mengklasifikasikan gambar memakai model **pretrained MobileNetV3-Small** (torchvision, dataset ImageNet 1000 kelas). Dibuat dengan **FastAPI** dan dijalankan dengan **Docker**. Tidak ada proses training.

> Proyek UAS Teknologi Perangkat Lunak (TPL), S2 Informatika UNESA.
>
> **Kelompok 2**
>
> | Nama | NIM |
> |---|---|
> | Laura Naily Tsabita | 26051905009 |
> | Teguh Arifianto | 26051905011 |
> | Hefri Maulana Rizka | 26051905015 |
> | Meakhel Gunawan | 26051905019 |

---

## 1. Endpoint

| Method | Path | Fungsi | Hasil |
|---|---|---|---|
| `GET` | `/health` | Cek apakah layanan hidup | `{"status": "ok", "model": "mobilenet_v3_small"}` |
| `POST` | `/predict` | Unggah gambar, dapat prediksi | `{"label": "tabby", "confidence": 0.8123}` |
| `GET` | `/docs` | Halaman Swagger (uji API lewat browser) | halaman web |

`/predict` menerima **multipart/form-data** dengan satu field bernama **`file`**.

---

## 2. Cara menjalankan

### A. Dengan Docker (disarankan)

Prasyarat: **Docker Desktop** sudah terpasang dan sedang berjalan.

```bash
# 1. Build image (pertama kali butuh beberapa menit: mengunduh PyTorch dan bobot model)
docker build -t image-classifier .

# 2. Jalankan container
docker run --rm -p 8000:8000 --name image-api image-classifier
```

Jika di terminal muncul `Uvicorn running on http://0.0.0.0:8000`, layanan sudah siap.
Buka **http://localhost:8000/docs** di browser.

Untuk menghentikan: tekan `Ctrl + C` di terminal tersebut.

### B. Tanpa Docker (untuk pengembangan)

Prasyarat: Python 3.11 atau 3.12.

```bash
# 1. Buat dan aktifkan virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Mac/Linux

# 2. Pasang PyTorch + torchvision, lalu dependensi lain
pip install torch torchvision
pip install -r requirements-dev.txt

# 3. Jalankan server
uvicorn app.main:app --reload
```

Buka **http://localhost:8000/docs**.

---

## 3. Cara mencoba API (tanpa Postman)

### Cara 1 — Swagger UI (paling mudah, tanpa instal apa pun)

1. Buka **http://localhost:8000/docs** di browser.
2. Klik **`POST /predict`** → **Try it out**.
3. Di kolom `file` klik **Choose File**, pilih gambar → **Execute**.
4. Hasil muncul di bagian **Response body**.

### Cara 2 — curl

```bash
# Cek status
curl http://localhost:8000/health

# Kirim gambar
curl -X POST -F "file=@kucing.jpg" http://localhost:8000/predict
```

> **Windows PowerShell:** tulis `curl.exe` (bukan `curl`), karena `curl` di PowerShell adalah alias perintah lain:
> `curl.exe -X POST -F "file=@kucing.jpg" http://localhost:8000/predict`

### Cara 3 — Python

```python
import requests
with open("kucing.jpg", "rb") as f:
    r = requests.post("http://localhost:8000/predict", files={"file": f})
print(r.json())
```

### Contoh respons

```json
{ "label": "tabby", "confidence": 0.8123 }
```

| Kode | Arti |
|---|---|
| `200` | Berhasil |
| `400` | File kosong atau bukan gambar yang valid |
| `413` | File lebih dari 10 MB |
| `422` | Field `file` tidak dikirim |

---

## 4. Testing otomatis

Proyek ini sudah punya tes otomatis (`pytest`) di folder `tests/`:

```bash
pip install -r requirements-dev.txt     # jika belum
pytest -v
```

| File | Isi | Catatan |
|---|---|---|
| `tests/test_api.py` | Tes `/health`, `/predict` sukses, file bukan gambar, file kosong, tanpa file, file terlalu besar | Model di-*mock*, cepat, tanpa unduhan |
| `tests/test_model.py` | Tes model asli: dimuat sekali, mengembalikan label dan confidence 0-1 | Pertama kali mengunduh bobot ~10 MB |

### Benchmark model (opsional, bukti untuk ADR-001)

`scripts/benchmark.py` mengukur waktu inferensi per gambar dan ukuran bobot dari 4 model: MobileNetV3-Small, MobileNetV3-Large, EfficientNet-B0, dan ResNet50. Secara bawaan memakai bobot acak karena kecepatan dan ukuran hanya bergantung pada arsitektur, sehingga **tidak ada unduhan sama sekali**.

Cara termudah: jalankan di dalam image Docker yang sudah jadi (PowerShell, dari folder utama proyek):

```powershell
Get-Content scripts\benchmark.py | docker run --rm -i image-classifier python -
```

Atau langsung di laptop (setelah `pip install torch torchvision`): `python scripts/benchmark.py`.

---

## 5. Peta kode: bagian mana melakukan apa?

```
Klien (curl / Swagger)
        │  POST /predict (file gambar)
        ▼
 app/main.py ── validasi file, buka dengan Pillow
        │  classify(image)
        ▼
 app/model.py ── preprocessing → model MobileNetV3 → softmax → label + confidence
        │
        ▼
 JSON {"label": ..., "confidence": ...}
```

| Yang dicari | File | Bagian |
|---|---|---|
| **Endpoint `GET /health`** | `app/main.py` | fungsi `health()` (bagian `[4]`) |
| **Endpoint `POST /predict`** | `app/main.py` | fungsi `predict()` (bagian `[5]`) |
| **Import library** (PyTorch, torchvision, Pillow) | `app/model.py` | bagian `[1]` |
| **Pemilihan model dan bobot** | `app/model.py` | `WEIGHTS = MobileNet_V3_Small_Weights.DEFAULT` (bagian `[2]`) |
| **Load bobot** | `app/model.py` | `load_model()` → baris `mobilenet_v3_small(weights=WEIGHTS)` (bagian `[3]`) |
| **Preprocessing gambar** | `app/model.py` | `get_preprocess()` (bagian `[4]`) |
| **Menjalankan model (inferensi)** | `app/model.py` | `classify()` → baris `model(batch)` (bagian `[5]`) |
| **Model dipanggil dari API** | `app/main.py` | baris `classify(image)` di dalam `predict()`; `load_model()` di `lifespan` saat startup |
| **Konfigurasi Docker** | `Dockerfile` | langkah bernomor `[1]`-`[11]` |

---

## 6. Struktur proyek

```
.
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI: endpoint /health dan /predict
│   └── model.py           # Load bobot, preprocessing, inferensi
├── tests/
│   ├── test_api.py        # tes endpoint (model di-mock)
│   └── test_model.py      # tes model asli
├── docs/adr/
│   ├── 001-pemilihan-model.docx
│   └── 002-pemilihan-packaging-docker.docx
├── scripts/
│   └── benchmark.py       # ukur kecepatan dan ukuran 4 model kandidat (bukti untuk ADR-001)
├── Dockerfile
├── .dockerignore
├── requirements.txt       # dependensi layanan (tanpa torch, lihat Dockerfile)
├── requirements-dev.txt   # + pytest, httpx
├── pytest.ini
└── README.md
```

---

## 7. Keputusan teknologi (ADR)

| ADR | Isi singkat |
|---|---|
| [ADR-001: Pemilihan model](docs/adr/001-pemilihan-model.docx) | MobileNetV3-Small dipilih, ResNet50 / MobileNetV3-Large / EfficientNet-B0 ditolak |
| [ADR-002: Packaging Docker](docs/adr/002-pemilihan-packaging-docker.docx) | `python:3.11-slim` + PyTorch CPU-only + bobot diunduh saat build; CUDA / image penuh / Alpine ditolak |

---

## 8. Pemecahan masalah

| Masalah | Penyebab dan solusi |
|---|---|
| `docker: error during connect` | Docker Desktop belum berjalan. Buka Docker Desktop dulu. |
| `port is already allocated` | Port 8000 dipakai aplikasi lain. Pakai `-p 8080:8000` lalu buka `localhost:8080`. |
| Build sangat lama di awal | Normal: mengunduh PyTorch (~200 MB). Build berikutnya jauh lebih cepat berkat cache. |
| `422 Unprocessable Entity` | Nama field harus tepat `file`. |
| `400 File bukan gambar yang valid` | File rusak atau bukan gambar (jpg/png/webp/dll). |
| Prediksi tampak salah | Wajar. Model kecil dan hanya mengenal 1000 kelas ImageNet; akurasi bukan target tugas ini. |
