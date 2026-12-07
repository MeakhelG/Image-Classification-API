"""
app/main.py
===========
Lapisan API (FastAPI). File ini hanya mengurus HTTP: menerima file, memvalidasi,
memanggil model (app/model.py), lalu mengirim jawaban JSON.

Peta cepat isi file ini:
  [1] IMPORT              -> FastAPI, Pillow, dan fungsi model dari app/model.py
  [2] STARTUP             -> memuat model sekali saat server menyala
  [3] SKEMA RESPONS       -> bentuk JSON yang dikembalikan
  [4] GET  /health        -> cek status layanan
  [5] POST /predict       -> unggah gambar, dapat label + confidence
"""
import io
from contextlib import asynccontextmanager

# ---------------------------------------------------------------------------
# [1] IMPORT
# ---------------------------------------------------------------------------
from fastapi import FastAPI, File, HTTPException, UploadFile   # FastAPI
from PIL import Image, UnidentifiedImageError                   # Pillow: membaca file gambar
from pydantic import BaseModel                                  # skema/validasi respons

from app.model import MODEL_NAME, classify, load_model          # <-- fungsi dari app/model.py

# Batas ukuran upload supaya server tidak kehabisan memori.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


# ---------------------------------------------------------------------------
# [2] STARTUP: muat model SEKALI saat server menyala
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()  # <-- bobot dimuat di sini, jadi request pertama tidak lambat
    yield


app = FastAPI(
    title="Image Classification API",
    description="Klasifikasi gambar dengan MobileNetV3-Small pretrained (torchvision, ImageNet-1k).",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# [3] SKEMA RESPONS
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    model: str


class PredictResponse(BaseModel):
    label: str
    confidence: float


# ---------------------------------------------------------------------------
# [4] GET /health  -> cek status layanan
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Status"])
def health():
    """Jika server sudah menjawab 'ok', berarti model sudah berhasil dimuat
    (kalau gagal, server tidak akan sempat menyala)."""
    return HealthResponse(status="ok", model=MODEL_NAME)


# ---------------------------------------------------------------------------
# [5] POST /predict  -> unggah gambar, hasilnya label + confidence
# ---------------------------------------------------------------------------
# Sengaja memakai `def` (bukan `async def`): inferensi itu pekerjaan CPU yang
# berat, dan FastAPI akan menjalankan fungsi `def` di thread terpisah sehingga
# server tetap bisa menjawab /health selagi memproses gambar.
@app.post("/predict", response_model=PredictResponse, tags=["Prediksi"])
def predict(file: UploadFile = File(..., description="File gambar (jpg/png/webp/dll)")):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)  # baca 1 byte lebih untuk mendeteksi kelebihan ukuran

    if not data:
        raise HTTPException(status_code=400, detail="File kosong.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File terlalu besar (maksimal 10 MB).")

    # Validasi dengan cara yang paling andal: coba buka sebagai gambar.
    # (Header Content-Type dari klien bisa salah/dipalsukan, jadi tidak dipakai.)
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid.")

    label, confidence = classify(image)  # <-- panggil model (app/model.py)
    return PredictResponse(label=label, confidence=round(confidence, 4))
