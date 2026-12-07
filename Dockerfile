# =============================================================================
# Dockerfile - Layanan API Klasifikasi Gambar (FastAPI + MobileNetV3-Small)
# Alasan pemilihan: docs/adr/002-pemilihan-packaging-docker.md
# =============================================================================

# [1] BASE IMAGE: Python 3.11 versi "slim" (kecil, tapi tetap berbasis Debian/glibc
#     sehingga kompatibel dengan wheel resmi PyTorch).
FROM python:3.11-slim

# [2] VARIABEL LINGKUNGAN
#   PYTHONDONTWRITEBYTECODE : jangan buat file .pyc (image lebih bersih)
#   PYTHONUNBUFFERED        : log langsung tampil di `docker logs`
#   PIP_NO_CACHE_DIR        : jangan simpan cache pip (image lebih kecil)
#   TORCH_HOME              : folder tempat bobot pretrained disimpan.
#                             Dipakai saat build (langkah 6) DAN saat run.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/torch-cache

# [3] FOLDER KERJA di dalam container
WORKDIR /code

# [4] PASANG PYTORCH VERSI CPU-ONLY (tanpa library CUDA/GPU).
#     Ini langkah terberat, jadi ditaruh PALING ATAS agar hasilnya di-cache Docker
#     dan tidak diulang selama versi di sini tidak berubah.
RUN pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu

# [5] PASANG DEPENDENSI LAIN (FastAPI, Uvicorn, dll). Salin requirements.txt dulu
#     (bukan seluruh kode) supaya layer ini ikut ter-cache saat kode saja yang berubah.
COPY requirements.txt .
RUN pip install -r requirements.txt

# [6] SALIN KODE APLIKASI
COPY app ./app

# [7] UNDUH BOBOT PRETRAINED SAAT BUILD (bukan saat container jalan).
#     Hasil: bobot sudah ada di /opt/torch-cache, jadi container bisa start
#     tanpa internet dan tidak gagal di tengah demo.
RUN python -c "from app.model import load_model; load_model()"

# [8] JALANKAN SEBAGAI USER BIASA (bukan root) - praktik keamanan dasar.
RUN useradd --create-home appuser
USER appuser

# [9] PORT yang dipakai layanan (dokumentasi; pemetaan port ada di `docker run -p`)
EXPOSE 8000

# [10] HEALTHCHECK: Docker akan memanggil GET /health secara berkala.
#      Memakai Python karena image slim tidak punya curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status == 200 else 1)"

# [11] PERINTAH START: jalankan FastAPI dengan Uvicorn.
#      host 0.0.0.0 wajib agar bisa diakses dari luar container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
