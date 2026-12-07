"""
app/model.py
============
Bagian ini KHUSUS mengurus model: memuat bobot pretrained, preprocessing,
dan inferensi. File ini tidak tahu apa-apa soal HTTP/FastAPI.

Peta cepat isi file ini:
  [1] IMPORT LIBRARY      -> PyTorch + torchvision + Pillow
  [2] PILIH MODEL/BOBOT   -> MobileNetV3-Small (lihat docs/adr/001-pemilihan-model.md)
  [3] LOAD BOBOT          -> fungsi load_model()
  [4] PREPROCESSING       -> fungsi get_preprocess()
  [5] INFERENSI           -> fungsi classify()
"""
from functools import lru_cache

# ---------------------------------------------------------------------------
# [1] IMPORT LIBRARY
# ---------------------------------------------------------------------------
import torch                                                        # PyTorch (mesin inferensi)
from torchvision.models import (                                    # torchvision: arsitektur + bobot pretrained
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)
from PIL import Image                                               # Pillow: tipe gambar (hanya untuk type hint)

# ---------------------------------------------------------------------------
# [2] PILIH MODEL DAN BOBOT
# ---------------------------------------------------------------------------
# DEFAULT = bobot terbaik yang disediakan torchvision untuk arsitektur ini
# (dilatih di ImageNet-1k, 1000 kelas). Kita TIDAK melatih model sendiri.
MODEL_NAME = "mobilenet_v3_small"
WEIGHTS = MobileNet_V3_Small_Weights.DEFAULT


# ---------------------------------------------------------------------------
# [3] LOAD BOBOT
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)  # dipanggil berkali-kali pun, model hanya dimuat SEKALI
def load_model() -> torch.nn.Module:
    """Membuat arsitektur MobileNetV3-Small dan mengisinya dengan bobot pretrained.

    Pertama kali dijalankan, torchvision mengunduh file bobot (~10 MB) ke folder
    cache (lokasinya diatur oleh env TORCH_HOME). Di Docker, unduhan ini sudah
    dilakukan saat `docker build`, jadi saat container jalan tidak butuh internet.
    """
    model = mobilenet_v3_small(weights=WEIGHTS)  # <-- BARIS INI yang memuat bobot
    model.eval()  # mode inferensi (mematikan dropout dsb.)
    return model


# ---------------------------------------------------------------------------
# [4] PREPROCESSING
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_preprocess():
    """Transformasi gambar yang HARUS sama dengan saat model dilatih:
    resize -> center crop 224x224 -> jadi tensor -> normalisasi ImageNet.
    Sudah disediakan oleh torchvision lewat WEIGHTS.transforms()."""
    return WEIGHTS.transforms()


# ---------------------------------------------------------------------------
# [5] INFERENSI
# ---------------------------------------------------------------------------
def classify(image: Image.Image) -> tuple[str, float]:
    """Mengklasifikasikan satu gambar RGB.

    Return: (label, confidence)
      label      -> nama kelas ImageNet, contoh "tabby" atau "golden retriever"
      confidence -> probabilitas 0.0 - 1.0
    """
    model = load_model()
    preprocess = get_preprocess()

    batch = preprocess(image).unsqueeze(0)       # bentuk (1, 3, 224, 224)

    with torch.inference_mode():                 # tanpa gradient = lebih hemat memori & cepat
        logits = model(batch)                    # <-- BARIS INI yang menjalankan model
        probs = torch.softmax(logits, dim=1)[0]  # skor mentah -> probabilitas

    confidence, index = torch.max(probs, dim=0)  # ambil kelas dengan probabilitas tertinggi
    label = WEIGHTS.meta["categories"][index.item()]
    return label, float(confidence.item())
