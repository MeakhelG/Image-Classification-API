"""
Membandingkan MobileNetV3-Small vs ResNet50 di CPU laptop kalian sendiri.
Hasilnya bisa dikutip sebagai BUKTI di docs/adr/001-pemilihan-model.md.

Jalankan (dari folder utama proyek, setelah torch & torchvision terpasang):
    python scripts/benchmark.py
Catatan: pertama kali akan mengunduh bobot kedua model (ResNet50 ~98 MB).
"""
import time

import torch
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet50_Weights,
    mobilenet_v3_small,
    resnet50,
)


def ukur(nama, builder, weights, ulangan=30):
    model = builder(weights=weights).eval()
    jumlah_param = sum(p.numel() for p in model.parameters())
    ukuran_mb = jumlah_param * 4 / 1_000_000  # float32 = 4 byte per parameter
    x = torch.randn(1, 3, 224, 224)

    with torch.inference_mode():
        for _ in range(5):  # pemanasan (tidak dihitung)
            model(x)
        mulai = time.perf_counter()
        for _ in range(ulangan):
            model(x)
        ms = (time.perf_counter() - mulai) / ulangan * 1000

    print(f"{nama:<20} parameter: {jumlah_param/1e6:5.1f} juta | "
          f"ukuran bobot: ~{ukuran_mb:5.1f} MB | waktu per gambar: {ms:6.1f} ms")


if __name__ == "__main__":
    print(f"torch {torch.__version__} | thread CPU: {torch.get_num_threads()}\n")
    ukur("MobileNetV3-Small", mobilenet_v3_small, MobileNet_V3_Small_Weights.DEFAULT)
    ukur("ResNet50", resnet50, ResNet50_Weights.DEFAULT)
