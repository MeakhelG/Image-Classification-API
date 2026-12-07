r"""
Benchmark 4 model kandidat di CPU: MobileNetV3-Small, MobileNetV3-Large,
EfficientNet-B0, dan ResNet50. Hasilnya dipakai sebagai BUKTI di ADR-001.

Yang diukur:
  - Waktu inferensi per gambar (ms): 1 gambar 224x224, tanpa gradient,
    sama seperti yang dilakukan layanan kita di app/model.py.
  - Ukuran bobot (MB): dihitung dari isi state_dict model (angka yang sama
    dengan yang ditulis di dokumentasi torchvision).

PENTING: kecepatan dan ukuran bobot hanya bergantung pada ARSITEKTUR, bukan
pada isi bobotnya. Karena itu, secara bawaan skrip ini memakai bobot acak
(weights=None) sehingga TIDAK ADA unduhan bobot sama sekali (hemat kuota).
Pakai --pretrained hanya kalau ingin bobot asli (mengunduh sekitar 150 MB).

Cara menjalankan (pilih salah satu):

  A. Di dalam image Docker yang sudah jadi (PyTorch CPU sudah ada, kuota 0 MB).
     Jalankan dari folder utama proyek, di PowerShell:
         Get-Content scripts\benchmark.py | docker run --rm -i image-classifier python -

  B. Langsung di laptop (butuh pip install torch torchvision):
         python scripts/benchmark.py
"""
import argparse
import statistics
import time

import torch
from torchvision import models

# (nama tampil, fungsi pembuat model, kelas bobot pretrained)
KANDIDAT = [
    ("MobileNetV3-Small", models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights),
    ("MobileNetV3-Large", models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights),
    ("EfficientNet-B0", models.efficientnet_b0, models.EfficientNet_B0_Weights),
    ("ResNet50", models.resnet50, models.ResNet50_Weights),
]


def koma(angka: float, desimal: int = 1) -> str:
    """Format angka dengan koma desimal (gaya Indonesia), mis. 12,3."""
    return f"{angka:.{desimal}f}".replace(".", ",")


def ukuran_bobot_mb(model: torch.nn.Module) -> float:
    """Ukuran seluruh isi state_dict (parameter + buffer) dalam MB."""
    total_byte = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    return total_byte / (1024 * 1024)


def ukur(builder, kelas_bobot, pretrained: bool, warmup: int, ulangan: int):
    bobot = kelas_bobot.DEFAULT if pretrained else None
    model = builder(weights=bobot).eval()
    jumlah_param = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, 3, 224, 224)  # 1 gambar RGB 224x224

    waktu_ms = []
    with torch.inference_mode():
        for _ in range(warmup):          # pemanasan, tidak dihitung
            model(x)
        for _ in range(ulangan):
            mulai = time.perf_counter()
            model(x)
            waktu_ms.append((time.perf_counter() - mulai) * 1000)

    return {
        "param_juta": jumlah_param / 1e6,
        "ukuran_mb": ukuran_bobot_mb(model),
        "median": statistics.median(waktu_ms),
        "rata2": statistics.mean(waktu_ms),
        "min": min(waktu_ms),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark 4 model kandidat di CPU")
    parser.add_argument("--pretrained", action="store_true", help="pakai bobot asli (mengunduh ~150 MB)")
    parser.add_argument("--ulangan", type=int, default=50, help="jumlah pengukuran per model (default 50)")
    parser.add_argument("--warmup", type=int, default=10, help="jumlah pemanasan per model (default 10)")
    args = parser.parse_args()

    print(f"torch {torch.__version__} | thread CPU: {torch.get_num_threads()} | "
          f"bobot: {'pretrained' if args.pretrained else 'acak (tanpa unduhan)'} | "
          f"{args.ulangan} pengukuran/model")
    print("Tutup aplikasi berat dulu supaya hasilnya stabil. Mohon tunggu...\n")

    hasil = []
    for nama, builder, kelas_bobot in KANDIDAT:
        print(f"Mengukur {nama} ...", flush=True)
        hasil.append((nama, ukur(builder, kelas_bobot, args.pretrained, args.warmup, args.ulangan)))

    print("\n=== HASIL LENGKAP ===")
    print(f"{'Model':<20}{'Param (juta)':>14}{'Bobot (MB)':>12}{'Median (ms)':>13}{'Rata2 (ms)':>12}{'Min (ms)':>10}")
    for nama, h in hasil:
        print(f"{nama:<20}{h['param_juta']:>14.1f}{h['ukuran_mb']:>12.1f}"
              f"{h['median']:>13.1f}{h['rata2']:>12.1f}{h['min']:>10.1f}")

    print("\n=== SALIN KE TABEL ADR-001 (waktu = median) ===")
    print("Model | Waktu per gambar (CPU) | Ukuran bobot")
    for nama, h in hasil:
        print(f"{nama} | {koma(h['median'])} ms | {koma(h['ukuran_mb'])} MB")

    cepat = min(hasil, key=lambda r: r[1]["median"])
    lambat = max(hasil, key=lambda r: r[1]["median"])
    print(f"\nTercepat: {cepat[0]} | Terlambat: {lambat[0]} "
          f"({lambat[1]['median'] / cepat[1]['median']:.1f}x lebih lambat)")


if __name__ == "__main__":
    main()
