"""Tes model ASLI (bukan mock). Pertama kali dijalankan akan mengunduh bobot ~10 MB."""
from PIL import Image

from app.model import classify, load_model


def test_model_dimuat_sekali_saja():
    assert load_model() is load_model()


def test_classify_mengembalikan_label_dan_confidence():
    img = Image.new("RGB", (300, 200), (120, 160, 200))
    label, confidence = classify(img)
    assert isinstance(label, str) and label != ""
    assert 0.0 <= confidence <= 1.0
