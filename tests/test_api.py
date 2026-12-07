"""Tes endpoint API. Model di-mock, jadi tes ini cepat dan tidak butuh unduh bobot."""
import io

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main

client = TestClient(main.app)


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_sukses(monkeypatch):
    monkeypatch.setattr(main, "classify", lambda image: ("tabby", 0.91234))
    r = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json() == {"label": "tabby", "confidence": 0.9123}


def test_predict_file_bukan_gambar():
    r = client.post("/predict", files={"file": ("a.txt", b"halo dunia", "text/plain")})
    assert r.status_code == 400


def test_predict_file_kosong():
    r = client.post("/predict", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_tanpa_file():
    r = client.post("/predict")
    assert r.status_code == 422


def test_predict_file_terlalu_besar(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    r = client.post("/predict", files={"file": ("a.png", b"x" * 100, "image/png")})
    assert r.status_code == 413
