import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import database
import main


def _png(color=(40, 180, 40)) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((224, 224, 3), color, dtype=np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    temp_uploads = tmp_path / "uploads"
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(database, "UPLOADS_DIR", temp_uploads)
    monkeypatch.setattr(main, "UPLOADS_DIR", temp_uploads)
    database.init_db()
    with TestClient(main.app) as c:
        yield c, temp_uploads


def test_helpers_and_alerts():
    assert main.parse_class_name("Grape___healthy") == ("Grape", "healthy", True)
    img = np.full((120, 160, 3), (40, 180, 40), dtype=np.uint8)
    assert main.extract_opencv_features(img)["green_ratio_pct"] > 50.0

    clean = {"green_ratio_pct": 60.0, "yellow_brown_ratio_pct": 1.0, "brightness": 120.0, "sharpness_score": 250.0, "is_blurry": False}
    assert main.build_alerts("healthy", 99.0, True, clean)[0] == "high"

    risky = {"green_ratio_pct": 15.0, "yellow_brown_ratio_pct": 0.3, "brightness": 25.0, "sharpness_score": 10.0, "is_blurry": True}
    status, alerts = main.build_alerts("Late blight", 55.0, False, risky, top2_confidence=45.0)
    assert status == "low" and len(alerts) == 6
    assert "Alerts:" in main.build_diagnosis_report("Tomato", "Late blight", 55.0, False, risky, alerts)
    assert main._safe_csv_cell("=SUM(A1)") == "'=SUM(A1)"


def test_routes_and_consent(client, monkeypatch):
    c, uploads = client
    png = _png()

    assert c.get("/").status_code == 200
    assert c.get("/health").json()["classes_count"] == len(main.CLASS_NAMES)
    assert c.get("/metrics").status_code in {200, 404}
    assert c.post("/predict", files={"file": ("e.png", b"", "image/png")}).status_code == 400
    assert c.post("/predict", files={"file": ("b.png", b"bad", "image/png")}).status_code == 400

    r_no = c.post("/predict", files={"file": ("l.png", png, "image/png")}, data={"user_name": "=Ali", "consent_given": "false"})
    assert r_no.status_code == 200 and r_no.json()["image_path"] is None and list(uploads.iterdir()) == []

    r_yes = c.post("/predict", files={"file": ("l.png", png, "image/png")}, data={"user_name": "Ali", "consent_given": "true"})
    assert r_yes.status_code == 200 and len(list(uploads.iterdir())) == 1

    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    assert c.post("/predict", files={"file": ("big.png", b"x" * 20, "image/png")}).status_code == 413


def test_batch_history_and_csv(client):
    c, _ = client
    png = _png()
    batch = c.post(
        "/predict/batch",
        files=[("files", ("a.png", png, "image/png")), ("files", ("b.png", b"bad", "image/png"))],
        data={"user_name": "=User"},
    )
    assert batch.status_code == 200 and batch.json()["succeeded"] == 1 and batch.json()["failed"] == 1
    assert "reliability_status" in c.get("/history?limit=10").json()["items"][0]
    csv_resp = c.get("/export/csv?limit=10")
    assert csv_resp.status_code == 200 and "'=User" in csv_resp.text
