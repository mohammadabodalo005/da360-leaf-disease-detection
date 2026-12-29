import csv
import io
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from torch import nn
from torchvision import models, transforms

from database import BASE_DIR, UPLOADS_DIR, get_history, init_db, save_prediction

# المسارات والإعدادات والحدود
MODEL_PATH = BASE_DIR / "best_mobilenetv2.pth"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
METRICS_PATH = BASE_DIR / "test_metrics.json"
INDEX_PATH = BASE_DIR / "index.html"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_ORIGINS = ["http://127.0.0.1:8000", "http://localhost:8000"]
MAX_UPLOAD_MB, MAX_BATCH_FILES, MAX_USERNAME_LEN = 10, 10, 80
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

LOW_CONFIDENCE_THRESHOLD = 70.0
NARROW_MARGIN_THRESHOLD = 20.0
MIN_DISEASE_SPOT_PCT = 1.5
MIN_LEAF_COVERAGE_PCT = 25.0
BLUR_SHARPNESS_THRESHOLD = 50.0

CSV_HEADERS = [
    "id", "created_at", "user_name", "predicted_class", "plant", "condition",
    "confidence_pct", "is_healthy", "consent_given", "image_path", "latency_ms",
    "width", "height", "green_ratio_pct", "yellow_brown_ratio_pct", "brightness",
    "sharpness_score", "reliability_status", "alert_count", "diagnosis_report",
]

ADVICE_BY_KEYWORD = (
    ("virus", "Possible viral infection detected. Isolate affected plants, control insect vectors (such as whiteflies or aphids), and avoid reusing unsterilized tools."),
    ("bacterial", "Possible bacterial infection detected. Avoid overhead watering, remove severely affected leaves, and consult an agronomist regarding copper-based treatments."),
    ("mite", "Possible pest/mite damage detected. Inspect the underside of leaves and consider targeted miticide or insecticidal soap treatment."),
)
DEFAULT_ADVICE = (
    "Possible fungal or blight disease detected. Prune affected leaves, improve air "
    "circulation, keep foliage dry, and consult an agronomist for appropriate fungicide options."
)


# نماذج Pydantic لتوثيق /docs بدقة
class AlertItem(BaseModel):
    code: str
    severity: str
    title: str
    message: str


class TopPrediction(BaseModel):
    class_name: str
    plant: str
    condition: str
    confidence: float


class OpenCVFeatures(BaseModel):
    width: int
    height: int
    brightness: float
    sharpness_score: float
    is_blurry: bool
    green_ratio_pct: float
    yellow_brown_ratio_pct: float
    mean_hue: float
    mean_saturation: float
    mean_value: float


class PredictResponse(BaseModel):
    id: int
    user_name: str
    predicted_class: str
    plant: str
    condition: str
    confidence: float
    is_healthy: bool
    consent_given: bool
    image_path: str | None = None
    latency_ms: float
    top3: list[TopPrediction]
    features: OpenCVFeatures
    reliability_status: str
    alerts: list[AlertItem]
    diagnosis_report: str


class HealthResponse(BaseModel):
    status: str
    device: str
    classes_count: int
    model_file: str
    max_upload_mb: int
    max_batch_files: int


# التحقق من ملفات الموديل وتحميل الفئات الـ 25 والموديل
if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError("Missing best_mobilenetv2.pth or class_names.json in project folder.")

with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
    CLASS_NAMES: list[str] = json.load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = models.mobilenet_v2(weights=None)
MODEL.classifier[1] = nn.Linear(MODEL.classifier[1].in_features, len(CLASS_NAMES))
MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
MODEL.to(DEVICE).eval()

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# تهيئة قاعدة البيانات وتطبيق FastAPI
@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


init_db()
app = FastAPI(
    title="Leaf Disease Detection API",
    description="DA360 Capstone Project - FastAPI + OpenCV + MobileNetV2 + SQLite",
    version="1.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


# تفكيك اسم الفئة إلى اسم النبات وحالة الإصابة
def parse_class_name(raw_class: str) -> tuple[str, str, bool]:
    plant_raw, cond_raw = raw_class.split("___", 1) if "___" in raw_class else (raw_class, "Unknown")
    plant = plant_raw.replace("_", " ").strip()
    condition = cond_raw.replace("_", " ").strip()
    return plant, condition, condition.lower() == "healthy"


# استخراج خصائص الصورة عبر OpenCV
def extract_opencv_features(img_bgr: np.ndarray) -> dict[str, Any]:
    height, width = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    total = float(height * width) or 1.0
    green_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    spot_mask = cv2.inRange(hsv, np.array([10, 40, 30]), np.array([34, 255, 255]))
    return {
        "width": int(width),
        "height": int(height),
        "brightness": round(float(gray.mean()), 2),
        "sharpness_score": round(sharpness, 2),
        "is_blurry": bool(sharpness < BLUR_SHARPNESS_THRESHOLD),
        "green_ratio_pct": round((cv2.countNonZero(green_mask) / total) * 100.0, 2),
        "yellow_brown_ratio_pct": round((cv2.countNonZero(spot_mask) / total) * 100.0, 2),
        "mean_hue": round(float(hsv[:, :, 0].mean()), 2),
        "mean_saturation": round(float(hsv[:, :, 1].mean()), 2),
        "mean_value": round(float(hsv[:, :, 2].mean()), 2),
    }


# توليد تنبيهات الموثوقية التلقائية ومستوى الموثوقية الإجمالي
def build_alerts(
    condition: str,
    confidence: float,
    is_healthy: bool,
    features: dict[str, Any],
    top2_confidence: float | None = None,
) -> tuple[str, list[dict[str, str]]]:
    alerts: list[dict[str, str]] = []

    def add(code: str, severity: str, title: str, message: str) -> None:
        alerts.append({"code": code, "severity": severity, "title": title, "message": message})

    spot_pct = features.get("yellow_brown_ratio_pct")
    green_pct = features.get("green_ratio_pct")
    brightness = features.get("brightness")

    if confidence < LOW_CONFIDENCE_THRESHOLD:
        add("low_confidence", "warning", "Low Model Confidence",
            f"Confidence is {confidence:.2f}% (below {LOW_CONFIDENCE_THRESHOLD:.0f}%). Retake a centered, well-lit close-up of a single leaf.")
    if top2_confidence is not None and (confidence - top2_confidence) < NARROW_MARGIN_THRESHOLD:
        add("narrow_margin", "info", "Close Alternative Class",
            f"Top-2 confidence gap is {confidence - top2_confidence:.2f}%. Consider checking the top-3 candidates.")
    if not is_healthy and "mosaic" not in condition.lower() and spot_pct is not None and float(spot_pct) < MIN_DISEASE_SPOT_PCT:
        add("opencv_spot_mismatch", "warning", "OpenCV Visual Mismatch",
            f"Disease predicted with only {float(spot_pct):.2f}% yellow/brown area (< {MIN_DISEASE_SPOT_PCT:.1f}%). Possible domain-shift or background error.")
    if green_pct is not None and float(green_pct) < MIN_LEAF_COVERAGE_PCT:
        add("low_leaf_coverage", "info", "Low Green Leaf Coverage",
            f"Green leaf area is {float(green_pct):.2f}% (< {MIN_LEAF_COVERAGE_PCT:.0f}%). Crop closer to the leaf and reduce background clutter.")
    if features.get("is_blurry"):
        add("blurry_image", "warning", "Blurry Image Detected",
            f"Sharpness score is {features.get('sharpness_score')} (< {BLUR_SHARPNESS_THRESHOLD:.0f}). Use a clearer image for reliable results.")
    if brightness is not None and (float(brightness) < 40.0 or float(brightness) > 220.0):
        add("exposure_issue", "info", "Poor Lighting Exposure",
            f"Image brightness is {float(brightness):.1f}. Balanced natural lighting improves classification accuracy.")

    codes = {a["code"] for a in alerts}
    status = "low" if codes & {"low_confidence", "opencv_spot_mismatch"} else ("review" if alerts else "high")
    return status, alerts


# توليد نص تقرير التشخيص والتوصية
def build_diagnosis_report(
    plant: str, condition: str, confidence: float, is_healthy: bool,
    features: dict[str, Any], alerts: list[dict[str, str]],
) -> str:
    if is_healthy:
        advice = "The leaf appears healthy. Continue routine watering, balanced fertilization, and periodic monitoring to maintain plant health."
    else:
        cond = condition.lower()
        advice = next((msg for key, msg in ADVICE_BY_KEYWORD if key in cond), DEFAULT_ADVICE)
    note = f" Alerts: {', '.join(a['title'] for a in alerts)}." if alerts else ""
    return (
        f"Plant: {plant} | Diagnosis: {condition} | Confidence: {confidence:.2f}% | "
        f"Green Coverage: {features['green_ratio_pct']:.1f}% | "
        f"Yellow/Brown Areas: {features['yellow_brown_ratio_pct']:.1f}%. Recommendation: {advice}{note}"
    )


# دوال مساعدة مشتركة بين المسارات
def _enrich_row(row: dict[str, Any]) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    try:
        features = json.loads(row["features_json"]) if row.get("features_json") else {}
    except json.JSONDecodeError:
        features = {}
    status, alerts = build_alerts(
        str(row.get("condition", "")), float(row.get("confidence", 0.0)), bool(row["is_healthy"]), features
    )
    return features, status, alerts


def _safe_csv_cell(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value


async def _read_upload_safely(upload: UploadFile) -> bytes:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
    return data


# الدالة المركزية لتحليل صورة واحدة (تُستخدم في /predict و /predict/batch)
def analyze_image_bytes(image_bytes: bytes, filename: str, user_name: str, consent_given: bool) -> dict[str, Any]:
    img_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file. Please upload JPG, PNG, BMP, or WEBP.")

    start = time.perf_counter()
    features = extract_opencv_features(img_bgr)
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    tensor = EVAL_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(MODEL(tensor), dim=1)[0]
        top_probs, top_indices = torch.topk(probs, k=min(3, len(CLASS_NAMES)))
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    predicted_class = CLASS_NAMES[int(top_indices[0].item())]
    confidence = round(float(top_probs[0].item()) * 100.0, 2)
    top2_conf = round(float(top_probs[1].item()) * 100.0, 2) if len(top_probs) > 1 else None
    plant, condition, is_healthy = parse_class_name(predicted_class)

    top3 = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        p_name, p_cond, _ = parse_class_name(CLASS_NAMES[idx])
        top3.append({"class_name": CLASS_NAMES[idx], "plant": p_name, "condition": p_cond, "confidence": round(prob * 100.0, 2)})

    reliability_status, alerts = build_alerts(condition, confidence, is_healthy, features, top2_conf)
    diagnosis_report = build_diagnosis_report(plant, condition, confidence, is_healthy, features, alerts)

    # حفظ الصورة فقط عند موافقة المستخدم (Consent)
    saved_path: str | None = None
    if consent_given:
        ext = Path(filename or "leaf.jpg").suffix.lower()
        ext = ext if ext in ALLOWED_EXTENSIONS else ".jpg"
        safe_name = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}{ext}"
        with open(UPLOADS_DIR / safe_name, "wb") as out_file:
            out_file.write(image_bytes)
        saved_path = f"uploads/{safe_name}"

    clean_user = user_name.strip()[:MAX_USERNAME_LEN] or "Anonymous"
    record_id = save_prediction(
        clean_user, predicted_class, plant, condition, confidence, is_healthy,
        consent_given, saved_path, json.dumps(features), diagnosis_report, latency_ms,
    )
    return {
        "id": record_id, "user_name": clean_user, "predicted_class": predicted_class,
        "plant": plant, "condition": condition, "confidence": confidence,
        "is_healthy": is_healthy, "consent_given": consent_given, "image_path": saved_path,
        "latency_ms": latency_ms, "top3": top3, "features": features,
        "reliability_status": reliability_status, "alerts": alerts, "diagnosis_report": diagnosis_report,
    }


# مسارات الواجهة والفحص والتنبؤ والتصدير
@app.get("/")
def root():
    if INDEX_PATH.exists():
        return FileResponse(INDEX_PATH)
    return {"message": "Leaf Disease Detection API is running.", "docs": "/docs", "health": "/health",
            "predict": "/predict", "batch_predict": "/predict/batch", "history": "/history", "export_csv": "/export/csv"}


@app.get("/health", response_model=HealthResponse)
def health() -> dict[str, Any]:
    return {"status": "ok", "device": str(DEVICE), "classes_count": len(CLASS_NAMES),
            "model_file": MODEL_PATH.name, "max_upload_mb": MAX_UPLOAD_MB, "max_batch_files": MAX_BATCH_FILES}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="test_metrics.json not found.")
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...), user_name: str = Form("Anonymous"), consent_given: bool = Form(False)
) -> dict[str, Any]:
    data = await _read_upload_safely(file)
    return await run_in_threadpool(analyze_image_bytes, data, file.filename or "leaf.jpg", user_name, consent_given)


@app.post("/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...), user_name: str = Form("Anonymous"), consent_given: bool = Form(False)
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_BATCH_FILES} images allowed per batch.")

    start = time.perf_counter()
    results: list[dict[str, Any]] = []
    succeeded = failed = 0
    for upload in files:
        fname = upload.filename or "leaf.jpg"
        try:
            data = await _read_upload_safely(upload)
            pred = await run_in_threadpool(analyze_image_bytes, data, fname, user_name, consent_given)
            results.append({"filename": fname, "status": "ok", "prediction": pred})
            succeeded += 1
        except HTTPException as exc:
            results.append({"filename": fname, "status": "error", "detail": exc.detail})
            failed += 1

    return {"total": len(files), "succeeded": succeeded, "failed": failed,
            "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 2), "results": results}


@app.get("/history")
def history(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    rows = get_history(limit=limit)
    for row in rows:
        row["is_healthy"] = bool(row["is_healthy"])
        row["consent_given"] = bool(row["consent_given"])
        row["features"], row["reliability_status"], row["alerts"] = _enrich_row(row)
    return {"count": len(rows), "items": rows}


@app.get("/export/csv")
def export_csv(limit: int = Query(500, ge=1, le=1000)) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_HEADERS)
    for row in get_history(limit=limit):
        feat, status, alerts = _enrich_row(row)
        writer.writerow([
            row.get("id"), _safe_csv_cell(row.get("created_at", "")),
            _safe_csv_cell(row.get("user_name", "")), _safe_csv_cell(row.get("predicted_class", "")),
            _safe_csv_cell(row.get("plant", "")), _safe_csv_cell(row.get("condition", "")),
            row.get("confidence"), bool(row.get("is_healthy")), bool(row.get("consent_given")),
            _safe_csv_cell(row.get("image_path") or ""), row.get("latency_ms"),
            feat.get("width", ""), feat.get("height", ""), feat.get("green_ratio_pct", ""),
            feat.get("yellow_brown_ratio_pct", ""), feat.get("brightness", ""),
            feat.get("sharpness_score", ""), status, len(alerts),
            _safe_csv_cell(row.get("diagnosis_report", "")),
        ])
    return Response(
        content=("\ufeff" + buf.getvalue()).encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="predictions_export.csv"'},
    )
