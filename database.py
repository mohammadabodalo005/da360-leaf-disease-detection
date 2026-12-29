import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

# تحديد مسار ملف قاعدة البيانات ومجلد الصور الموافق على حفظها
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "leaf_disease.db"
UPLOADS_DIR = BASE_DIR / "uploads"
DB_TIMEOUT_SECONDS = 10.0


# فتح اتصال SQLite مع مهلة انتظار لتفادي قفل القاعدة عند الطلبات المتقاربة
def _connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH, timeout=DB_TIMEOUT_SECONDS)


# إنشاء مجلد الصور وجدول سجل الفحوصات إذا لم يكونا موجودين
def init_db() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    conn = _connect()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_name TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                plant TEXT NOT NULL,
                condition TEXT NOT NULL,
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 100),
                is_healthy INTEGER NOT NULL CHECK (is_healthy IN (0, 1)),
                consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
                image_path TEXT,
                features_json TEXT,
                diagnosis_report TEXT,
                latency_ms REAL CHECK (latency_ms IS NULL OR latency_ms >= 0),
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


# حفظ نتيجة فحص جديدة وإرجاع رقم السجل
def save_prediction(
    user_name: str,
    predicted_class: str,
    plant: str,
    condition: str,
    confidence: float,
    is_healthy: bool,
    consent_given: bool,
    image_path: str | None,
    features_json: str,
    diagnosis_report: str,
    latency_ms: float,
) -> int:
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = _connect()
    try:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                user_name, predicted_class, plant, condition, confidence,
                is_healthy, consent_given, image_path, features_json,
                diagnosis_report, latency_ms, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_name,
                predicted_class,
                plant,
                condition,
                confidence,
                int(is_healthy),
                int(consent_given),
                image_path,
                features_json,
                diagnosis_report,
                latency_ms,
                created_at,
            ),
        )
        conn.commit()
        if cursor.lastrowid is None:
            raise RuntimeError("Failed to retrieve inserted prediction ID.")
        return int(cursor.lastrowid)
    finally:
        conn.close()


# جلب آخر الفحوصات المحفوظة للعرض في سجل الواجهة
def get_history(limit: int = 50) -> list[dict[str, Any]]:
    safe_limit = max(1, min(int(limit), 1000))
    conn = _connect()
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


# تشغيل اختبار سريع لإنشاء القاعدة والمجلد عند تنفيذ الملف مباشرة
if __name__ == "__main__":
    init_db()
    print("Database ready at:", DB_PATH)
    print("Uploads folder ready at:", UPLOADS_DIR)
