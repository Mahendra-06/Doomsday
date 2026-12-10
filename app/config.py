"""Application configuration loaded from environment variables and defaults."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
PHOTOS_DIR = DATA_DIR / "photos"
STATIC_DIR = BASE_DIR / "static"
DB_PATH = DATA_DIR / "library_attendance.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.45"))
COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "60"))
LIBRARY_CAPACITY = int(os.getenv("LIBRARY_CAPACITY", "150"))
AUTO_CLOSE_HOURS = int(os.getenv("AUTO_CLOSE_HOURS", "6"))
LIBRARY_CLOSING_TIME = os.getenv("LIBRARY_CLOSING_TIME", "22:00")
FACE_MODEL = os.getenv("FACE_MODEL", "buffalo_s")
ENABLE_INSIGHTFACE = os.getenv("ENABLE_INSIGHTFACE", "true").lower() in {"1", "true", "yes"}
LIVENESS_ENABLED = os.getenv("LIVENESS_ENABLED", "true").lower() in {"1", "true", "yes"}
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_PASS = os.getenv("SMTP_PASS", "").strip()
LIBRARIAN_EMAIL = os.getenv("LIBRARIAN_EMAIL", "librarian@college.edu").strip()
