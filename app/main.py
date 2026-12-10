"""FastAPI application entrypoint, routes, lifespan startup, and static mounting."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import analytics, services
from app.config import ADMIN_PASSWORD, LIVENESS_ENABLED, PHOTOS_DIR, STATIC_DIR
from app.db import AttendanceMethod, SessionLocal, Student, get_db, init_db
from app.face_engine import FaceDetectionError, FaceEngine, decode_base64_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smart_library.main")


async def _auto_close_loop() -> None:
    """Background task running every 5 minutes to auto-close stale sessions."""
    while True:
        try:
            db = SessionLocal()
            try:
                services.auto_close_stale_sessions(db)
            finally:
                db.close()
        except Exception as exc:
            logger.error("Auto-close background loop error: %s", exc)
        await asyncio.sleep(300)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    engine = FaceEngine.get_instance()
    db = SessionLocal()
    try:
        engine.refresh_cache(db)
    finally:
        db.close()

    bg_task = asyncio.create_task(_auto_close_loop())
    yield
    bg_task.cancel()
    try:
        await bg_task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="AI-Powered Smart Library Attendance System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Pydantic Schemas ----------

class EnrollBase64Request(BaseModel):
    roll_no: str
    name: str
    branch: str
    year: int
    email: str
    consent: bool = True
    images: list[str]


class RecognizeRequest(BaseModel):
    frame: str
    session_id: str = "kiosk-1"
    bypass_liveness: bool = False


class ManualCheckinRequest(BaseModel):
    roll_no: str


class AdminLoginRequest(BaseModel):
    password: str


class SettingsUpdateRequest(BaseModel):
    threshold: Optional[float] = None
    cooldown: Optional[int] = None
    capacity: Optional[int] = None
    closing_time: Optional[str] = None


# ---------- Page Routes ----------

@app.get("/", include_in_schema=False)
def root_page():
    return FileResponse(STATIC_DIR / "kiosk.html")


@app.get("/kiosk", include_in_schema=False)
def kiosk_page():
    return FileResponse(STATIC_DIR / "kiosk.html")


@app.get("/enroll", include_in_schema=False)
def enroll_page():
    return FileResponse(STATIC_DIR / "enroll.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC_DIR / "admin.html")


# ---------- Health & Config ----------

@app.get("/api/health")
def health(db: Session = Depends(get_db)) -> dict[str, Any]:
    engine = FaceEngine.get_instance()
    settings = services.get_runtime_settings(db)
    return {
        "status": "ok",
        "face_backend": engine.backend_name,
        "enrolled_count": len(engine.student_ids),
        "liveness_enabled": LIVENESS_ENABLED,
        "settings": settings,
    }


# ---------- Enrollment & Student Management ----------

@app.post("/api/enroll")
async def enroll_student_endpoint(
    roll_no: str = Form(...),
    name: str = Form(...),
    branch: str = Form(...),
    year: int = Form(...),
    email: str = Form(...),
    consent: bool = Form(True),
    images: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_images = [await img.read() for img in images]
    engine = FaceEngine.get_instance()
    try:
        student = services.enroll_student(
            db=db,
            face_engine=engine,
            roll_no=roll_no,
            name=name,
            branch=branch,
            year=year,
            email=email,
            consent=consent,
            images=raw_images,
        )
    except (ValueError, FaceDetectionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "enrolled",
        "student": {
            "id": student.id,
            "roll_no": student.roll_no,
            "name": student.name,
            "branch": student.branch,
            "year": student.year,
            "email": student.email,
            "photo_path": student.photo_path,
        },
    }


@app.post("/api/enroll-json")
def enroll_student_json(
    payload: EnrollBase64Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    engine = FaceEngine.get_instance()
    try:
        student = services.enroll_student(
            db=db,
            face_engine=engine,
            roll_no=payload.roll_no,
            name=payload.name,
            branch=payload.branch,
            year=payload.year,
            email=payload.email,
            consent=payload.consent,
            images=payload.images,
        )
    except (ValueError, FaceDetectionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "enrolled",
        "student": {
            "id": student.id,
            "roll_no": student.roll_no,
            "name": student.name,
            "branch": student.branch,
            "year": student.year,
            "email": student.email,
            "photo_path": student.photo_path,
        },
    }


@app.get("/api/students")
def list_students(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(Student).order_by(Student.created_at.desc()).all()
    return [
        {
            "id": s.id,
            "roll_no": s.roll_no,
            "name": s.name,
            "branch": s.branch,
            "year": s.year,
            "email": s.email,
            "photo_path": s.photo_path,
            "created_at": s.created_at.isoformat(),
        }
        for s in rows
    ]


@app.delete("/api/students/{student_id}")
def delete_student(student_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    engine = FaceEngine.get_instance()
    deleted = services.delete_student_data(db, engine, student_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Student not found")
    return {"status": "deleted", "student_id": student_id}


# ---------- Recognition & Attendance ----------

@app.post("/api/recognize")
def recognize_face(payload: RecognizeRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    engine = FaceEngine.get_instance()
    settings = services.get_runtime_settings(db)

    try:
        img_bgr = decode_base64_image(payload.frame)
    except FaceDetectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    det = engine.detect_kiosk_face(img_bgr)
    if not det["found"]:
        return {
            "status": "no_face",
            "student": None,
            "action": "NONE",
            "score": 0.0,
            "liveness": {"passed": False, "mode": "none", "reason": "No face detected"},
            "warning": det["warning"],
        }

    face = det["face"]
    if LIVENESS_ENABLED and not payload.bypass_liveness:
        liveness = engine.check_liveness(img_bgr, face, session_id=payload.session_id)
        if not liveness["passed"]:
            return {
                "status": "liveness_pending",
                "student": None,
                "action": "NONE",
                "score": 0.0,
                "liveness": liveness,
                "warning": det["warning"],
            }
    else:
        liveness = {"passed": True, "mode": "disabled", "reason": "Liveness check bypassed"}

    student_id, best_score = engine.match(face["embedding"], threshold=settings["threshold"])
    if student_id is None:
        services.log_unknown_event(db, best_score)
        return {
            "status": "unknown",
            "student": None,
            "action": "NONE",
            "score": round(best_score, 3),
            "liveness": liveness,
            "warning": det["warning"],
        }

    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        return {
            "status": "unknown",
            "student": None,
            "action": "NONE",
            "score": round(best_score, 3),
            "liveness": liveness,
            "warning": det["warning"],
        }

    att_result = services.process_attendance_toggle(
        db=db,
        student=student,
        method=AttendanceMethod.face,
        cooldown_seconds=settings["cooldown"],
    )

    return {
        "status": "cooldown" if att_result.get("cooldown") else "recognized",
        "student": {
            "id": student.id,
            "roll_no": student.roll_no,
            "name": student.name,
            "branch": student.branch,
            "year": student.year,
            "photo_path": student.photo_path,
        },
        "action": att_result["action"],
        "message": att_result["message"],
        "duration_min": att_result.get("duration_min"),
        "cooldown_remaining": att_result.get("cooldown_remaining"),
        "score": round(best_score, 3),
        "liveness": liveness,
        "warning": det["warning"],
    }


@app.post("/api/manual-checkin")
def manual_checkin(payload: ManualCheckinRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    clean_roll = payload.roll_no.strip().upper()
    student = db.query(Student).filter(Student.roll_no == clean_roll).first()
    if not student:
        raise HTTPException(status_code=404, detail=f"No enrolled student found with roll number {clean_roll}.")

    settings = services.get_runtime_settings(db)
    att_result = services.process_attendance_toggle(
        db=db,
        student=student,
        method=AttendanceMethod.manual,
        cooldown_seconds=settings["cooldown"],
    )
    return {
        "status": "cooldown" if att_result.get("cooldown") else "ok",
        "student": {
            "id": student.id,
            "roll_no": student.roll_no,
            "name": student.name,
            "branch": student.branch,
            "year": student.year,
            "photo_path": student.photo_path,
        },
        "action": att_result["action"],
        "message": att_result["message"],
        "duration_min": att_result.get("duration_min"),
    }


# ---------- Admin, Occupancy & Logs ----------

@app.post("/api/admin/login")
def admin_login(payload: AdminLoginRequest) -> dict[str, Any]:
    if payload.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid admin password.")
    return {"status": "ok", "authenticated": True}


@app.get("/api/occupancy")
def occupancy(db: Session = Depends(get_db)) -> dict[str, Any]:
    return services.get_occupancy_data(db)


@app.get("/api/summary")
def dashboard_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    return services.get_dashboard_summary(db)


@app.get("/api/logs")
def recent_logs(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return services.get_recent_logs(db, limit=limit)


@app.get("/api/settings")
def get_settings(db: Session = Depends(get_db)) -> dict[str, Any]:
    return services.get_runtime_settings(db)


@app.post("/api/settings")
def update_settings(payload: SettingsUpdateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    return services.update_runtime_settings(db, payload.model_dump())


@app.post("/api/auto-close")
def trigger_auto_close(db: Session = Depends(get_db)) -> dict[str, Any]:
    closed = services.auto_close_stale_sessions(db)
    return {"closed_count": closed}


@app.post("/api/notify-summary")
def trigger_daily_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    result = services.send_daily_summary_stub(db)
    return {"status": "ok", "output": result}


# ---------- Analytics, Insights & Export ----------

@app.get("/api/stats/hourly")
def stats_hourly(db: Session = Depends(get_db)) -> dict[str, Any]:
    return analytics.get_hourly_stats(db)


@app.get("/api/stats/daily")
def stats_daily(db: Session = Depends(get_db)) -> dict[str, Any]:
    return analytics.get_daily_stats(db)


@app.get("/api/stats/branch")
def stats_branch(db: Session = Depends(get_db)) -> dict[str, Any]:
    return analytics.get_branch_stats(db)


@app.get("/api/stats/dwell")
def stats_dwell(db: Session = Depends(get_db)) -> dict[str, Any]:
    return analytics.get_dwell_stats(db)


@app.get("/api/stats/top-visitors")
def stats_top_visitors(limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return analytics.get_top_visitors(db, limit=limit)


@app.get("/api/insights")
def insights(db: Session = Depends(get_db)) -> dict[str, Any]:
    return services.generate_insights(db)


@app.get("/api/export")
def export_report(
    format: str = Query("csv"),
    from_date: Optional[str] = Query(None, alias="from"),
    to_date: Optional[str] = Query(None, alias="to"),
    branch: Optional[str] = Query(None),
    db: Session = Depends(get_db),
) -> Response:
    data, media_type, filename = analytics.export_attendance(
        db=db,
        fmt=format,
        date_from=from_date,
        date_to=to_date,
        branch=branch,
    )
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------- Static & Photos Mounts ----------

app.mount("/photos", StaticFiles(directory=str(PHOTOS_DIR)), name="photos")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
