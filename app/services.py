"""Business logic for enrollment, attendance toggling, auto-close, insights, and notifications."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import (
    AUTO_CLOSE_HOURS,
    COOLDOWN_SECONDS,
    LIBRARIAN_EMAIL,
    LIBRARY_CAPACITY,
    LIBRARY_CLOSING_TIME,
    LLM_API_KEY,
    PHOTOS_DIR,
    SIMILARITY_THRESHOLD,
    SMTP_HOST,
    SMTP_PASS,
    SMTP_PORT,
    SMTP_USER,
)
from app.db import (
    Attendance,
    AttendanceMethod,
    AttendanceStatus,
    Setting,
    Student,
    UnknownEvent,
)
from app.face_engine import FaceDetectionError, FaceEngine, decode_base64_image, decode_bytes_image

logger = logging.getLogger("smart_library.services")


def get_setting_str(db: Session, key: str, default: str) -> str:
    row = db.query(Setting).filter(Setting.key == key).first()
    return row.value if row else default


def get_runtime_settings(db: Session) -> dict[str, Any]:
    return {
        "threshold": float(get_setting_str(db, "threshold", str(SIMILARITY_THRESHOLD))),
        "cooldown": int(float(get_setting_str(db, "cooldown", str(COOLDOWN_SECONDS)))),
        "capacity": int(float(get_setting_str(db, "capacity", str(LIBRARY_CAPACITY)))),
        "closing_time": get_setting_str(db, "closing_time", LIBRARY_CLOSING_TIME),
    }


def update_runtime_settings(db: Session, updates: dict[str, Any]) -> dict[str, Any]:
    for key in ("threshold", "cooldown", "capacity", "closing_time"):
        if key in updates and updates[key] is not None:
            row = db.query(Setting).filter(Setting.key == key).first()
            if row:
                row.value = str(updates[key])
            else:
                db.add(Setting(key=key, value=str(updates[key])))
    db.commit()
    return get_runtime_settings(db)


def enroll_student(
    db: Session,
    face_engine: FaceEngine,
    roll_no: str,
    name: str,
    branch: str,
    year: int,
    email: str,
    consent: bool,
    images: list[bytes | str],
) -> Student:
    """Validate 3-5 photos, compute averaged face embedding, save student and refresh cache."""
    if not consent:
        raise ValueError("Student consent is required for biometric enrollment.")

    clean_roll = roll_no.strip().upper()
    if not clean_roll or not name.strip():
        raise ValueError("Roll number and name are required.")

    existing = db.query(Student).filter(Student.roll_no == clean_roll).first()
    if existing:
        raise ValueError(f"Roll number {clean_roll} is already enrolled.")

    if len(images) < 3 or len(images) > 5:
        raise ValueError("Please provide between 3 and 5 webcam photos.")

    embeddings: list[np.ndarray] = []
    first_img_bgr: Optional[np.ndarray] = None

    for idx, img_input in enumerate(images, start=1):
        img_bgr = (
            decode_base64_image(img_input)
            if isinstance(img_input, str)
            else decode_bytes_image(img_input)
        )
        if first_img_bgr is None:
            first_img_bgr = img_bgr
        try:
            emb = face_engine.extract_enrollment_embedding(img_bgr)
            embeddings.append(emb)
        except FaceDetectionError as exc:
            raise FaceDetectionError(f"Photo {idx}: {exc}") from exc

    avg_emb = np.mean(np.vstack(embeddings), axis=0).astype(np.float32)
    norm = float(np.linalg.norm(avg_emb))
    if norm > 1e-12:
        avg_emb = (avg_emb / norm).astype(np.float32)

    photo_filename = f"{clean_roll}.jpg"
    photo_full_path = PHOTOS_DIR / photo_filename
    if first_img_bgr is not None:
        cv2.imwrite(str(photo_full_path), first_img_bgr)

    student = Student(
        roll_no=clean_roll,
        name=name.strip(),
        branch=branch.strip().upper(),
        year=int(year),
        email=email.strip(),
        embedding=avg_emb.tobytes(),
        photo_path=f"/photos/{photo_filename}",
        consent=True,
    )
    db.add(student)
    db.commit()
    db.refresh(student)

    face_engine.refresh_cache(db)
    logger.info("Enrolled student %s (%s)", student.name, student.roll_no)
    return student


def delete_student_data(db: Session, face_engine: FaceEngine, student_id: int) -> bool:
    """Delete student, their attendance records, and local enrollment photo."""
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        return False

    if student.photo_path:
        photo_name = Path(student.photo_path).name
        photo_file = PHOTOS_DIR / photo_name
        if photo_file.exists():
            photo_file.unlink(missing_ok=True)

    db.delete(student)
    db.commit()
    face_engine.refresh_cache(db)
    logger.info("Deleted student ID %d (%s)", student_id, student.roll_no)
    return True


def process_attendance_toggle(
    db: Session,
    student: Student,
    method: AttendanceMethod = AttendanceMethod.face,
    cooldown_seconds: int = COOLDOWN_SECONDS,
) -> dict[str, Any]:
    """Check in if no open session; check out if open session exists, respecting cooldown."""
    now = datetime.now()

    # Check latest attendance event timestamp for cooldown
    latest = (
        db.query(Attendance)
        .filter(Attendance.student_id == student.id)
        .order_by(Attendance.check_in.desc())
        .first()
    )
    if latest is not None:
        last_event_time = latest.check_out or latest.check_in
        elapsed = (now - last_event_time).total_seconds()
        if elapsed < cooldown_seconds:
            remaining = int(cooldown_seconds - elapsed)
            return {
                "action": "NONE",
                "cooldown": True,
                "cooldown_remaining": max(1, remaining),
                "message": f"Already logged recently. Wait {max(1, remaining)}s.",
                "attendance": latest,
            }

    open_session = (
        db.query(Attendance)
        .filter(
            Attendance.student_id == student.id,
            Attendance.status == AttendanceStatus.open,
        )
        .order_by(Attendance.check_in.desc())
        .first()
    )

    if open_session:
        open_session.check_out = now
        duration_sec = max(0.0, (now - open_session.check_in).total_seconds())
        open_session.duration_min = int(round(duration_sec / 60.0))
        open_session.status = AttendanceStatus.closed
        db.commit()
        db.refresh(open_session)
        return {
            "action": "OUT",
            "cooldown": False,
            "duration_min": open_session.duration_min,
            "message": f"Checked OUT ({open_session.duration_min} min stay)",
            "attendance": open_session,
        }

    new_session = Attendance(
        student_id=student.id,
        check_in=now,
        status=AttendanceStatus.open,
        method=method,
    )
    db.add(new_session)
    db.commit()
    db.refresh(new_session)
    return {
        "action": "IN",
        "cooldown": False,
        "duration_min": None,
        "message": "Checked IN",
        "attendance": new_session,
    }


def log_unknown_event(db: Session, best_score: float) -> None:
    db.add(UnknownEvent(timestamp=datetime.now(), best_score=round(float(best_score), 4)))
    db.commit()


def auto_close_stale_sessions(db: Session) -> int:
    """Close open sessions exceeding AUTO_CLOSE_HOURS or past library closing time."""
    now = datetime.now()
    cutoff = now - timedelta(hours=AUTO_CLOSE_HOURS)
    closing_str = get_setting_str(db, "closing_time", LIBRARY_CLOSING_TIME)

    past_closing = False
    try:
        close_hour, close_min = [int(x) for x in closing_str.split(":")]
        closing_dt = now.replace(hour=close_hour, minute=close_min, second=0, microsecond=0)
        past_closing = now >= closing_dt
    except Exception:
        closing_dt = now

    open_rows = db.query(Attendance).filter(Attendance.status == AttendanceStatus.open).all()
    closed_count = 0
    for rec in open_rows:
        should_close = rec.check_in <= cutoff or (past_closing and rec.check_in < closing_dt)
        if should_close:
            rec.check_out = now
            rec.duration_min = int(round(max(0.0, (now - rec.check_in).total_seconds()) / 60.0))
            rec.status = AttendanceStatus.auto_closed
            closed_count += 1

    if closed_count:
        db.commit()
        logger.info("Auto-closed %d stale attendance session(s).", closed_count)
    return closed_count


def get_occupancy_data(db: Session) -> dict[str, Any]:
    """Return currently inside count, capacity, and student list."""
    settings = get_runtime_settings(db)
    capacity = settings["capacity"]
    now = datetime.now()

    open_rows = (
        db.query(Attendance, Student)
        .join(Student, Attendance.student_id == Student.id)
        .filter(Attendance.status == AttendanceStatus.open)
        .order_by(Attendance.check_in.desc())
        .all()
    )

    inside = []
    for att, stu in open_rows:
        stay_min = int(max(0, (now - att.check_in).total_seconds() // 60))
        inside.append(
            {
                "attendance_id": att.id,
                "student_id": stu.id,
                "roll_no": stu.roll_no,
                "name": stu.name,
                "branch": stu.branch,
                "year": stu.year,
                "photo_path": stu.photo_path,
                "check_in": att.check_in.isoformat(),
                "method": att.method.value,
                "stay_min": stay_min,
            }
        )

    count = len(inside)
    pct = round((count / capacity) * 100.0, 1) if capacity > 0 else 0.0
    return {
        "count": count,
        "capacity": capacity,
        "occupancy_pct": pct,
        "students": inside,
    }


def get_dashboard_summary(db: Session) -> dict[str, Any]:
    """Summary KPIs for admin dashboard."""
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    today_visits = db.query(func.count(Attendance.id)).filter(Attendance.check_in >= today_start).scalar() or 0
    avg_dwell = (
        db.query(func.avg(Attendance.duration_min))
        .filter(Attendance.duration_min.isnot(None))
        .scalar()
    )
    total_students = db.query(func.count(Student.id)).scalar() or 0
    occ = get_occupancy_data(db)

    return {
        "currently_inside": occ["count"],
        "capacity": occ["capacity"],
        "occupancy_pct": occ["occupancy_pct"],
        "today_visits": int(today_visits),
        "avg_stay_min": round(float(avg_dwell), 1) if avg_dwell is not None else 0.0,
        "total_students": int(total_students),
    }


def get_recent_logs(db: Session, limit: int = 50) -> list[dict[str, Any]]:
    rows = (
        db.query(Attendance, Student)
        .join(Student, Attendance.student_id == Student.id)
        .order_by(Attendance.check_in.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": att.id,
            "student_id": stu.id,
            "roll_no": stu.roll_no,
            "name": stu.name,
            "branch": stu.branch,
            "year": stu.year,
            "check_in": att.check_in.isoformat(),
            "check_out": att.check_out.isoformat() if att.check_out else None,
            "duration_min": att.duration_min,
            "status": att.status.value,
            "method": att.method.value,
        }
        for att, stu in rows
    ]


def detect_anomalies(db: Session) -> list[dict[str, Any]]:
    """Detect unusual attendance patterns: >5 entries/day, <2 min visits, repeated unknowns."""
    anomalies: list[dict[str, Any]] = []
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    # 1. More than 5 entries by one student today
    heavy_visitors = (
        db.query(Student.roll_no, Student.name, func.count(Attendance.id).label("cnt"))
        .join(Attendance, Attendance.student_id == Student.id)
        .filter(Attendance.check_in >= today_start)
        .group_by(Student.id)
        .having(func.count(Attendance.id) > 5)
        .all()
    )
    for roll_no, name, cnt in heavy_visitors:
        anomalies.append(
            {
                "type": "frequent_reentry",
                "severity": "medium",
                "message": f"{name} ({roll_no}) logged {cnt} entries today (>5).",
            }
        )

    # 2. Short visits under 2 minutes today
    short_visits = (
        db.query(Attendance, Student)
        .join(Student, Attendance.student_id == Student.id)
        .filter(
            Attendance.check_in >= today_start,
            Attendance.duration_min.isnot(None),
            Attendance.duration_min < 2,
        )
        .limit(5)
        .all()
    )
    for att, stu in short_visits:
        anomalies.append(
            {
                "type": "short_visit",
                "severity": "low",
                "message": f"Brief visit ({att.duration_min} min) by {stu.name} ({stu.roll_no}).",
            }
        )

    # 3. Unknown face repeated 3+ times in the last 30 minutes
    window_start = datetime.now() - timedelta(minutes=30)
    unknown_cnt = (
        db.query(func.count(UnknownEvent.id))
        .filter(UnknownEvent.timestamp >= window_start)
        .scalar()
        or 0
    )
    if unknown_cnt >= 3:
        anomalies.append(
            {
                "type": "repeated_unknown",
                "severity": "high",
                "message": f"Unrecognized face detected {unknown_cnt} times in the last 30 minutes.",
            }
        )

    return anomalies


def generate_insights(db: Session) -> dict[str, Any]:
    """Rule-based smart insights + anomaly flags (+ optional LLM summary)."""
    insights: list[str] = []
    occ = get_occupancy_data(db)
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    # Occupancy warning
    if occ["occupancy_pct"] >= 85.0:
        insights.append(
            f"Occupancy is at {occ['occupancy_pct']}% ({occ['count']}/{occ['capacity']}). Consider limiting new entries."
        )
    else:
        insights.append(
            f"Current occupancy is comfortable at {occ['occupancy_pct']}% ({occ['count']}/{occ['capacity']} seats)."
        )

    # Peak hour today
    today_rows = db.query(Attendance.check_in).filter(Attendance.check_in >= today_start).all()
    if today_rows:
        hour_counts: dict[int, int] = {}
        for (dt,) in today_rows:
            hour_counts[dt.hour] = hour_counts.get(dt.hour, 0) + 1
        peak_hr = max(hour_counts, key=hour_counts.get)
        insights.append(
            f"Peak hour today is {peak_hr:02d}:00–{(peak_hr + 1) % 24:02d}:00 with {hour_counts[peak_hr]} check-ins."
        )
    else:
        insights.append("No check-ins recorded yet today.")

    # Inactive students (no visit in last 14 days)
    cutoff_14d = datetime.now() - timedelta(days=14)
    active_ids = {
        row[0]
        for row in db.query(Attendance.student_id)
        .filter(Attendance.check_in >= cutoff_14d)
        .distinct()
        .all()
    }
    total_students = db.query(func.count(Student.id)).scalar() or 0
    inactive_count = max(0, total_students - len(active_ids))
    if inactive_count > 0:
        insights.append(f"{inactive_count} enrolled student(s) have been inactive for 14+ days.")

    anomalies = detect_anomalies(db)

    llm_summary: Optional[str] = None
    if LLM_API_KEY:
        llm_summary = _try_llm_summary(insights, anomalies)

    return {
        "insights": insights,
        "anomalies": anomalies,
        "llm_summary": llm_summary,
    }


def _try_llm_summary(insights: list[str], anomalies: list[dict[str, Any]]) -> Optional[str]:
    """Optional natural-language summary via OpenAI-compatible API if LLM_API_KEY is set."""
    try:
        import httpx

        prompt = (
            "Summarize these library attendance insights in 2 concise sentences for a head librarian:\n"
            + "\n".join(f"- {i}" for i in insights)
            + "\nAnomalies:\n"
            + "\n".join(f"- {a['message']}" for a in anomalies)
        )
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 120,
            },
            timeout=5.0,
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        logger.debug("LLM summary skipped: %s", exc)
    return None


def send_daily_summary_stub(db: Session) -> str:
    """Send or print daily attendance summary for the librarian."""
    summary = get_dashboard_summary(db)
    insights = generate_insights(db)
    body = (
        f"=== Daily Smart Library Summary ({datetime.now().strftime('%Y-%m-%d %H:%M')}) ===\n"
        f"Recipient: {LIBRARIAN_EMAIL}\n"
        f"Today's Visits: {summary['today_visits']}\n"
        f"Currently Inside: {summary['currently_inside']} / {summary['capacity']} ({summary['occupancy_pct']}%)\n"
        f"Average Stay: {summary['avg_stay_min']} min\n"
        f"Insights:\n  - " + "\n  - ".join(insights["insights"])
    )

    if SMTP_HOST and SMTP_USER and SMTP_PASS:
        try:
            import smtplib
            from email.message import EmailMessage

            msg = EmailMessage()
            msg["Subject"] = f"Library Attendance Summary - {datetime.now().strftime('%Y-%m-%d')}"
            msg["From"] = SMTP_USER
            msg["To"] = LIBRARIAN_EMAIL
            msg.set_content(body)
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                server.starttls()
                server.login(SMTP_USER, SMTP_PASS)
                server.send_message(msg)
            logger.info("Sent daily summary email to %s", LIBRARIAN_EMAIL)
            return "Email sent successfully."
        except Exception as exc:
            logger.warning("SMTP send failed (%s); printing summary to console.", exc)

    print(body)
    return body
