"""Pandas-powered analytics aggregations and CSV/Excel report exports."""

from __future__ import annotations

from datetime import datetime
import io
from typing import Any, Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.db import Attendance, Student


def _load_attendance_df(
    db: Session,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    branch: Optional[str] = None,
) -> pd.DataFrame:
    query = (
        db.query(
            Attendance.id,
            Attendance.check_in,
            Attendance.check_out,
            Attendance.duration_min,
            Attendance.status,
            Attendance.method,
            Student.id.label("student_id"),
            Student.roll_no,
            Student.name,
            Student.branch,
            Student.year,
        )
        .join(Student, Attendance.student_id == Student.id)
    )

    if date_from:
        dt_from = datetime.fromisoformat(date_from)
        query = query.filter(Attendance.check_in >= dt_from)
    if date_to:
        dt_to = datetime.fromisoformat(date_to)
        if len(date_to) == 10:
            dt_to = dt_to.replace(hour=23, minute=59, second=59)
        query = query.filter(Attendance.check_in <= dt_to)
    if branch and branch.upper() != "ALL":
        query = query.filter(Student.branch == branch.strip().upper())

    rows = query.all()
    if not rows:
        return pd.DataFrame(
            columns=[
                "id",
                "check_in",
                "check_out",
                "duration_min",
                "status",
                "method",
                "student_id",
                "roll_no",
                "name",
                "branch",
                "year",
            ]
        )

    data = [
        {
            "id": r.id,
            "check_in": r.check_in,
            "check_out": r.check_out,
            "duration_min": r.duration_min,
            "status": r.status.value if hasattr(r.status, "value") else str(r.status),
            "method": r.method.value if hasattr(r.method, "value") else str(r.method),
            "student_id": r.student_id,
            "roll_no": r.roll_no,
            "name": r.name,
            "branch": r.branch,
            "year": r.year,
        }
        for r in rows
    ]
    return pd.DataFrame(data)


def get_hourly_stats(db: Session) -> dict[str, Any]:
    df = _load_attendance_df(db)
    hours = list(range(24))
    counts = [0] * 24
    if not df.empty:
        hr_series = pd.to_datetime(df["check_in"]).dt.hour.value_counts()
        for hr, cnt in hr_series.items():
            counts[int(hr)] = int(cnt)
    peak_hour = int(pd.Series(counts).idxmax()) if any(counts) else None
    return {
        "labels": [f"{h:02d}:00" for h in hours],
        "counts": counts,
        "peak_hour": f"{peak_hour:02d}:00" if peak_hour is not None else "N/A",
    }


def get_daily_stats(db: Session) -> dict[str, Any]:
    df = _load_attendance_df(db)
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_counts = {d: 0 for d in day_order}
    if not df.empty:
        dow = pd.to_datetime(df["check_in"]).dt.day_name().value_counts()
        for d, cnt in dow.items():
            if d in day_counts:
                day_counts[d] = int(cnt)
    busiest_day = max(day_counts, key=day_counts.get) if any(day_counts.values()) else "N/A"
    return {
        "labels": day_order,
        "counts": [day_counts[d] for d in day_order],
        "busiest_day": busiest_day,
    }


def get_branch_stats(db: Session) -> dict[str, Any]:
    df = _load_attendance_df(db)
    if df.empty:
        return {"branches": [], "branch_counts": [], "years": [], "year_counts": []}

    b_counts = df["branch"].value_counts()
    y_counts = df["year"].value_counts().sort_index()
    return {
        "branches": [str(k) for k in b_counts.index.tolist()],
        "branch_counts": [int(v) for v in b_counts.values.tolist()],
        "years": [f"Year {int(k)}" for k in y_counts.index.tolist()],
        "year_counts": [int(v) for v in y_counts.values.tolist()],
    }


def get_dwell_stats(db: Session) -> dict[str, Any]:
    df = _load_attendance_df(db)
    buckets = ["<30m", "30-60m", "1-2h", "2-4h", "4h+"]
    counts = [0, 0, 0, 0, 0]
    avg_min = 0.0

    if not df.empty:
        valid = df["duration_min"].dropna().astype(float)
        if not valid.empty:
            avg_min = round(float(valid.mean()), 1)
            for val in valid:
                if val < 30:
                    counts[0] += 1
                elif val < 60:
                    counts[1] += 1
                elif val < 120:
                    counts[2] += 1
                elif val < 240:
                    counts[3] += 1
                else:
                    counts[4] += 1

    return {
        "avg_dwell_min": avg_min,
        "labels": buckets,
        "counts": counts,
    }


def get_top_visitors(db: Session, limit: int = 10) -> list[dict[str, Any]]:
    df = _load_attendance_df(db)
    if df.empty:
        return []

    grouped = (
        df.groupby(["student_id", "roll_no", "name", "branch", "year"], as_index=False)
        .agg(
            visits=("id", "count"),
            total_min=("duration_min", "sum"),
            avg_min=("duration_min", "mean"),
        )
        .sort_values(by=["visits", "total_min"], ascending=[False, False])
        .head(limit)
    )
    results = []
    for _, row in grouped.iterrows():
        results.append(
            {
                "student_id": int(row["student_id"]),
                "roll_no": row["roll_no"],
                "name": row["name"],
                "branch": row["branch"],
                "year": int(row["year"]),
                "visits": int(row["visits"]),
                "total_min": int(row["total_min"]) if pd.notna(row["total_min"]) else 0,
                "avg_min": round(float(row["avg_min"]), 1) if pd.notna(row["avg_min"]) else 0.0,
            }
        )
    return results


def export_attendance(
    db: Session,
    fmt: str = "csv",
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[bytes, str, str]:
    """Export filtered attendance logs as CSV or XLSX bytes."""
    df = _load_attendance_df(db, date_from=date_from, date_to=date_to, branch=branch)
    if not df.empty:
        df = df.sort_values(by="check_in", ascending=False)
        df["check_in"] = pd.to_datetime(df["check_in"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        df["check_out"] = pd.to_datetime(df["check_out"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    export_cols = [
        "id",
        "roll_no",
        "name",
        "branch",
        "year",
        "check_in",
        "check_out",
        "duration_min",
        "status",
        "method",
    ]
    df = df[export_cols]

    fmt_lower = fmt.lower().strip()
    if fmt_lower == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Attendance")
        return (
            buf.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "library_attendance.xlsx",
        )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return csv_bytes, "text/csv; charset=utf-8", "library_attendance.csv"
