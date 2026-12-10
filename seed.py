"""Seed script generating 10 demo students and ~200 realistic attendance records."""

from datetime import datetime, timedelta
import random
import numpy as np

from app.db import (
    Attendance,
    AttendanceMethod,
    AttendanceStatus,
    SessionLocal,
    Student,
    UnknownEvent,
    init_db,
)

DEMO_STUDENTS = [
    ("CS2024001", "Aarav Sharma", "CSE", 2, "aarav.sharma@college.edu"),
    ("EC2024014", "Diya Nair", "ECE", 3, "diya.nair@college.edu"),
    ("AI2024007", "Rohan Verma", "AI&DS", 2, "rohan.verma@college.edu"),
    ("ME2023022", "Sneha Kulkarni", "MECH", 4, "sneha.kulkarni@college.edu"),
    ("IT2024019", "Kabir Mehta", "IT", 1, "kabir.mehta@college.edu"),
    ("EE2023005", "Ananya Iyer", "EEE", 3, "ananya.iyer@college.edu"),
    ("CS2023041", "Vikramaditya Rao", "CSE", 4, "vikram.rao@college.edu"),
    ("CE2024011", "Priya Deshmukh", "CIVIL", 2, "priya.deshmukh@college.edu"),
    ("EC2024029", "Arjun Malhotra", "ECE", 1, "arjun.malhotra@college.edu"),
    ("AI2023015", "Meera Krishnan", "AI&DS", 3, "meera.krishnan@college.edu"),
]


def _random_unit_embedding(seed_val: int, dim: int = 512) -> bytes:
    rng = np.random.default_rng(seed_val)
    vec = rng.normal(0, 1, size=(dim,)).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec.tobytes()


def seed() -> None:
    init_db()
    db = SessionLocal()
    try:
        students: list[Student] = []
        for idx, (roll_no, name, branch, year, email) in enumerate(DEMO_STUDENTS, start=1):
            stu = db.query(Student).filter(Student.roll_no == roll_no).first()
            if not stu:
                stu = Student(
                    roll_no=roll_no,
                    name=name,
                    branch=branch,
                    year=year,
                    email=email,
                    embedding=_random_unit_embedding(1000 + idx),
                    photo_path=None,
                    consent=True,
                )
                db.add(stu)
                db.flush()
            students.append(stu)
        db.commit()

        existing_att = db.query(Attendance).count()
        if existing_att >= 150:
            print(f"Database already has {existing_att} attendance records. Skipping bulk seed.")
            return

        now = datetime.now()
        rng = random.Random(42)

        # Generate ~200 historical visits over the last 14 days
        records = []
        for _ in range(200):
            stu = rng.choice(students[:8])  # Leave last 2 students inactive for 14+ days insight!
            days_ago = rng.randint(0, 13)
            # Bias peak hours toward 10-12 and 14-17
            hour = rng.choices(
                [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                weights=[5, 12, 14, 10, 8, 13, 18, 16, 11, 6, 4, 2],
            )[0]
            minute = rng.randint(0, 59)
            check_in = (now - timedelta(days=days_ago)).replace(
                hour=hour, minute=minute, second=0, microsecond=0
            )
            if check_in > now:
                check_in = now - timedelta(minutes=rng.randint(15, 90))

            stay_min = rng.randint(25, 195)
            check_out = check_in + timedelta(minutes=stay_min)
            status = AttendanceStatus.closed
            if check_out > now:
                check_out = None
                stay_min = None
                status = AttendanceStatus.open
            elif rng.random() < 0.08:
                status = AttendanceStatus.auto_closed

            records.append(
                Attendance(
                    student_id=stu.id,
                    check_in=check_in,
                    check_out=check_out,
                    duration_min=stay_min,
                    status=status,
                    method=AttendanceMethod.manual if rng.random() < 0.1 else AttendanceMethod.face,
                )
            )

        # Ensure 3 students are currently inside right now for a rich live dashboard
        for idx in range(3):
            stu = students[idx]
            has_open = (
                db.query(Attendance)
                .filter(Attendance.student_id == stu.id, Attendance.status == AttendanceStatus.open)
                .first()
            )
            if not has_open:
                records.append(
                    Attendance(
                        student_id=stu.id,
                        check_in=now - timedelta(minutes=rng.randint(12, 75)),
                        check_out=None,
                        duration_min=None,
                        status=AttendanceStatus.open,
                        method=AttendanceMethod.face,
                    )
                )

        db.add_all(records)

        # Add a few unknown face events in the last 20 mins for anomaly panel demo
        for m in (18, 11, 4):
            db.add(UnknownEvent(timestamp=now - timedelta(minutes=m), best_score=0.31))

        db.commit()
        print(f"Seeded {len(students)} demo students and {len(records)} attendance records.")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
