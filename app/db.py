"""SQLAlchemy database engine, session management, and ORM models."""

from datetime import datetime
from typing import Generator
import enum

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from app.config import (
    COOLDOWN_SECONDS,
    DATABASE_URL,
    LIBRARY_CAPACITY,
    LIBRARY_CLOSING_TIME,
    SIMILARITY_THRESHOLD,
)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class AttendanceStatus(str, enum.Enum):
    open = "open"
    closed = "closed"
    auto_closed = "auto_closed"


class AttendanceMethod(str, enum.Enum):
    face = "face"
    manual = "manual"


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True)
    roll_no = Column(String(64), unique=True, nullable=False, index=True)
    name = Column(String(128), nullable=False)
    branch = Column(String(64), nullable=False)
    year = Column(Integer, nullable=False)
    email = Column(String(128), nullable=False)
    embedding = Column(LargeBinary, nullable=False)
    photo_path = Column(String(256), nullable=True)
    consent = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)

    attendances = relationship("Attendance", back_populates="student", cascade="all, delete-orphan")


class Attendance(Base):
    __tablename__ = "attendance"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    check_in = Column(DateTime, default=datetime.now, nullable=False, index=True)
    check_out = Column(DateTime, nullable=True)
    duration_min = Column(Integer, nullable=True)
    status = Column(Enum(AttendanceStatus), default=AttendanceStatus.open, nullable=False, index=True)
    method = Column(Enum(AttendanceMethod), default=AttendanceMethod.face, nullable=False)

    student = relationship("Student", back_populates="attendances")


class UnknownEvent(Base):
    __tablename__ = "unknown_events"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.now, nullable=False, index=True)
    best_score = Column(Float, nullable=False, default=0.0)


class Setting(Base):
    __tablename__ = "settings"

    key = Column(String(64), primary_key=True)
    value = Column(String(256), nullable=False)


DEFAULT_SETTINGS = {
    "threshold": str(SIMILARITY_THRESHOLD),
    "cooldown": str(COOLDOWN_SECONDS),
    "capacity": str(LIBRARY_CAPACITY),
    "closing_time": LIBRARY_CLOSING_TIME,
}


def init_db() -> None:
    """Create tables and ensure default settings exist."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        for key, value in DEFAULT_SETTINGS.items():
            if not db.query(Setting).filter(Setting.key == key).first():
                db.add(Setting(key=key, value=value))
        db.commit()
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
