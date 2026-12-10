"""Face detection, embedding extraction, vectorized cosine matching, and liveness helpers."""

from __future__ import annotations

import base64
import logging
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.config import DATA_DIR, ENABLE_INSIGHTFACE, FACE_MODEL

logger = logging.getLogger("smart_library.face_engine")


class FaceDetectionError(Exception):
    """Raised when face detection fails validation (e.g., 0 or >1 faces)."""


def decode_base64_image(data_url_or_b64: str) -> np.ndarray:
    """Decode a base64 string (with or without data URI prefix) into a BGR OpenCV image."""
    if "," in data_url_or_b64:
        _, b64_data = data_url_or_b64.split(",", 1)
    else:
        b64_data = data_url_or_b64
    raw = base64.b64decode(b64_data)
    return decode_bytes_image(raw)


def decode_bytes_image(raw: bytes) -> np.ndarray:
    """Decode raw image bytes into a BGR OpenCV image."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise FaceDetectionError("Invalid or corrupted image data.")
    return img


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def check_lighting(img_bgr: np.ndarray) -> Optional[str]:
    """Return a warning string if image lighting is too dark or washed out."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = float(np.mean(gray))
    if mean_val < 35.0:
        return "Poor lighting: image is too dark. Please move to a brighter area."
    if mean_val > 240.0:
        return "Poor lighting: image is overexposed."
    return None


class FaceEngine:
    """Singleton face AI engine using InsightFace (with OpenCV fallback if unavailable)."""

    _instance: Optional["FaceEngine"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.backend_name = "insightface"
        self.app: Any = None
        self.haar_cascade: Any = None
        self.student_ids: list[int] = []
        self.embedding_matrix: Optional[np.ndarray] = None
        self._cache_lock = threading.Lock()
        # Per-client liveness tracking: session_id -> history of recent frames/landmarks
        self._liveness_state: dict[str, dict[str, Any]] = {}
        self._load_model()

    @classmethod
    def get_instance(cls) -> "FaceEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _load_model(self) -> None:
        """Load InsightFace model once at startup if enabled, or use lightweight OpenCV mode."""
        t0 = time.perf_counter()
        if ENABLE_INSIGHTFACE:
            try:
                from insightface.app import FaceAnalysis

                model_root = DATA_DIR / "models"
                model_root.mkdir(parents=True, exist_ok=True)
                self.app = FaceAnalysis(
                    name=FACE_MODEL,
                    root=str(model_root),
                    providers=["CPUExecutionProvider"],
                )
                self.app.prepare(ctx_id=-1, det_size=(640, 640))
                self.backend_name = f"insightface:{FACE_MODEL}"
                logger.info("Loaded InsightFace (%s) in %.2fs", FACE_MODEL, time.perf_counter() - t0)
                return
            except Exception as exc:
                logger.warning(
                    "InsightFace unavailable (%s). Using lightweight OpenCV face engine.",
                    exc,
                )

        self.backend_name = "opencv_lightweight"
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar_cascade = cv2.CascadeClassifier(cascade_path)
        else:
            self.haar_cascade = None
        logger.info("Initialized lightweight OpenCV face engine in %.2fs", time.perf_counter() - t0)

    def _detect_faces(self, img_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Detect faces and return normalized dicts with bbox, embedding, kps, landmarks."""
        if self.app is not None:
            faces = self.app.get(img_bgr)
            results: list[dict[str, Any]] = []
            for f in faces:
                bbox = f.bbox.astype(float).tolist()
                area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                emb = _l2_normalize(np.asarray(f.embedding, dtype=np.float32))
                kps = f.kps.astype(float).tolist() if getattr(f, "kps", None) is not None else None
                lm106 = (
                    f.landmark_2d_106.astype(float).tolist()
                    if getattr(f, "landmark_2d_106", None) is not None
                    else None
                )
                results.append(
                    {
                        "bbox": bbox,
                        "area": area,
                        "embedding": emb,
                        "kps": kps,
                        "landmark_2d_106": lm106,
                        "det_score": float(getattr(f, "det_score", 1.0)),
                    }
                )
            results.sort(key=lambda x: x["area"], reverse=True)
            return results

        # Fallback: OpenCV Haar cascade + histogram-equalized normalized patch embedding (512-d)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if self.haar_cascade is not None:
            rects = self.haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        else:
            rects = []
        results = []
        for (x, y, w, h) in rects:
            roi = cv2.equalizeHist(gray[y : y + h, x : x + w])
            crop = cv2.resize(roi, (16, 32)).flatten().astype(np.float32)
            crop = crop - np.mean(crop)
            emb = _l2_normalize(crop)
            results.append(
                {
                    "bbox": [float(x), float(y), float(x + w), float(y + h)],
                    "area": float(w * h),
                    "embedding": emb,
                    "kps": None,
                    "landmark_2d_106": None,
                    "det_score": 0.9,
                }
            )
        results.sort(key=lambda x: x["area"], reverse=True)
        return results

    def extract_enrollment_embedding(self, img_bgr: np.ndarray) -> np.ndarray:
        """Strictly require exactly one face for enrollment and return its embedding."""
        lighting_warn = check_lighting(img_bgr)
        if lighting_warn and "too dark" in lighting_warn:
            raise FaceDetectionError(lighting_warn)

        faces = self._detect_faces(img_bgr)
        if len(faces) == 0:
            raise FaceDetectionError("No face detected in photo. Look directly at the camera.")
        if len(faces) > 1:
            raise FaceDetectionError("Multiple faces detected. Only one student should be in frame.")
        return faces[0]["embedding"]

    def detect_kiosk_face(self, img_bgr: np.ndarray) -> dict[str, Any]:
        """Detect face for kiosk recognition; picks largest face if multiple."""
        lighting_warn = check_lighting(img_bgr)
        faces = self._detect_faces(img_bgr)
        if not faces:
            return {
                "found": False,
                "warning": lighting_warn,
                "face": None,
            }

        warning = lighting_warn
        if len(faces) > 1:
            multi_msg = f"Multiple faces detected ({len(faces)}); using the largest face."
            warning = f"{multi_msg} {warning}".strip() if warning else multi_msg

        return {
            "found": True,
            "warning": warning,
            "face": faces[0],
        }

    def check_liveness(
        self,
        img_bgr: np.ndarray,
        face: dict[str, Any],
        session_id: str = "default",
    ) -> dict[str, Any]:
        """
        Evaluate liveness using:
        1. Passive texture/sharpness check (Laplacian variance on face ROI) to reject flat/blurry phone screens.
        2. Multi-frame motion / eye-aspect-ratio (EAR) blink or head-movement check across consecutive frames.
        """
        x1, y1, x2, y2 = [int(v) for v in face["bbox"]]
        h, w = img_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        roi = img_bgr[y1:y2, x1:x2]

        sharpness = 0.0
        if roi.size > 0:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

        now = time.time()
        cx = (x1 + x2) / 2.0 / max(1, w)
        cy = (y1 + y2) / 2.0 / max(1, h)
        bw = (x2 - x1) / max(1, w)

        state = self._liveness_state.get(session_id)
        if state is None or (now - state.get("last_seen", 0)) > 8.0:
            state = {
                "positions": [],
                "ears": [],
                "passed_until": 0.0,
                "last_seen": now,
            }
            self._liveness_state[session_id] = state

        state["last_seen"] = now
        state["positions"].append((cx, cy, bw))
        state["positions"] = state["positions"][-6:]

        # Compute Eye Aspect Ratio (EAR) if 106 landmarks are present
        ear = self._compute_ear(face.get("landmark_2d_106"))
        if ear is not None:
            state["ears"].append(ear)
            state["ears"] = state["ears"][-8:]

        # If liveness recently passed for this active session, keep it valid briefly
        if now < state.get("passed_until", 0.0):
            return {
                "passed": True,
                "mode": "verified",
                "reason": "Liveness verified",
                "sharpness": round(sharpness, 1),
            }

        # Check texture threshold (rejects very blurry / low-detail spoof images)
        if sharpness < 18.0:
            return {
                "passed": False,
                "mode": "texture_fail",
                "reason": "Hold steady in good lighting (image too blurry or screen glare).",
                "sharpness": round(sharpness, 1),
            }

        # Check blink (EAR drop & recovery) if landmarks available
        if len(state["ears"]) >= 3:
            ear_min = min(state["ears"])
            ear_max = max(state["ears"])
            if (ear_max - ear_min) > 0.045:
                state["passed_until"] = now + 4.0
                return {
                    "passed": True,
                    "mode": "blink",
                    "reason": "Blink verified",
                    "sharpness": round(sharpness, 1),
                }

        # Check natural micro-movement across >=2 frames (passive anti-static-photo check)
        if len(state["positions"]) >= 2:
            xs = [p[0] for p in state["positions"]]
            ys = [p[1] for p in state["positions"]]
            ws = [p[2] for p in state["positions"]]
            motion = max(max(xs) - min(xs), max(ys) - min(ys), max(ws) - min(ws))
            if motion > 0.008:
                state["passed_until"] = now + 4.0
                return {
                    "passed": True,
                    "mode": "motion_texture_basic",
                    "reason": "Live movement & texture verified",
                    "sharpness": round(sharpness, 1),
                }

        return {
            "passed": False,
            "mode": "challenge",
            "reason": "Please blink or slightly turn your head",
            "sharpness": round(sharpness, 1),
        }

    @staticmethod
    def _compute_ear(lm106: Optional[list[list[float]]]) -> Optional[float]:
        """Estimate Eye Aspect Ratio from InsightFace 106-point 2D landmarks."""
        if not lm106 or len(lm106) < 106:
            return None
        pts = np.asarray(lm106, dtype=np.float32)
        # Approximate eye contour indices in InsightFace 106-pt layout:
        # Left eye: 33..42, Right eye: 87..96
        try:
            left_eye = pts[33:43]
            right_eye = pts[87:97]
            left_h = float(np.max(left_eye[:, 1]) - np.min(left_eye[:, 1]))
            left_w = float(np.max(left_eye[:, 0]) - np.min(left_eye[:, 0])) + 1e-6
            right_h = float(np.max(right_eye[:, 1]) - np.min(right_eye[:, 1]))
            right_w = float(np.max(right_eye[:, 0]) - np.min(right_eye[:, 0])) + 1e-6
            return ((left_h / left_w) + (right_h / right_w)) / 2.0
        except Exception:
            return None

    def refresh_cache(self, db: Session) -> int:
        """Reload all student embeddings into an L2-normalized NumPy matrix."""
        from app.db import Student

        rows = db.query(Student.id, Student.embedding).all()
        ids: list[int] = []
        vectors: list[np.ndarray] = []
        for student_id, emb_bytes in rows:
            if not emb_bytes:
                continue
            vec = np.frombuffer(emb_bytes, dtype=np.float32).copy()
            if vec.size == 0:
                continue
            ids.append(student_id)
            vectors.append(_l2_normalize(vec))

        with self._cache_lock:
            self.student_ids = ids
            if vectors:
                self.embedding_matrix = np.vstack(vectors).astype(np.float32)
            else:
                self.embedding_matrix = None
        logger.info("Refreshed embedding cache: %d students", len(ids))
        return len(ids)

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[Optional[int], float]:
        """Vectorized cosine similarity against all enrolled students."""
        with self._cache_lock:
            if self.embedding_matrix is None or len(self.student_ids) == 0:
                return None, 0.0
            query = _l2_normalize(embedding)
            if query.shape[0] != self.embedding_matrix.shape[1]:
                return None, 0.0
            scores = self.embedding_matrix @ query
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            best_id = self.student_ids[best_idx]

        if best_score >= threshold:
            return best_id, best_score
        return None, best_score
