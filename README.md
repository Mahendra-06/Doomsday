# AI-Powered Smart Library Attendance System

Contactless, anti-spoof facial attendance and live analytics platform for a college Central Library.

## Features
- **Contactless Kiosk (`/kiosk`)**: Live webcam scanning every ~1s with InsightFace (`buffalo_s`) embeddings, vectorized NumPy cosine-similarity matching, check-in/check-out toggle, 60s cooldown, and roll-number manual fallback.
- **Liveness / Anti-Spoof**: Multi-frame blink (EAR) / micro-movement + Laplacian texture sharpness check to block static phone/printed photo spoofs.
- **Student Enrollment (`/enroll`)**: Captures 3–5 webcam photos, rejects 0 or >1 faces, averages L2-normalized embeddings, requires consent, and never saves raw kiosk frames.
- **Librarian Admin Dashboard (`/admin`)**: Password-protected live occupancy gauge, today's visits, average stay time, Chart.js analytics (hourly, daily, branch, dwell distribution, top 10 visitors), rule-based + optional LLM smart insights, anomaly flags, CSV/Excel export, runtime settings, and GDPR-style student data deletion.
- **Auto Check-Out**: Background task closes sessions open longer than 6 hours or past library closing time (`auto_closed`).

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Configure environment
copy .env.example .env

# 3. Seed realistic demo data (10 students + ~200 visits)
python seed.py

# 4. Start the server
uvicorn app.main:app --reload
```

> **Note:** On first startup, `insightface` downloads the `buffalo_s` ONNX model (~150 MB) into `~/.insightface/models/buffalo_s`.

### URLs
- **Kiosk:** `http://127.0.0.1:8000/kiosk`
- **Enroll:** `http://127.0.0.1:8000/enroll`
- **Admin Dashboard:** `http://127.0.0.1:8000/admin` (default password: `admin123`, configurable via `ADMIN_PASSWORD`)
- **API Docs:** `http://127.0.0.1:8000/docs`

---

## Tuning the Similarity Threshold
- Default threshold for InsightFace `buffalo_s` is **`0.45`** (cosine similarity).
- Adjust live in the **Admin Dashboard → System Settings** or via `SIMILARITY_THRESHOLD` in `.env`:
  - **Lower (0.35–0.40):** Fewer false rejections in dim lighting, slightly higher false-accept risk.
  - **Higher (0.50–0.60):** Stricter matching, requires clearer front-facing lighting.

---

## One-Slide Architecture Summary

```
[Webcam / Kiosk]
      │  (1 FPS JPEG frame, never saved)
      ▼
[Face Detection] ──► (InsightFace buffalo_s SCRFD)
      │
      ▼
[Liveness Check] ──► (106-pt EAR Blink / Micro-Motion + Laplacian Texture)
      │
      ▼
[512-d Embedding] ──► (L2-normalized vector)
      │
      ▼
[Vectorized Match] ──► (Single NumPy matrix multiply against in-memory cache)
      │
      ▼
[Attendance DB] ────► (SQLite/SQLAlchemy: IN/OUT toggle, 60s cooldown, auto-close)
      │
      ▼
[Admin Dashboard] ──► (Chart.js Analytics, Smart Insights, Anomaly Flags, CSV/XLSX)
```

---

## 3-Minute Demo Script
1. **0:00–0:30 (Hook & Problem):** Open `/admin` (already seeded with `seed.py`). Point out the live occupancy gauge, peak-hour chart, and AI insights panel. Explain how manual registers/ID swipes allow proxy attendance and give zero analytics.
2. **0:30–1:20 (Live Enrollment):** Switch to `/enroll`. Have a teammate enter their Roll No, Name, Branch, check the privacy consent box, click **Auto-Capture 4**, and submit. Highlight that 0-face or multi-face photos are rejected and raw kiosk frames are never stored.
3. **1:20–2:15 (Kiosk + Anti-Spoof):** Switch to `/kiosk`.
   - First hold up a phone photo or stay frozen to show the **Liveness Check** prompt (*"Please blink or slightly turn your head"*).
   - Then have the enrolled teammate look naturally at the camera → green **CHECKED IN** card appears.
   - Look again within 60s → amber **COOLDOWN** card prevents duplicate logging.
   - Show the **Roll Number Fallback** box for camera failures.
4. **2:15–3:00 (Admin & Export):** Return to `/admin`, click **Refresh**, show the teammate live in **Currently Inside**, point out **Anomaly Flags** (repeated unknown faces) and **Download Excel (.xlsx)**.

---

## Known Limitations
- **Liveness:** Uses passive texture + multi-frame EAR blink/motion heuristics; sophisticated 3D silicone masks or high-res video replays require dedicated depth/IR hardware.
- **Lighting:** Extreme backlighting or very dark rooms (<35 mean luminance) degrade detection accuracy.
- **Single-Process Cache:** The in-memory NumPy embedding cache assumes a single Uvicorn worker (`--workers 1`).

## Future Scope
- **RFID / QR Fusion:** Dual-factor student ID tap + face verification for high-security exam halls.
- **Seat-Level Tracking:** Overhead zone cameras or desk QR check-ins to show live free seats by floor/section.
- **College ERP / LMS Integration:** Sync student rosters automatically and push overdue-book / attendance alerts.
- **Edge Deployment:** Run quantized ONNX models on Raspberry Pi 5 / NVIDIA Jetson Orin Nano at each library gate.
- **Native Mobile App:** Student companion app showing live library crowd levels before walking over.
