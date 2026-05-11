from pathlib import Path
import uuid

import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("data")
VIDEO_DIR = DATA_DIR / "videos"
FRAME_DIR = DATA_DIR / "frames"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def root():
    return {"status": "backend alive"}


@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    job_id = str(uuid.uuid4())

    suffix = Path(file.filename).suffix.lower()
    video_path = VIDEO_DIR / f"{job_id}{suffix}"
    frame_path = FRAME_DIR / f"{job_id}_first_frame.jpg"

    with open(video_path, "wb") as f:
        f.write(await file.read())

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise HTTPException(status_code=400, detail="Could not read first frame")

    cv2.imwrite(str(frame_path), frame)

    return {
        "job_id": job_id,
        "filename": file.filename,
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "first_frame_url": f"/frames/{job_id}",
    }


@app.get("/frames/{job_id}")
def get_first_frame(job_id: str):
    frame_path = FRAME_DIR / f"{job_id}_first_frame.jpg"

    if not frame_path.exists():
        raise HTTPException(status_code=404, detail="Frame not found")

    return FileResponse(frame_path, media_type="image/jpeg")