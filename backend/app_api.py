"""
Mobile app API: upload a delivery video with a player_id, analyse it automatically,
return the speed as JSON together with the input and output video URLs.

    POST /api/app/analyze              multipart: player_id, video
    GET  /api/app/result/{request_id}
    GET  /api/app/video/{request_id}?type=input|output

All routes need the header X-API-Key (env APP_API_KEY).
Videos are analysed one at a time; job state is kept on disk and resumed after a restart.
"""

import gc
import hmac
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import cv2
from fastapi import APIRouter, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

logger = logging.getLogger("ZootaDRS.AppAPI")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(ROOT_DIR, "storage", "input")
RESULTS_DIR = os.path.join(ROOT_DIR, "storage", "results")
JOBS_DIR = os.path.join(ROOT_DIR, "storage", "app_jobs")
CBS_CONFIG_DIR = os.path.join(ROOT_DIR, "cricket_ball_speed", "config")

VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}
PLAYER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
REQUEST_ID_RE = re.compile(r"^[a-f0-9]{32}$")

router = APIRouter(prefix="/api/app", tags=["Mobile App"])

_jobs: "queue.Queue[str]" = queue.Queue()
_worker_lock = threading.Lock()
_worker: Optional[threading.Thread] = None


def _max_upload_bytes() -> int:
    return int(os.getenv("APP_MAX_UPLOAD_MB", "200")) * 1024 * 1024


def _error(code: int, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=code, content={"success": False, "message": message, **extra})


def _check_key(key: Optional[str]) -> Optional[JSONResponse]:
    expected = os.getenv("APP_API_KEY", "")
    if not expected:
        return _error(503, "App API is not configured on the server.")
    if not key or not hmac.compare_digest(key.encode(), expected.encode()):
        return _error(401, "Missing or wrong API key.")
    return None


def _job_path(request_id: str) -> str:
    return os.path.join(JOBS_DIR, f"{request_id}.json")


def _save_job(job: Dict[str, Any]) -> None:
    os.makedirs(JOBS_DIR, exist_ok=True)
    tmp = _job_path(job["request_id"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(job, f, default=str)
    os.replace(tmp, _job_path(job["request_id"]))


def _load_job(request_id: str) -> Optional[Dict[str, Any]]:
    if not REQUEST_ID_RE.match(request_id):
        return None
    try:
        with open(_job_path(request_id), "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 1) if number > 0 else None


def _to_h264(source: str) -> str:
    """OpenCV writes MPEG-4 Part 2, which many phones cannot play. Re-encode to H.264."""
    target = os.path.splitext(source)[0] + "_h264.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", source,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", target,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=600, capture_output=True)
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("H.264 conversion failed, serving original output: %s", exc)
        return source
    os.remove(source)
    return target


def _run_pipeline(video_path: str, output_dir: str) -> Dict[str, Any]:
    try:
        from cricket_ball_speed.main import CricketSpeedPipeline
    except ImportError:
        from main import CricketSpeedPipeline

    pipeline = CricketSpeedPipeline(config_dir=CBS_CONFIG_DIR)
    return pipeline.process_delivery(
        video_path=video_path,
        headless=True,
        output_dir=output_dir,
        generate_videos=True,
        generate_diagnostic=False,
    )


def _process(request_id: str) -> None:
    job = _load_job(request_id)
    if not job or job["status"] != "PROCESSING":
        return
    job["attempts"] = job.get("attempts", 0) + 1
    if job["attempts"] > 2:
        # The server went down twice while handling this video; do not retry forever.
        job.update(status="FAILED", message="Analysis could not be completed for this video.")
        _save_job(job)
        return
    _save_job(job)

    try:
        output_dir = os.path.join(RESULTS_DIR, job["player_id"], request_id)
        res = _run_pipeline(job["input_path"], output_dir)

        release = _number(res.get("release_speed_kmh"))
        output_path = res.get("final_video")
        if output_path and os.path.isfile(output_path):
            output_path = _to_h264(output_path)
        else:
            output_path = None

        job.update(
            status="COMPLETED",
            speed={
                "release_kmh": release,
                "release_mph": round(release * 0.621371, 1) if release else None,
                "c1_c2_kmh": _number(res.get("c1_c2_speed_kmh")),
            },
            speed_type=res.get("status"),
            quality_score=res.get("qc_score"),
            message=None if release else (res.get("rejection_reason") or "Speed could not be measured."),
            output_path=output_path,
        )
    except Exception:
        logger.exception("App analysis %s failed", request_id)
        job.update(status="FAILED", message="Could not analyse this video.")
    finally:
        job["finished_at"] = datetime.now(timezone.utc).isoformat()
        _save_job(job)
        gc.collect()


def _worker_loop() -> None:
    while True:
        request_id = _jobs.get()
        try:
            _process(request_id)
        except Exception:
            logger.exception("App worker error on %s", request_id)
        finally:
            _jobs.task_done()


def start_worker() -> None:
    """Starts the single analysis thread and re-queues jobs left over from a restart."""
    global _worker
    with _worker_lock:
        if _worker and _worker.is_alive():
            return
        pending = []
        if os.path.isdir(JOBS_DIR):
            for name in os.listdir(JOBS_DIR):
                job = _load_job(name[:-5]) if name.endswith(".json") else None
                if job and job["status"] == "PROCESSING":
                    pending.append(job)
        for job in sorted(pending, key=lambda j: j["created_at"]):
            _jobs.put(job["request_id"])
        _worker = threading.Thread(target=_worker_loop, name="app-analysis", daemon=True)
        _worker.start()


@router.post("/analyze", status_code=202)
def analyze(
    player_id: Optional[str] = Form(None),
    video: Optional[UploadFile] = File(None),
    x_api_key: Optional[str] = Header(None),
):
    denied = _check_key(x_api_key)
    if denied:
        return denied

    player_id = (player_id or "").strip()
    if not PLAYER_ID_RE.match(player_id):
        return _error(400, "player_id is required: letters, numbers, '-' or '_' only (max 64).")
    if video is None or not video.filename:
        return _error(400, "video file is required.")
    ext = os.path.splitext(video.filename)[1].lower()
    if ext not in VIDEO_TYPES:
        return _error(400, "video must be .mp4, .mov, .webm or .avi.")

    request_id = uuid.uuid4().hex
    player_dir = os.path.join(INPUT_DIR, player_id)
    os.makedirs(player_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    input_path = os.path.join(player_dir, f"{player_id}_{stamp}_{request_id[:6]}{ext}")

    limit = _max_upload_bytes()
    if shutil.disk_usage(player_dir).free < limit * 5:
        return _error(500, "Server storage is full. Please try again later.")

    size = 0
    with open(input_path, "wb") as out:
        while chunk := video.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                break
            out.write(chunk)
    if size > limit:
        os.remove(input_path)
        return _error(413, f"video is larger than {limit // (1024 * 1024)} MB.")

    capture = cv2.VideoCapture(input_path)
    readable = capture.isOpened() and capture.read()[0]
    capture.release()
    if not readable:
        os.remove(input_path)
        return _error(400, "The uploaded file is not a readable video.")

    _save_job({
        "request_id": request_id,
        "player_id": player_id,
        "status": "PROCESSING",
        "input_path": input_path,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    start_worker()
    _jobs.put(request_id)
    return {"success": True, "request_id": request_id, "player_id": player_id, "status": "PROCESSING"}


@router.get("/result/{request_id}")
def result(request_id: str, request: Request, x_api_key: Optional[str] = Header(None)):
    denied = _check_key(x_api_key)
    if denied:
        return denied
    job = _load_job(request_id)
    if not job:
        return _error(404, "Unknown request_id.")

    base = {"request_id": request_id, "player_id": job["player_id"], "status": job["status"]}
    if job["status"] == "PROCESSING":
        return {"success": True, **base}
    if job["status"] == "FAILED":
        return {"success": False, **base, "message": job.get("message")}

    public = os.getenv("APP_PUBLIC_BASE_URL", "").rstrip("/") or str(request.base_url).rstrip("/")
    video_url = f"{public}/api/app/video/{request_id}"
    return {
        "success": True,
        **base,
        "speed": job.get("speed"),
        "speed_type": job.get("speed_type"),
        "quality_score": job.get("quality_score"),
        "message": job.get("message"),
        "input_video_url": f"{video_url}?type=input",
        "output_video_url": f"{video_url}?type=output" if job.get("output_path") else None,
    }


@router.get("/video/{request_id}")
def video_file(request_id: str, type: str = "output", x_api_key: Optional[str] = Header(None)):
    denied = _check_key(x_api_key)
    if denied:
        return denied
    if type not in ("input", "output"):
        return _error(400, "type must be 'input' or 'output'.")
    job = _load_job(request_id)
    path = job.get(f"{type}_path") if job else None
    if not path or not os.path.isfile(path):
        return _error(404, "Video not found or not ready.")
    ext = os.path.splitext(path)[1].lower()
    return FileResponse(path, media_type=VIDEO_TYPES.get(ext, "video/mp4"),
                        filename=f"{job['player_id']}_{type}{ext}")
