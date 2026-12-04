"""
Mobile app API: upload a delivery video with a player_id, analyse it automatically,
return the speed as JSON together with the input, output, report, and debug URLs.

    POST /api/app/analyze              multipart: player_id, video
    GET  /api/app/result/{request_id}
    GET  /api/app/video/{request_id}?type=input|output
    GET  /api/app/artifact/{request_id}/{artifact_name}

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
import sys
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import cv2
from fastapi import APIRouter, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

logger = logging.getLogger("ZootaDRS.AppAPI")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import v5_adapter  # noqa: E402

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
ARTIFACT_MEDIA_TYPES = {
    "report.json": ("json_report", "application/json"),
    "v5_report.json": ("v5_report", "application/json"),
    "summary.xlsx": (
        "excel_report",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    "ball_track_debug.png": ("ball_tracking_debug", "image/png"),
    "ball_2d_kalman_debug.png": ("kalman_2d_debug", "image/png"),
    "ball_3d_kalman_debug.png": ("kalman_3d_debug", "image/png"),
    "line_calibration_debug.png": ("line_calibration_debug", "image/png"),
    "homography_debug.png": ("homography_debug", "image/png"),
    "release_debug.png": ("release_debug", "image/png"),
}
PLAYER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
REQUEST_ID_RE = re.compile(r"^[a-f0-9]{32}$")

router = APIRouter(prefix="/api/app", tags=["Mobile App"])

_jobs: "queue.Queue[str]" = queue.Queue()
_worker_lock = threading.Lock()
_job_file_lock = threading.Lock()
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
    import time
    os.makedirs(JOBS_DIR, exist_ok=True)
    target = _job_path(job["request_id"])
    tmp = target + ".tmp"
    with _job_file_lock:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(job, f, default=str)
        for attempt in range(5):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)


def _load_job(request_id: str) -> Optional[Dict[str, Any]]:
    if not REQUEST_ID_RE.match(request_id):
        return None
    with _job_file_lock:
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
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        os.remove(source)
        return target
    return source


def _make_url_builder(request_id: str):
    public = os.getenv("APP_PUBLIC_BASE_URL", "").rstrip("/")
    artifact_names = {kind: fname for fname, (kind, _) in ARTIFACT_MEDIA_TYPES.items()}

    def _build(kind: str, _path: str) -> Optional[str]:
        if kind == "input_video":
            rel = f"/api/app/video/{request_id}?type=input"
        elif kind == "annotated_video":
            rel = f"/api/app/video/{request_id}?type=output"
        elif kind in artifact_names:
            rel = f"/api/app/artifact/{request_id}/{artifact_names[kind]}"
        else:
            return None
        return f"{public}{rel}" if public else rel

    return _build


def _run_pipeline(video_path: str, output_dir: str, player_id: str, request_id: str) -> Dict[str, Any]:
    return v5_adapter.run_v5_pipeline(
        video_path=video_path,
        output_dir=output_dir,
        player_id=player_id,
        job_id=request_id,
        config_dir=CBS_CONFIG_DIR,
        generate_videos=True,
        generate_excel=True,
        url_builder=_make_url_builder(request_id),
        video_postprocessor=_to_h264,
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
        res = _run_pipeline(job["input_path"], output_dir, job["player_id"], request_id)

        final_speed = _number(res.get("release_speed_kmh"))
        output_path = res.get("final_video")
        if not output_path or not os.path.isfile(output_path):
            output_path = None

        artifact_paths: Dict[str, str] = {}
        if res.get("json_report") and os.path.isfile(res["json_report"]):
            artifact_paths["json_report"] = res["json_report"]
        if res.get("excel_report") and os.path.isfile(res["excel_report"]):
            artifact_paths["excel_report"] = res["excel_report"]
        for k, p in (res.get("debug_artifacts") or {}).items():
            if p and os.path.isfile(p):
                artifact_paths[k] = p

        job.update(
            status="COMPLETED",
            speed={
                "release_kmh": final_speed,
                "release_mph": round(final_speed * 0.621371, 1) if final_speed else None,
                "c1_c2_kmh": _number(res.get("c1_c2_speed_kmh")),
                "speed_kmh": res.get("release_speed_kmh"),
                "main_v5_speed_kmh": res.get("main_v5_speed_kmh"),
                "along_pitch_average_kmh": res.get("along_pitch_average_kmh"),
                "speed_method": res.get("speed_method"),
                "sample_count": res.get("sample_count"),
                "status": res.get("v5_status"),
                "uncertainty_kmh": res.get("uncertainty_kmh"),
                "confidence": res.get("confidence"),
            },
            speed_type=res.get("status"),
            speed_method=res.get("speed_method"),
            quality_score=res.get("qc_score"),
            message=None if final_speed else (res.get("rejection_reason") or "Speed could not be measured."),
            output_path=output_path,
            artifact_paths=artifact_paths,
            outputs=res.get("outputs") or {},
        )
    except Exception as exc:
        logger.exception("App analysis %s failed", request_id)
        job.update(
            status="FAILED",
            message=f"Could not analyse this video: {exc}",
            output_path=None,
        )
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

    def _abs(url: Optional[str]) -> Optional[str]:
        if not url:
            return None
        if url.startswith("http://") or url.startswith("https://"):
            return url
        return f"{public}{url}"

    video_url = f"{public}/api/app/video/{request_id}"
    outputs = {k: _abs(v) for k, v in (job.get("outputs") or {}).items()}
    return {
        "success": True,
        **base,
        "speed": job.get("speed"),
        "speed_type": job.get("speed_type"),
        "speed_method": job.get("speed_method"),
        "quality_score": job.get("quality_score"),
        "message": job.get("message"),
        "input_video_url": f"{video_url}?type=input",
        "output_video_url": f"{video_url}?type=output" if job.get("output_path") else None,
        "json_report_url": outputs.get("json_report"),
        "outputs": outputs,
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


@router.get("/artifact/{request_id}/{artifact_name}")
def artifact_file(request_id: str, artifact_name: str, x_api_key: Optional[str] = Header(None)):
    denied = _check_key(x_api_key)
    if denied:
        return denied
    if artifact_name not in ARTIFACT_MEDIA_TYPES:
        return _error(400, "Unknown artifact name.")
    job = _load_job(request_id)
    if not job:
        return _error(404, "Unknown request_id.")
    kind, media_type = ARTIFACT_MEDIA_TYPES[artifact_name]
    path = (job.get("artifact_paths") or {}).get(kind)
    if not path or not os.path.isfile(path):
        return _error(404, "Artifact not found or not ready.")
    return FileResponse(path, media_type=media_type, filename=artifact_name)
