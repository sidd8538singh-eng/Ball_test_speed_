"""
"App Videos" section of the website: every video sent by the mobile app, grouped by player.

    GET /api/app/admin/videos                      header X-Admin-Password
    GET /api/app/admin/file?key=..&kind=..&exp=..&sig=..   signed link used by the video player

Password: env APP_ADMIN_PASSWORD. The section is disabled while it is empty.
"""

import glob
import hashlib
import hmac
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, Request
from fastapi.responses import FileResponse, JSONResponse

try:
    from .app_api import JOBS_DIR, RESULTS_DIR, ROOT_DIR, VIDEO_TYPES
except ImportError:
    from app_api import JOBS_DIR, RESULTS_DIR, ROOT_DIR, VIDEO_TYPES

UPLOADS_DIR = os.path.join(ROOT_DIR, "storage", "uploads")
LEGACY_PREFIX = "wpl_sq_"  # file names used by earlier app builds (no player id was sent)
LINK_LIFETIME_SEC = 6 * 3600
PLACEHOLDER_MARKS = ("Tier 3 Calibrated Delivery Stride Speed",)

router = APIRouter(prefix="/api/app/admin", tags=["App Videos"])

_players: Dict[str, Dict[str, str]] = {}
_failures: Dict[str, List[float]] = {}
_lock = threading.Lock()


def _error(code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=code, content={"success": False, "message": message})


def _sign(password: str, key: str, kind: str, exp: int) -> str:
    return hmac.new(password.encode(), f"{key}|{kind}|{exp}".encode(), hashlib.sha256).hexdigest()


def _player_info(player_id: str) -> Dict[str, str]:
    """Name and city from the WPL player directory (cached). Never includes the mobile number."""
    if not player_id.isdigit():
        return {"name": "Test player", "city": ""}
    with _lock:
        if player_id in _players:
            return _players[player_id]
    base = os.getenv("APP_PLAYER_LOOKUP_URL", "https://wplspeedqueen.com/api/speedqueen/players/")
    try:
        url = f"{base}?{urllib.parse.urlencode({'player_id': player_id})}"
        with urllib.request.urlopen(url, timeout=6) as response:
            row = (json.load(response).get("results") or [{}])[0]
    except Exception:
        return {"name": "", "city": ""}  # not cached: try again next time
    info = {"name": str(row.get("name") or ""), "city": str(row.get("city") or "")}
    with _lock:
        _players[player_id] = info
    return info


def _read_report(path: Optional[str]) -> Dict[str, Any]:
    """Speed summary from a *_report.json, flagging values that are not based on the ball."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError):
        return {}
    speed_block = report.get("speed") or {}
    release = (report.get("speed_measurement") or {}).get("release_speed") or {}
    logs = " ".join(str(line) for line in release.get("calculation_logs") or [])
    speed_kmh = speed_block.get("speed_kmh") if "speed_kmh" in speed_block else release.get("speed_km_h")
    speed_type = report.get("app_status") or release.get("status") or speed_block.get("status")
    return {
        "speed_kmh": speed_kmh,
        "speed_type": speed_type,
        "placeholder": any(mark in logs for mark in PLACEHOLDER_MARKS),
    }


def _legacy_output(stem: str) -> str:
    """The H.264 copy of an older result video when it exists (browsers cannot play the original)."""
    converted = os.path.join(RESULTS_DIR, f"{stem}_final_h264.mp4")
    return converted if os.path.isfile(converted) else os.path.join(RESULTS_DIR, f"{stem}_final.mp4")


def _app_videos() -> List[Dict[str, Any]]:
    videos = []
    for path in glob.glob(os.path.join(JOBS_DIR, "*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                job = json.load(f)
        except (OSError, ValueError):
            continue
        request_id = job.get("request_id", "")
        player_id = job.get("player_id", "")
        reports = glob.glob(os.path.join(RESULTS_DIR, player_id, request_id, "*_report.json"))
        report = _read_report(reports[0]) if reports else {}
        speed = (job.get("speed") or {}).get("release_kmh")
        videos.append({
            "key": request_id,
            "player_id": player_id,
            "uploaded_at": job.get("created_at"),
            "status": job.get("status"),
            "speed_kmh": speed,
            "speed_type": job.get("speed_type"),
            "placeholder": report.get("placeholder", False),
            "message": job.get("message"),
            "files": {"input": job.get("input_path"), "output": job.get("output_path")},
        })
    return videos


def _legacy_videos() -> List[Dict[str, Any]]:
    videos = []
    for path in glob.glob(os.path.join(UPLOADS_DIR, f"{LEGACY_PREFIX}*")):
        stem, ext = os.path.splitext(os.path.basename(path))
        if ext.lower() not in VIDEO_TYPES or os.path.getsize(path) < 10_000:
            continue
        report = _read_report(os.path.join(RESULTS_DIR, f"{stem}_report.json"))
        videos.append({
            "key": stem,
            "player_id": None,
            "uploaded_at": datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).isoformat(),
            "status": "COMPLETED" if report else "NO RESULT",
            "speed_kmh": report.get("speed_kmh"),
            "speed_type": report.get("speed_type"),
            "placeholder": report.get("placeholder", False),
            "message": None,
            "files": {"input": path, "output": _legacy_output(stem)},
        })
    return videos


@router.get("/videos")
def list_videos(request: Request, x_admin_password: Optional[str] = Header(None)):
    password = os.getenv("APP_ADMIN_PASSWORD", "")
    if not password:
        return _error(503, "App Videos is not configured on the server.")
    client = request.headers.get("x-forwarded-for", "").split(",")[-1].strip() or (
        request.client.host if request.client else "")
    now = time.time()
    with _lock:
        recent = [t for t in _failures.get(client, []) if now - t < 600]
        _failures[client] = recent
    if len(recent) >= 10:
        return _error(429, "Too many wrong passwords. Try again in 10 minutes.")
    if not x_admin_password or not hmac.compare_digest(x_admin_password.encode(), password.encode()):
        with _lock:
            _failures[client].append(now)
        return _error(401, "Wrong password.")

    exp = int(now) + LINK_LIFETIME_SEC

    def public(video: Dict[str, Any]) -> Dict[str, Any]:
        files = video.pop("files")
        for kind in ("input", "output"):
            path = files.get(kind)
            link = None
            if path and os.path.isfile(path):
                query = urllib.parse.urlencode({
                    "key": video["key"], "kind": kind, "exp": exp,
                    "sig": _sign(password, video["key"], kind, exp),
                })
                link = f"/api/app/admin/file?{query}"
            video[f"{kind}_url"] = link
        return video

    newest = lambda v: v.get("uploaded_at") or ""
    players: Dict[str, Dict[str, Any]] = {}
    for video in sorted(_app_videos(), key=newest, reverse=True):
        pid = video["player_id"]
        if pid not in players:
            players[pid] = {"player_id": pid, **_player_info(pid), "videos": []}
        players[pid]["videos"].append(public(video))
    return {
        "success": True,
        "players": list(players.values()),
        "legacy": [public(v) for v in sorted(_legacy_videos(), key=newest, reverse=True)],
    }


@router.get("/file")
def video_file(key: str, kind: str, exp: int, sig: str):
    password = os.getenv("APP_ADMIN_PASSWORD", "")
    if not password or kind not in ("input", "output") or exp < time.time() \
            or not hmac.compare_digest(_sign(password, key, kind, exp), sig):
        return _error(403, "This video link is invalid or has expired.")
    path = None
    if re.fullmatch(r"[a-f0-9]{32}", key):
        for video in _app_videos():
            if video["key"] == key:
                path = video["files"].get(kind)
    elif re.fullmatch(LEGACY_PREFIX + r"[A-Za-z0-9_-]+", key):
        if kind == "output":
            path = _legacy_output(key)
        else:
            matches = glob.glob(os.path.join(UPLOADS_DIR, f"{key}.*"))
            path = matches[0] if matches else None
    if not path or not os.path.isfile(path):
        return _error(404, "Video not found.")
    ext = os.path.splitext(path)[1].lower()
    return FileResponse(path, media_type=VIDEO_TYPES.get(ext, "video/mp4"),
                        filename=os.path.basename(path), content_disposition_type="inline")
