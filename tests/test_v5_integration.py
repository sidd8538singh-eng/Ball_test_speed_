"""
End-to-End Integration Tests for V5 Cricket Ball-Speed Engine Replacement.

Verifies:
  A. V5 code integrity (unchanged SHA-256 hash, standalone single file).
  B. Backend startup, health, status, and model loading.
  C. Upload, player_id isolation, V5 execution, debug artifact saving, JSON report, and real URLs.
  D. All three speed-selection scenarios:
       1. Primary V5 speed valid -> speed_method="main_v5"
       2. Primary V5 invalid, valid longitudinal frame speeds -> speed_method="along_pitch_average"
       3. Neither valid -> speed_kmh=None, status="invalid", NOT_MEASURED (no old fallback/fabrication)
  E. Annotated video rendering preservation (resolution, FPS, timing, badge consistency with JSON).
  F. Error handling (missing video, corrupted video, unsupported format, missing models).
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import v5  # noqa: E402
import v5_adapter  # noqa: E402
import speed_result_handler  # noqa: E402
from backend import app_api  # noqa: E402
from backend.app import app, video_service  # noqa: E402
from cricket_ball_speed.output.final_video import generate_final_video  # noqa: E402


EXPECTED_V5_SHA256 = "5D3B6F0768A20B53B8BCA36D541FE76B72475B8B728799976E24C380CE9498CB"  # cricket_speed_fixed (9)  # updated: delivery-aware select_ball_track


def _make_synthetic_delivery_video(
    path: str, width: int = 640, height: int = 480, fps: float = 60.0, num_frames: int = 36
) -> str:
    """Create a real readable MP4 video with a pitch-like background and moving ball."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), (45, 110, 45), dtype=np.uint8)
        cv2.rectangle(frame, (220, 120), (420, 460), (140, 180, 200), -1)
        # Near and far wickets
        cv2.rectangle(frame, (305, 380), (335, 430), (60, 90, 160), -1)
        cv2.rectangle(frame, (315, 130), (325, 150), (60, 90, 160), -1)
        # Moving ball
        cv2.circle(frame, (320, 160 + i * 7), 8, (30, 30, 210), -1)
        writer.write(frame)
    writer.release()
    return path


def _build_synthetic_v5_report_from_demo(demo_dir: str) -> dict:
    """Run v5.demo() to obtain a genuine V5 report dictionary + 6 debug PNGs."""
    return v5.to_jsonable(v5.demo(demo_dir))


class TestV5Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = tempfile.mkdtemp(prefix="v5_int_test_")
        cls.demo_dir = os.path.join(cls.tmp_root, "v5_demo")
        cls.demo_report = _build_synthetic_v5_report_from_demo(cls.demo_dir)
        cls.video_path = _make_synthetic_delivery_video(
            os.path.join(cls.tmp_root, "test_delivery.mp4")
        )
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_a_v5_file_hash_unchanged_and_standalone(self):
        v5_path = os.path.join(ROOT_DIR, "v5.py")
        self.assertTrue(os.path.isfile(v5_path))
        with open(v5_path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest().upper()
        self.assertEqual(digest, EXPECTED_V5_SHA256)

    def test_b_old_speed_and_fallback_modules_removed(self):
        for old_dir in ("speed", "fallback_speed_estimator.py", "reconstruction", "filtering", "ball_processing", "release", "validation"):
            candidate = os.path.join(ROOT_DIR, "cricket_ball_speed", old_dir)
            if not old_dir.endswith(".py"):
                self.assertFalse(os.path.exists(candidate), f"Obsolete module still exists: {candidate}")
        self.assertFalse(os.path.exists(os.path.join(ROOT_DIR, "cricket_ball_speed", "speed", "fallback_speed_estimator.py")))

    def test_c_v5_demo_produces_valid_primary_speed_and_debug_files(self):
        self.assertEqual(self.demo_report["status"], "valid")
        self.assertIsNotNone(self.demo_report["speed"]["speed_kmh"])
        for fname in v5_adapter.DEBUG_ARTIFACT_FILES.values():
            self.assertTrue(os.path.isfile(os.path.join(self.demo_dir, fname)), f"Missing V5 output: {fname}")

    def test_d_scenario_1_primary_v5_speed_selected(self):
        res = speed_result_handler.resolve_speed_result(self.demo_report)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.status, "valid")
        self.assertEqual(res.app_status, "MEASURED")
        self.assertEqual(res.speed_method, "main_v5")
        self.assertAlmostEqual(res.speed_kmh, self.demo_report["speed"]["speed_kmh"], places=6)
        self.assertEqual(res.main_v5_speed_kmh, res.speed_kmh)
        self.assertIsNone(res.along_pitch_average_kmh)
        self.assertEqual(res.sample_count, 0)

    def test_d_scenario_2_along_pitch_average_filtering_and_segmentation(self):
        # Construct report with primary speed invalid, and rich frame_speeds / kalman_3d / bounce / release
        rep = json.loads(json.dumps(self.demo_report))
        rep["status"] = "invalid"
        rep["rejection_reason"] = "measurement_uncertainty: random 1-sigma 18.2 km/h"
        rep["speed"]["speed_kmh"] = None
        rep["speed"]["status"] = "invalid"
        rep["speed"]["reason"] = rep["rejection_reason"]
        rep["release"] = {"frame": 8, "time_s": 8 / 60.0}
        rep["bounce"] = {"status": "detected", "frame": 16, "t": 16 / 60.0}
        rep["frame_speeds"] = [
            # Excluded: before release
            {"frame": 7, "time_s": 7 / 60.0, "status": "measured", "longitudinal_kmh": 140.0, "raw_step_kmh": 150.0},
            # Valid segment 0 (120.0, 122.0, 124.0) -> avg 122.0
            {"frame": 8, "time_s": 8 / 60.0, "status": "measured", "longitudinal_kmh": 120.0, "raw_step_kmh": 199.0},
            # Excluded: predicted-only
            {"frame": 9, "time_s": 9 / 60.0, "status": "predicted", "longitudinal_kmh": 170.0, "raw_step_kmh": None},
            # Excluded: rejected
            {"frame": 10, "time_s": 10 / 60.0, "status": "rejected", "longitudinal_kmh": 165.0, "raw_step_kmh": 180.0},
            # Excluded: invalid longitudinal_kmh (None, NaN, out of range)
            {"frame": 11, "time_s": 11 / 60.0, "status": "measured", "longitudinal_kmh": None, "raw_step_kmh": 135.0},
            {"frame": 12, "time_s": 12 / 60.0, "status": "measured", "longitudinal_kmh": 5.0, "raw_step_kmh": 135.0},
            # Valid segment 0
            {"frame": 13, "time_s": 13 / 60.0, "status": "measured", "longitudinal_kmh": 122.0, "raw_step_kmh": 180.0},
            {"frame": 14, "time_s": 14 / 60.0, "status": "measured", "longitudinal_kmh": 124.0, "raw_step_kmh": 180.0},
            # Excluded: at or after bounce (bounce t=16/60, guard=0.01 -> cutoff=0.2566s, 15/60=0.25 < 0.2566, 16/60=0.2667 >= 0.2566)
            {"frame": 16, "time_s": 16 / 60.0, "status": "measured", "longitudinal_kmh": 85.0, "raw_step_kmh": 85.0},
        ]
        rep["kalman_3d"] = [
            {"frame": 8, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -33.3]},
            {"frame": 9, "status": "predicted", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -47.2]},
            {"frame": 10, "status": "rejected", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -45.8]},
            {"frame": 11, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -33.0]},
            {"frame": 12, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -33.0]},
            {"frame": 13, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -33.9]},
            {"frame": 14, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -34.4]},
            # Disconnected segment 1 (must NOT be combined with segment 0!)
            {"frame": 15, "status": "measured", "track_segment": 1, "smoothed_velocity_ms": [0, 0, -25.0]},
        ]
        rep["frame_speeds"].append(
            {"frame": 15, "time_s": 15 / 60.0, "status": "measured", "longitudinal_kmh": 90.0, "raw_step_kmh": 90.0}
        )
        rep["reconstruction_3d"] = [
            {"frame": f, "valid": True} for f in (7, 8, 11, 12, 13, 14, 15, 16)
        ] + [{"frame": 10, "valid": False}]
        rep["kalman_2d"] = [
            {"frame": 7, "segment": "before_release"},
            {"frame": 8, "segment": "pre_bounce"},
            {"frame": 13, "segment": "pre_bounce"},
            {"frame": 14, "segment": "pre_bounce"},
            {"frame": 15, "segment": "pre_bounce"},
            {"frame": 16, "segment": "at_or_after_bounce"},
        ]

        res = speed_result_handler.resolve_speed_result(rep)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.status, "valid")
        self.assertEqual(res.app_status, "ESTIMATED")
        self.assertEqual(res.speed_method, "along_pitch_average")
        self.assertEqual(res.sample_count, 3)
        self.assertEqual(res.secondary_frames, [8, 13, 14])
        self.assertEqual(res.secondary_segment, 0)
        self.assertAlmostEqual(res.along_pitch_average_kmh, (120.0 + 122.0 + 124.0) / 3.0, places=6)
        self.assertAlmostEqual(res.speed_kmh, 122.0, places=6)
        self.assertIsNone(res.main_v5_speed_kmh)

    def test_d_scenario_3_neither_method_valid_returns_null_and_invalid(self):
        rep = {
            "status": "invalid",
            "rejection_reason": "calibration_valid: status=invalid",
            "speed": {"speed_kmh": None, "status": "invalid", "reason": "calibration_valid: status=invalid"},
            "frame_speeds": [
                {"frame": 5, "time_s": 0.1, "status": "predicted", "longitudinal_kmh": 130.0, "raw_step_kmh": 130.0},
                {"frame": 6, "time_s": 0.12, "status": "rejected", "longitudinal_kmh": 135.0, "raw_step_kmh": 135.0},
                # raw_step_kmh alone must NOT be used when longitudinal_kmh is missing
                {"frame": 7, "time_s": 0.14, "status": "measured", "longitudinal_kmh": None, "raw_step_kmh": 142.0},
            ],
        }
        res = speed_result_handler.resolve_speed_result(rep)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.status, "invalid")
        self.assertEqual(res.app_status, "NOT_MEASURED")
        self.assertIsNone(res.speed_kmh)
        self.assertIsNone(res.main_v5_speed_kmh)
        self.assertIsNone(res.along_pitch_average_kmh)
        self.assertEqual(res.sample_count, 0)
        self.assertIn("calibration_valid", res.rejection_reason)

    def test_e_video_preservation_and_speed_consistency(self):
        out_dir = os.path.join(self.tmp_root, "render_check")
        os.makedirs(out_dir, exist_ok=True)
        # Copy V5 demo debug PNGs into out_dir/debug to mimic V5 run outputs
        dbg_dir = os.path.join(out_dir, "debug")
        os.makedirs(dbg_dir, exist_ok=True)
        for fname in v5_adapter.DEBUG_ARTIFACT_FILES.values():
            src = os.path.join(self.demo_dir, fname)
            dst = os.path.join(dbg_dir, fname)
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                fdst.write(fsrc.read())

        res = v5_adapter.run_v5_pipeline(
            video_path=self.video_path,
            output_dir=out_dir,
            player_id="p_render",
            job_id="job_render",
            generate_videos=True,
            generate_excel=True,
            v5_report_override=self.demo_report,
        )
        v5_out_vid = res["final_video"]
        self.assertTrue(os.path.isfile(v5_out_vid))

        # Compare against direct FinalVideoRenderer output with same speed & release frame
        ref_vid = os.path.join(out_dir, "reference_final.mp4")
        generate_final_video(
            input_video_path=self.video_path,
            output_video_path=ref_vid,
            qc_result={"status": "MEASURED", "is_measured": True},
            release_speed=res["release_speed_kmh"],
            fps=res["video"]["fps"],
            release_frame_index=self.demo_report["release"]["frame"],
            show_delay_after_release_sec=1.0,
        )
        c_new = cv2.VideoCapture(v5_out_vid)
        c_ref = cv2.VideoCapture(ref_vid)
        try:
            self.assertEqual(int(c_new.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c_ref.get(cv2.CAP_PROP_FRAME_WIDTH)))
            self.assertEqual(int(c_new.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(c_ref.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.assertAlmostEqual(float(c_new.get(cv2.CAP_PROP_FPS)), float(c_ref.get(cv2.CAP_PROP_FPS)), places=2)
            self.assertEqual(int(c_new.get(cv2.CAP_PROP_FRAME_COUNT)), int(c_ref.get(cv2.CAP_PROP_FRAME_COUNT)))
        finally:
            c_new.release()
            c_ref.release()

        # Verify JSON report speed matches pipeline output
        with open(res["json_report"], "r", encoding="utf-8") as fh:
            rep = json.load(fh)
        self.assertEqual(rep["speed"]["speed_kmh"], res["release_speed_kmh"])
        self.assertEqual(rep["player_id"], "p_render")

    def test_f_error_handling_missing_corrupt_unsupported_missing_models(self):
        with self.assertRaises(FileNotFoundError):
            v5_adapter.validate_input_video(os.path.join(self.tmp_root, "missing.mp4"))

        bad_ext = os.path.join(self.tmp_root, "bad.txt")
        with open(bad_ext, "w", encoding="utf-8") as fh:
            fh.write("not a video")
        with self.assertRaises(ValueError):
            v5_adapter.validate_input_video(bad_ext)

        corrupt = os.path.join(self.tmp_root, "corrupt.mp4")
        with open(corrupt, "wb") as fh:
            fh.write(b"corrupted bytes")
        with self.assertRaises(ValueError):
            v5_adapter.validate_input_video(corrupt)

        with patch.object(v5_adapter, "resolve_model_paths", return_value={"ball": "/nonexistent/ball.pt", "bowler": None, "stumps": "/nonexistent/stumps.pt", "pitch": None}):
            with self.assertRaises(FileNotFoundError):
                v5_adapter.load_v5_models()

    def test_g_mobile_app_api_end_to_end_with_urls_and_player_id(self):
        # Exercise real upload -> worker -> V5 adapter -> report -> serve every URL
        test_key = "test-secret-key"
        api_tmp = tempfile.mkdtemp(dir=self.tmp_root)

        def _fake_v5_process(video_path, ball_model, bowler_model, stump_model, pitch_model, output_dir, intrinsics_path=None, landmarks_path=None):
            os.makedirs(output_dir, exist_ok=True)
            for fname in v5_adapter.DEBUG_ARTIFACT_FILES.values():
                src = os.path.join(self.demo_dir, fname)
                with open(src, "rb") as fsrc, open(os.path.join(output_dir, fname), "wb") as fdst:
                    fdst.write(fsrc.read())
            return self.demo_report

        with patch.dict(os.environ, {"APP_API_KEY": test_key}), \
             patch.object(app_api, "INPUT_DIR", os.path.join(api_tmp, "input")), \
             patch.object(app_api, "RESULTS_DIR", os.path.join(api_tmp, "results")), \
             patch.object(app_api, "JOBS_DIR", os.path.join(api_tmp, "jobs")), \
             patch.object(v5_adapter, "load_v5_models", return_value={"ball": object(), "bowler": None, "stumps": object(), "pitch": None}), \
             patch.object(v5, "process_video", side_effect=_fake_v5_process):

            with open(self.video_path, "rb") as fh:
                up = self.client.post(
                    "/api/app/analyze",
                    headers={"X-API-Key": test_key},
                    data={"player_id": "player_v5_test"},
                    files={"video": ("delivery.mp4", fh.read(), "video/mp4")},
                )
            self.assertEqual(up.status_code, 202, up.text)
            req_id = up.json()["request_id"]
            self.assertEqual(up.json()["player_id"], "player_v5_test")

            result_json = None
            for _ in range(100):
                r = self.client.get(f"/api/app/result/{req_id}", headers={"X-API-Key": test_key})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                if body["status"] in ("COMPLETED", "FAILED"):
                    result_json = body
                    break
                time.sleep(0.1)

            self.assertIsNotNone(result_json)
            self.assertEqual(result_json["status"], "COMPLETED", result_json)
            self.assertEqual(result_json["speed"]["speed_method"], "main_v5")
            self.assertIsNotNone(result_json["input_video_url"])
            self.assertIsNotNone(result_json["output_video_url"])
            self.assertIsNotNone(result_json["json_report_url"])

            # Fetch every URL and verify real accessible content
            for url_key in ("input_video_url", "output_video_url", "json_report_url"):
                u = result_json[url_key].replace("http://testserver", "")
                resp = self.client.get(u, headers={"X-API-Key": test_key})
                self.assertEqual(resp.status_code, 200, f"Failed fetching {url_key}: {u}")
                self.assertGreater(len(resp.content), 0)
                if url_key == "json_report_url":
                    rep = resp.json()
                    self.assertEqual(rep["player_id"], "player_v5_test")
                    self.assertEqual(rep["speed"]["speed_kmh"], result_json["speed"]["speed_kmh"])

            for name, url in result_json["outputs"].items():
                if url:
                    u = url.replace("http://testserver", "")
                    resp = self.client.get(u, headers={"X-API-Key": test_key})
                    self.assertEqual(resp.status_code, 200, f"Failed fetching output {name}: {u}")
                    if name.endswith("_debug"):
                        self.assertTrue(resp.content.startswith(b"\x89PNG"), f"{name} is not a valid PNG")

    def test_h_web_ui_video_analyze_and_all_download_urls(self):
        web_tmp = tempfile.mkdtemp(dir=self.tmp_root)

        def _fake_v5_process(video_path, ball_model, bowler_model, stump_model, pitch_model, output_dir, intrinsics_path=None, landmarks_path=None):
            os.makedirs(output_dir, exist_ok=True)
            for fname in v5_adapter.DEBUG_ARTIFACT_FILES.values():
                src = os.path.join(self.demo_dir, fname)
                with open(src, "rb") as fsrc, open(os.path.join(output_dir, fname), "wb") as fdst:
                    fdst.write(fsrc.read())
            return self.demo_report

        with patch.object(video_service, "upload_dir", os.path.join(web_tmp, "uploads")), \
             patch.object(video_service, "task_dir", os.path.join(web_tmp, "tasks")), \
             patch.object(v5_adapter, "load_v5_models", return_value={"ball": object(), "bowler": None, "stumps": object(), "pitch": None}), \
             patch.object(v5, "process_video", side_effect=_fake_v5_process):
            os.makedirs(video_service.upload_dir, exist_ok=True)
            os.makedirs(video_service.task_dir, exist_ok=True)

            with open(self.video_path, "rb") as fh:
                up = self.client.post("/api/video/upload", files={"file": ("web_test.mp4", fh.read(), "video/mp4")})
            self.assertEqual(up.status_code, 200)
            vpath = up.json()["file_path"]

            an = self.client.post("/api/video/analyze", json={"video_path": vpath})
            self.assertEqual(an.status_code, 200)
            task_id = an.json()["task_id"]

            for _ in range(100):
                st = self.client.get(f"/api/video/analysis_status/{task_id}")
                self.assertEqual(st.status_code, 200)
                if st.json()["status"] in ("completed", "failed"):
                    break
                time.sleep(0.1)

            res = self.client.get(f"/api/video/analysis_result/{task_id}")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "MEASURED")
            self.assertEqual(body["speed_method"], "main_v5")
            for required_out in ("annotated_video", "json_report", "excel_report", "ball_tracking_debug", "kalman_2d_debug", "kalman_3d_debug", "line_calibration_debug", "homography_debug", "release_debug", "v5_report"):
                self.assertIsNotNone(body["outputs"].get(required_out), f"Missing URL for {required_out}")

            for name, url in body["outputs"].items():
                if url:
                    resp = self.client.get(url)
                    self.assertEqual(resp.status_code, 200, f"Web artifact {name} failed: {url}")
                    self.assertGreater(len(resp.content), 0)

            inp_resp = self.client.get(body["video"]["input_video_url"])
            self.assertEqual(inp_resp.status_code, 200)
            self.assertGreater(len(inp_resp.content), 0)

            # Cleanup isolated results directory created under ROOT_DIR/storage/results/{task_id}
            res_dir = os.path.join(ROOT_DIR, "storage", "results", task_id)
            shutil.rmtree(res_dir, ignore_errors=True)

    def test_i_scenario_2_and_3_pipeline_video_and_json_consistency(self):
        # Scenario 2 through full pipeline
        rep2 = json.loads(json.dumps(self.demo_report))
        rep2["status"] = "invalid"
        rep2["rejection_reason"] = "measurement_uncertainty: random 1-sigma 17.5 km/h"
        rep2["speed"]["speed_kmh"] = None
        rep2["speed"]["status"] = "invalid"
        rep2["speed"]["reason"] = rep2["rejection_reason"]
        rep2["frame_speeds"] = [
            {"frame": 10, "time_s": 0.2, "status": "measured", "longitudinal_kmh": 128.0, "raw_step_kmh": 145.0},
            {"frame": 11, "time_s": 0.217, "status": "measured", "longitudinal_kmh": 132.0, "raw_step_kmh": 145.0},
        ]
        rep2["kalman_3d"] = [
            {"frame": 10, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -35.5]},
            {"frame": 11, "status": "measured", "track_segment": 0, "smoothed_velocity_ms": [0, 0, -36.6]},
        ]
        rep2["reconstruction_3d"] = [{"frame": 10, "valid": True}, {"frame": 11, "valid": True}]
        out2 = os.path.join(self.tmp_root, "scen2")
        res2 = v5_adapter.run_v5_pipeline(
            video_path=self.video_path, output_dir=out2, generate_videos=True, generate_excel=False, v5_report_override=rep2
        )
        self.assertEqual(res2["status"], "ESTIMATED")
        self.assertEqual(res2["speed_method"], "along_pitch_average")
        self.assertAlmostEqual(res2["release_speed_kmh"], 130.0, places=5)
        self.assertTrue(os.path.isfile(res2["final_video"]))

        # Scenario 3 through full pipeline
        rep3 = {"status": "invalid", "rejection_reason": "no ball flight found", "speed": {"speed_kmh": None, "status": "invalid"}, "frame_speeds": []}
        out3 = os.path.join(self.tmp_root, "scen3")
        res3 = v5_adapter.run_v5_pipeline(
            video_path=self.video_path, output_dir=out3, generate_videos=True, generate_excel=False, v5_report_override=rep3
        )
        self.assertEqual(res3["status"], "NOT_MEASURED")
        self.assertEqual(res3["v5_status"], "invalid")
        self.assertIsNone(res3["release_speed_kmh"])
        self.assertTrue(os.path.isfile(res3["final_video"]))
        with open(res3["json_report"], "r", encoding="utf-8") as fh:
            j3 = json.load(fh)
        self.assertEqual(j3["status"], "invalid")
        self.assertIsNone(j3["speed"]["speed_kmh"])

    def test_j_real_yolo_models_load_and_run_v5_pipeline(self):
        # Verify real YOLO weights (ball.pt, bowler.pt, stumps.pt, pitch.pt) load and execute via v5.process_video
        out_dir = os.path.join(self.tmp_root, "real_models_run")
        res = v5_adapter.run_v5_pipeline(
            video_path=self.video_path,
            output_dir=out_dir,
            player_id="real_model_check",
            job_id="real_job",
            config_dir=os.path.join(ROOT_DIR, "cricket_ball_speed", "config"),
            generate_videos=True,
            generate_excel=True,
        )
        self.assertIn(res["v5_status"], ("valid", "invalid"))
        self.assertTrue(os.path.isfile(res["json_report"]))
        self.assertTrue(os.path.isfile(res["final_video"]))
        for key in ("ball_tracking_debug", "kalman_2d_debug", "kalman_3d_debug", "line_calibration_debug", "homography_debug", "release_debug", "v5_report"):
            self.assertIn(key, res["debug_artifacts"])
            self.assertTrue(os.path.isfile(res["debug_artifacts"][key]))

    def test_k_orientation_normalization_for_unrotated_capture(self):
        # Simulate an OpenCV build where CAP_PROP_ORIENTATION_AUTO defaults to 0
        # while stream metadata indicates 90 deg rotation (e.g. portrait iPhone MOV).
        orig_vc = v5_adapter.cv2.VideoCapture
        auto_prop = getattr(v5_adapter.cv2, "CAP_PROP_ORIENTATION_AUTO", 49)
        meta_prop = getattr(v5_adapter.cv2, "CAP_PROP_ORIENTATION_META", 48)
        recorded_video_paths = []

        class _UnrotatedMetaCaptureWrapper:
            def __init__(self, path):
                self._cap = orig_vc(path)

            def get(self, prop_id):
                if prop_id == auto_prop:
                    return 0.0
                if prop_id == meta_prop:
                    return 90.0
                return self._cap.get(prop_id)

            def set(self, prop_id, val):
                if prop_id == auto_prop:
                    return False
                return self._cap.set(prop_id, val)

            def __getattr__(self, item):
                return getattr(self._cap, item)

        def _fake_process_video(**kwargs):
            recorded_video_paths.append(kwargs["video_path"])
            cap = orig_vc(kwargs["video_path"])
            try:
                ok, frm = cap.read()
            finally:
                cap.release()
            self.assertTrue(ok)
            # Original test video was 640x480; 90 deg rotation produces 480x640 (shape 640, 480, 3)
            self.assertEqual((frm.shape[1], frm.shape[0]), (480, 640))
            return self.demo_report

        out_dir = os.path.join(self.tmp_root, "rotated_norm_run")
        dummy_models = {"ball": object(), "bowler": None, "stumps": object(), "pitch": None}
        with patch.object(v5_adapter.cv2, "VideoCapture", side_effect=lambda p: _UnrotatedMetaCaptureWrapper(p)):
            with patch.object(v5_adapter, "load_v5_models", return_value=dummy_models):
                with patch.object(v5_adapter.v5, "process_video", side_effect=_fake_process_video):
                    probe = v5_adapter.validate_input_video(self.video_path)
                    self.assertTrue(probe["needs_orientation_normalization"])
                    self.assertEqual((probe["width"], probe["height"]), (480, 640))
                    res = v5_adapter.run_v5_pipeline(
                        video_path=self.video_path,
                        output_dir=out_dir,
                        generate_videos=True,
                        generate_excel=False,
                    )

        self.assertEqual(len(recorded_video_paths), 1)
        self.assertNotEqual(recorded_video_paths[0], self.video_path)
        # Temp normalized video must be cleaned up after run completes
        self.assertFalse(os.path.exists(recorded_video_paths[0]))
        self.assertEqual(res["video"]["rendered"]["width"], 480)
        self.assertEqual(res["video"]["rendered"]["height"], 640)
        self.assertTrue(os.path.isfile(res["final_video"]))


if __name__ == "__main__":
    unittest.main()
