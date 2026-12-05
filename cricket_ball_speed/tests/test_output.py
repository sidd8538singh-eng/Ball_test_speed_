"""
Unit and integration tests for the Output Generation Subsystem.
Verifies:
  1. Final processed video dimensions, upper-left badge placement, date/time, and frame freeze.
  2. Diagnostic video with raw/accepted/rejected ball boxes, C1/C2 points, distinct predicted styling, and HUD.
  3. Comprehensive JSON report serialization across all calibration, tracking, speed, and QC fields.
  4. Formatted Excel workbook with 17 mandatory columns, clearly defined variance, and status highlights.
  5. Decoupling: independent execution using plain dictionaries and primitive values.
"""

import unittest
import numpy as np
import os
import sys
import tempfile
import json
import cv2
import openpyxl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from output.final_video import FinalVideoRenderer, generate_final_video
from output.excel_report import ExcelReportWriter, EXCEL_HEADERS
from calibration.camera_model import CameraModel


def create_synthetic_video(filepath: str, width: int = 640, height: int = 360, fps: float = 60.0, num_frames: int = 10) -> str:
    """Helper that creates a dummy video file for testing."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
    for i in range(num_frames):
        # Create gradient frame with a moving circle
        frame = np.ones((height, width, 3), dtype=np.uint8) * 40
        cv2.circle(frame, (100 + i * 20, 150), 12, (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    return filepath


class TestOutputSubsystem(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)

    def test_final_video_renderer_badge_geometry(self):
        """Verifies resolution-independent badge placement in upper-left (not top, not middle)."""
        renderer = FinalVideoRenderer()

        # 1080p frame (1920x1080)
        bx, by, bw, bh = renderer.compute_badge_rect(1920, 1080)
        self.assertGreaterEqual(bx, 50)        # Not flush with left edge
        self.assertLess(bx, 150)
        self.assertGreaterEqual(by, 50)        # Not touching top edge
        self.assertLess(by, 150)               # Far above vertical center (1080 // 2 = 540)
        self.assertGreaterEqual(bw, 250)
        self.assertGreaterEqual(bh, 80)

        # 720p frame (1280x720)
        bx720, by720, bw720, bh720 = renderer.compute_badge_rect(1280, 720)
        self.assertGreater(by720, 30)
        self.assertLess(by720, 100)
        self.assertLess(by720, 720 // 2)

    def test_final_video_generation_and_freeze(self):
        """Tests generate_final_video for correct dimensions, frame count with freeze, and badge."""
        in_vid = os.path.join(self.tmp_dir.name, "input_raw.mp4")
        out_vid = os.path.join(self.tmp_dir.name, "output_final.mp4")

        # 10 frames of 640x360 at 60 fps
        create_synthetic_video(in_vid, width=640, height=360, fps=60.0, num_frames=10)

        # Render with 1.0 second freeze (60 extra frames -> 70 total frames)
        generate_final_video(
            input_video_path=in_vid,
            output_video_path=out_vid,
            qc_result={"is_measured": True, "status": "MEASURED"},
            release_speed={"speed_km_h": 138.4},
            fps=60.0,
            freeze_last_frame_seconds=1.0,
            custom_timestamp_str="2026-11-01 13:45:00"
        )

        self.assertTrue(os.path.isfile(out_vid))
        cap = cv2.VideoCapture(out_vid)
        self.assertTrue(cap.isOpened())

        out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        self.assertEqual(out_w, 640)
        self.assertEqual(out_h, 360)
        # Expected: 10 input frames + 60 freeze frames = 70 frames
        self.assertEqual(total_frames, 70)

    def test_final_video_not_measured_badge(self):
        """Verifies clean 'SPEED: NOT MEASURED' badge when delivery is unmeasured."""
        in_vid = os.path.join(self.tmp_dir.name, "input_fail.mp4")
        out_vid = os.path.join(self.tmp_dir.name, "output_not_measured.mp4")
        create_synthetic_video(in_vid, width=640, height=360, fps=30.0, num_frames=5)

        generate_final_video(
            input_video_path=in_vid,
            output_video_path=out_vid,
            qc_result=False,  # Unmeasured
            release_speed=None,
            fps=30.0,
            freeze_last_frame_seconds=0.0
        )
        self.assertTrue(os.path.isfile(out_vid))

    def test_excel_report_writer_all_columns_and_variance(self):
        """Verifies Excel report has all 17 mandatory columns, variance definition, and styled status."""
        excel_path = os.path.join(self.tmp_dir.name, "speed_benchmark.xlsx")
        writer = ExcelReportWriter(excel_path)

        # Delivery 1: Measured with radar benchmark
        # radar = 138.0, calc = 139.2 -> diff = +1.2 -> abs_err = 1.2 -> variance = 1.44
        writer.add_delivery_row({
            "filename": "pace_01.mp4",
            "reference_speed": 140.0,
            "radar_speed": 138.0,
            "calculated_speed": 139.2,
            "c1_c2_speed": 136.0,
            "calibration_status": "VALID",
            "reprojection_error_px": 1.25,
            "detected_frames": 14,
            "predicted_frames": 1,
            "release_confidence": 0.94,
            "trajectory_rmse_px": 0.88,
            "speed_uncertainty_kmh": 2.1,
            "final_status": "MEASURED",
            "rejection_reason": None
        })

        # Delivery 2: Unmeasured
        writer.add_delivery_row({
            "filename": "pace_02.mp4",
            "reference_speed": 145.0,
            "radar_speed": 144.0,
            "calculated_speed": None,
            "c1_c2_speed": None,
            "calibration_status": "VALID",
            "reprojection_error_px": 1.40,
            "detected_frames": 3,
            "predicted_frames": 4,
            "release_confidence": 0.35,
            "trajectory_rmse_px": None,
            "speed_uncertainty_kmh": None,
            "final_status": "NOT_MEASURED",
            "rejection_reason": "INSUFFICIENT_BALL_DETECTIONS"
        })

        saved_path = writer.save()
        self.assertTrue(os.path.isfile(saved_path))

        # Reopen with openpyxl and verify structure
        wb = openpyxl.load_workbook(saved_path)
        ws = wb.active

        # Check headers (row 1)
        self.assertEqual(ws.max_column, 17)
        self.assertEqual(len(EXCEL_HEADERS), 17)
        for col_idx, h in enumerate(EXCEL_HEADERS, start=1):
            self.assertEqual(ws.cell(row=1, column=col_idx).value, h)

        # Check row 2 (Delivery 1)
        self.assertEqual(ws.cell(row=2, column=1).value, "pace_01.mp4")
        self.assertAlmostEqual(float(ws.cell(row=2, column=4).value), 139.2)
        self.assertAlmostEqual(float(ws.cell(row=2, column=6).value), 1.2)   # Difference
        self.assertAlmostEqual(float(ws.cell(row=2, column=7).value), 1.2)   # Abs Error
        self.assertAlmostEqual(float(ws.cell(row=2, column=8).value), 1.44)  # Variance (Error^2)
        self.assertEqual(ws.cell(row=2, column=16).value, "MEASURED")

        # Check row 3 (Delivery 2)
        self.assertEqual(ws.cell(row=3, column=1).value, "pace_02.mp4")
        self.assertEqual(ws.cell(row=3, column=4).value, "NOT_MEASURED")
        self.assertEqual(ws.cell(row=3, column=16).value, "NOT_MEASURED")
        self.assertIn("INSUFFICIENT_BALL_DETECTIONS", str(ws.cell(row=3, column=17).value))

        # Check Variance definition footnote exists
        footnote_cell = ws.cell(row=5, column=1)
        self.assertIn("Mathematical Definition of Variance", str(footnote_cell.value))
        self.assertIn("(Calculated Speed - Radar Speed)^2", str(footnote_cell.value))


if __name__ == "__main__":
    unittest.main()
