"""
Cricket Ball Speed Measurement System - Main Orchestrator.
Delegates delivery processing to the standalone V5 engine via v5_adapter.
"""

import argparse
import logging
import os
import sys
from typing import Any, Callable, Dict, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import v5_adapter  # noqa: E402


def setup_logger(log_level: str = "INFO", log_dir: str = "storage/logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("CricketBallSpeed")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s", datefmt="%H:%M:%S")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, "cricket_speed.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


class CricketSpeedPipeline:
    """End-to-end processing pipeline backed by the V5 cricket ball-speed engine."""

    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir if os.path.isabs(config_dir) else os.path.join(CURRENT_DIR, config_dir)
        self.logger = setup_logger(log_dir=os.path.join(ROOT_DIR, "storage", "logs"))

    def process_delivery(
        self,
        video_path: str,
        calibration_path: Optional[str] = None,
        custom_calibration_data: Optional[Dict[str, Any]] = None,
        calibrate_only: bool = False,
        headless: bool = True,
        force_manual: bool = False,
        radar_speed: Optional[float] = None,
        output_dir: Optional[str] = None,
        generate_videos: bool = True,
        generate_diagnostic: bool = False,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        intrinsics_path: Optional[str] = None,
        landmarks_path: Optional[str] = None,
        player_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run V5 bowling speed analysis, video rendering, and reporting."""
        if calibrate_only:
            probe = v5_adapter.validate_input_video(video_path)
            models = v5_adapter.load_v5_models(config_dir=self.config_dir)
            import cv2
            import v5
            cap = cv2.VideoCapture(video_path)
            n_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            cal = v5.calibrate(
                v5.sample_calibration_frames(video_path, n_hint),
                models["stumps"],
                models["pitch"],
                intrinsics_path,
                landmarks_path,
            )
            return {
                "status": "CALIBRATION_COMPLETED" if cal.status == "valid" else "CALIBRATION_INVALID",
                "calibration": cal.to_dict(),
                "video": probe,
            }

        results_dir = output_dir or os.path.join(ROOT_DIR, "storage", "results")
        return v5_adapter.run_v5_pipeline(
            video_path=video_path,
            output_dir=results_dir,
            player_id=player_id,
            job_id=job_id,
            config_dir=self.config_dir,
            intrinsics_path=intrinsics_path,
            landmarks_path=landmarks_path,
            radar_speed=radar_speed,
            generate_videos=generate_videos,
            generate_excel=True,
            progress_callback=progress_callback,
        )


def main():
    parser = argparse.ArgumentParser(description="Cricket Bowling Speed Measurement System (V5 Engine)")
    parser.add_argument("--video", type=str, required=True, help="Path to cricket video file")
    parser.add_argument("--intrinsics", type=str, default=None, help="Optional camera intrinsics JSON/NPZ")
    parser.add_argument("--landmarks", type=str, default=None, help="Optional surveyed ground landmarks JSON")
    parser.add_argument("--config-dir", type=str, default="config", help="Path to configuration directory")
    parser.add_argument("--output-dir", type=str, default="storage/results", help="Directory for output files")
    parser.add_argument("--radar-speed", type=float, default=None, help="Independent radar gun speed for comparison")
    parser.add_argument("--no-video-output", action="store_true", help="Skip rendering output MP4 video")

    args = parser.parse_args()
    pipeline = CricketSpeedPipeline(config_dir=args.config_dir)
    res = pipeline.process_delivery(
        video_path=args.video,
        intrinsics_path=args.intrinsics,
        landmarks_path=args.landmarks,
        radar_speed=args.radar_speed,
        output_dir=args.output_dir,
        generate_videos=not args.no_video_output,
    )

    print("\n" + "=" * 60)
    print("CRICKET BOWLING SPEED MEASUREMENT SUMMARY (V5)")
    print("=" * 60)
    print(f"Status:             {res.get('status')} (method: {res.get('speed_method')})")
    spd = res.get("release_speed_kmh")
    unc = res.get("uncertainty_kmh")
    unc_str = f" (+- {unc:.1f} km/h)" if unc is not None else ""
    spd_str = f"{spd:.1f} km/h" if spd is not None else "N/A"
    print(f"Speed:              {spd_str}{unc_str}")
    if res.get("rejection_reason"):
        print(f"Notes / Reasons:    {res.get('rejection_reason')}")
    print(f"JSON Report:        {res.get('json_report')}")
    print(f"Excel Report:       {res.get('excel_report')}")
    if res.get("final_video"):
        print(f"Final Video:        {res.get('final_video')}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
