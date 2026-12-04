"""
Speed Result Handler for V5 Cricket Ball-Speed Integration.

Selects the authoritative final speed from V5 output:
  1. Primary: V5's validated primary speed (speed_method = "main_v5").
  2. Secondary: Arithmetic average of accepted, measured, pre-bounce
     longitudinal_kmh records from a single consistent V5 trajectory segment
     (speed_method = "along_pitch_average") when V5's primary speed is
     unavailable or invalid.
  3. Invalid: Returns speed_kmh=None and status="invalid" with explicit reason.

No old speed-engine logic or fabricated speeds are ever used.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import v5


def _finite_positive_kmh(val: Any) -> Optional[float]:
    """Return float km/h if finite and within V5's plausible cricket ball bounds, else None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    if not (v5.MIN_PLAUSIBLE_KMH <= num <= v5.MAX_PLAUSIBLE_KMH):
        return None
    return num


@dataclass
class SpeedSelectionResult:
    """Resolved speed decision derived strictly from V5 outputs."""

    speed_kmh: Optional[float]
    main_v5_speed_kmh: Optional[float]
    along_pitch_average_kmh: Optional[float]
    speed_method: str                   # "main_v5" | "along_pitch_average" | "unavailable"
    status: str                         # "valid" | "invalid"
    app_status: str                     # "MEASURED" | "ESTIMATED" | "NOT_MEASURED"
    is_valid: bool
    sample_count: int = 0
    confidence: Optional[float] = None
    confidence_level: Optional[str] = None
    uncertainty: Optional[Dict[str, Any]] = None
    uncertainty_kmh: Optional[float] = None
    rejection_reason: Optional[str] = None
    primary_rejection_reason: Optional[str] = None
    secondary_note: Optional[str] = None
    secondary_frames: List[int] = field(default_factory=list)
    secondary_segment: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _select_single_segment(
    candidates: List[Tuple[int, float, int]]
) -> Tuple[Optional[int], List[Tuple[int, float, int]]]:
    """
    Group accepted longitudinal records by V5 trajectory segment without combining
    unrelated segments. Prefers the earliest segment with >= 2 valid records;
    otherwise selects the segment with the most valid records (earliest on ties).
    """
    if not candidates:
        return None, []
    by_seg: Dict[int, List[Tuple[int, float, int]]] = defaultdict(list)
    for item in candidates:
        by_seg[item[2]].append(item)

    multi = [seg for seg in sorted(by_seg) if len(by_seg[seg]) >= 2]
    chosen_seg = multi[0] if multi else max(sorted(by_seg), key=lambda s: len(by_seg[s]))
    return chosen_seg, by_seg[chosen_seg]


def resolve_speed_result(v5_report: Dict[str, Any]) -> SpeedSelectionResult:
    """
    Determine final ball speed from a V5 report dictionary.

    Priority:
      1. V5 primary final speed (status == "valid" and finite plausible speed_kmh).
      2. Secondary along-pitch average from accepted, measured, pre-bounce
         longitudinal_kmh frame records in a single V5 trajectory segment.
      3. Invalid / Speed unavailable (speed_kmh = None).
    """
    if not isinstance(v5_report, dict):
        return SpeedSelectionResult(
            speed_kmh=None,
            main_v5_speed_kmh=None,
            along_pitch_average_kmh=None,
            speed_method="unavailable",
            status="invalid",
            app_status="NOT_MEASURED",
            is_valid=False,
            rejection_reason="V5 report missing or invalid.",
        )

    speed_block = v5_report.get("speed") or {}
    conf_block = v5_report.get("confidence") or {}
    conf_score = conf_block.get("score")
    conf_level = conf_block.get("level")
    uncertainty = speed_block.get("uncertainty")
    uncertainty_kmh = None
    if isinstance(uncertainty, dict):
        raw_unc = uncertainty.get("total_kmh")
        if raw_unc is not None and not isinstance(raw_unc, bool):
            try:
                u_val = float(raw_unc)
                if math.isfinite(u_val):
                    uncertainty_kmh = u_val
            except (TypeError, ValueError):
                pass

    # ------------------------------------------------------------------
    # Scenario 1: Primary V5 speed is valid
    # ------------------------------------------------------------------
    primary_raw = speed_block.get("speed_kmh")
    primary_kmh = _finite_positive_kmh(primary_raw) if v5_report.get("status") == "valid" else None
    if primary_kmh is not None:
        return SpeedSelectionResult(
            speed_kmh=primary_kmh,
            main_v5_speed_kmh=primary_kmh,
            along_pitch_average_kmh=None,
            speed_method="main_v5",
            status="valid",
            app_status="MEASURED",
            is_valid=True,
            sample_count=0,
            confidence=float(conf_score) if conf_score is not None else None,
            confidence_level=conf_level,
            uncertainty=uncertainty if isinstance(uncertainty, dict) else None,
            uncertainty_kmh=uncertainty_kmh,
            rejection_reason=None,
            primary_rejection_reason=None,
        )

    primary_reason = (
        v5_report.get("rejection_reason")
        or speed_block.get("reason")
        or "V5 primary speed unavailable or failed validation"
    )

    # ------------------------------------------------------------------
    # Scenario 2: Secondary along-pitch average from valid V5 frame records
    # ------------------------------------------------------------------
    frame_speeds = v5_report.get("frame_speeds") or []
    kalman_3d = v5_report.get("kalman_3d") or []
    reconstruction_3d = v5_report.get("reconstruction_3d") or []
    kalman_2d = v5_report.get("kalman_2d") or []
    release_info = v5_report.get("release") or {}
    bounce_info = v5_report.get("bounce") or {}

    k3d_by_frame: Dict[int, Dict[str, Any]] = {
        int(r["frame"]): r for r in kalman_3d if isinstance(r, dict) and r.get("frame") is not None
    }
    recon_by_frame: Dict[int, Dict[str, Any]] = {
        int(r["frame"]): r for r in reconstruction_3d if isinstance(r, dict) and r.get("frame") is not None
    }
    k2d_by_frame: Dict[int, Dict[str, Any]] = {
        int(r["frame"]): r for r in kalman_2d if isinstance(r, dict) and r.get("frame") is not None
    }

    release_frame: Optional[int] = None
    if isinstance(release_info, dict) and release_info.get("frame") is not None:
        try:
            release_frame = int(release_info["frame"])
        except (TypeError, ValueError):
            release_frame = None

    bounce_cutoff_t: Optional[float] = None
    if isinstance(bounce_info, dict) and bounce_info.get("t") is not None:
        try:
            bt = float(bounce_info["t"])
            if math.isfinite(bt):
                bounce_cutoff_t = bt - v5.BOUNCE_GUARD_S
        except (TypeError, ValueError):
            bounce_cutoff_t = None

    candidates: List[Tuple[int, float, int]] = []
    for row in frame_speeds:
        if not isinstance(row, dict):
            continue
        if row.get("status") != "measured":
            continue

        frame_raw = row.get("frame")
        if frame_raw is None or isinstance(frame_raw, bool):
            continue
        try:
            frame_idx = int(frame_raw)
        except (TypeError, ValueError):
            continue

        if release_frame is not None and frame_idx < release_frame:
            continue

        time_raw = row.get("time_s")
        if bounce_cutoff_t is not None and time_raw is not None:
            try:
                t_val = float(time_raw)
                if math.isfinite(t_val) and t_val >= bounce_cutoff_t:
                    continue
            except (TypeError, ValueError):
                continue

        if frame_idx in k2d_by_frame:
            seg_label = k2d_by_frame[frame_idx].get("segment")
            if seg_label in ("before_release", "at_or_after_bounce"):
                continue

        if frame_idx in recon_by_frame:
            if recon_by_frame[frame_idx].get("valid") is not True:
                continue

        seg_id = 0
        if frame_idx in k3d_by_frame:
            k3d = k3d_by_frame[frame_idx]
            if k3d.get("status") != "measured":
                continue
            if "smoothed_velocity_ms" in k3d and k3d.get("smoothed_velocity_ms") is None:
                continue
            if k3d.get("track_segment") is not None:
                try:
                    seg_id = int(k3d["track_segment"])
                except (TypeError, ValueError):
                    seg_id = 0
        elif row.get("track_segment") is not None:
            try:
                seg_id = int(row["track_segment"])
            except (TypeError, ValueError):
                seg_id = 0

        # Strictly use validated longitudinal_kmh (never raw_step_kmh, which V5 marks as unfiltered diagnostic only)
        long_kmh = _finite_positive_kmh(row.get("longitudinal_kmh"))
        if long_kmh is None:
            continue

        candidates.append((frame_idx, long_kmh, seg_id))

    chosen_seg, chosen_records = _select_single_segment(candidates)
    if chosen_records:
        vals = [val for _, val, _ in chosen_records]
        avg_kmh = sum(vals) / len(vals)
        note = (
            f"Secondary calculation (along_pitch_average): averaged {len(vals)} accepted, "
            f"measured pre-bounce V5 longitudinal_kmh values (segment {chosen_seg}) because "
            f"V5 primary speed was unavailable ({primary_reason})."
        )
        return SpeedSelectionResult(
            speed_kmh=avg_kmh,
            main_v5_speed_kmh=None,
            along_pitch_average_kmh=avg_kmh,
            speed_method="along_pitch_average",
            status="valid",
            app_status="ESTIMATED",
            is_valid=True,
            sample_count=len(vals),
            confidence=float(conf_score) if conf_score is not None else None,
            confidence_level=conf_level,
            uncertainty=uncertainty if isinstance(uncertainty, dict) else None,
            uncertainty_kmh=uncertainty_kmh,
            rejection_reason=None,
            primary_rejection_reason=str(primary_reason),
            secondary_note=note,
            secondary_frames=[f for f, _, _ in chosen_records],
            secondary_segment=chosen_seg,
        )

    # ------------------------------------------------------------------
    # Scenario 3: Both primary and secondary speed unavailable
    # ------------------------------------------------------------------
    return SpeedSelectionResult(
        speed_kmh=None,
        main_v5_speed_kmh=None,
        along_pitch_average_kmh=None,
        speed_method="unavailable",
        status="invalid",
        app_status="NOT_MEASURED",
        is_valid=False,
        sample_count=0,
        confidence=0.0,
        confidence_level="none",
        uncertainty=uncertainty if isinstance(uncertainty, dict) else None,
        uncertainty_kmh=uncertainty_kmh,
        rejection_reason=(
            f"{primary_reason}; secondary along_pitch_average unavailable "
            f"(no accepted pre-bounce longitudinal_kmh measurements)"
        ),
        primary_rejection_reason=str(primary_reason),
    )
