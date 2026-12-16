"""First-bounce decisions for a user-selected, calibrated tracking clip.

Detector turns are candidates. Only a saved human correction is a reviewed
contact; automatic outcomes remain provisional even when geometry is clear.
"""
from __future__ import annotations

import math

import numpy as np

from .bounce import BounceEvent, classify_contact
from .midline import MiddleLineCalibration


def _review(reason: str, event=None) -> dict:
    return {"outcome": "REVIEW", "outcome_label": "REVIEW NEEDED", "status": "unresolved",
            "reason": reason, "bounce": event, "rule": "underarm_turf_first_bounce"}


def _observed_ball(rows, event):
    """Find the measured box nearest contact on this candidate's path."""
    identity = event.get("track_id")
    nearby = []
    for row in rows:
        if abs(row["frame"] - event["frame"]) > 2:
            continue
        for item in row.get("observations", []):
            if identity is not None and item.get("path_id", item.get("id")) != identity:
                continue
            if identity is None and item.get("id") != row.get("primary_id"):
                continue
            nearby.append((abs(row["frame"] - event["frame"]), item))
    return min(nearby, key=lambda pair: pair[0])[1] if nearby else None


def _delivery_evidence(cal: MiddleLineCalibration, event: dict, rows: list[dict]) -> bool:
    """Require a measured bowler-side departure before an automatic umpire call.

    A later return throw can have a perfectly convincing bounce. Its contact
    geometry alone does not make it a delivery.
    """
    if cal.release_point is None or cal.batsman_point is None or event.get("track_id") is None:
        return False
    release = np.asarray(cal.release_point, dtype=float)
    toward = np.asarray(cal.batsman_point, dtype=float) - release
    length = float(np.linalg.norm(toward))
    if length < 20:
        return False
    axis = toward / length
    bowler_corners = [np.asarray(corner, dtype=float) for corner in cal.pitch
                      if cal.side_of(corner) == "bowler"]
    end_width = (float(np.linalg.norm(bowler_corners[0] - bowler_corners[1]))
                 if len(bowler_corners) == 2 else 0.0)
    # A fast or small ball may first become measurable after leaving the hand,
    # while still airborne above the bowler end. Keep this broad enough for
    # that start, then require sustained progress toward the batter below.
    release_radius = max(35.0, 1.25 * end_width, .40 * length)
    positions = []
    for row in rows:
        if row["frame"] > event["frame"]:
            break
        for item in row.get("observations", []):
            if item.get("path_id", item.get("id")) != event["track_id"]:
                continue
            box = item["box"]
            positions.append((row["frame"], np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])))
    if len(positions) < 4:
        return False
    early = positions[:min(4, len(positions))]
    departures = [p for _, p in early if np.linalg.norm(p-release) <= release_radius
                  and cal.side_of(p) == "bowler"]
    if not departures:
        return False
    start = departures[0]
    progress = [float((p-start) @ axis) for _, p in positions]
    return (max(progress) >= max(12.0, .06 * length)
            and progress[-1] >= max(8.0, .04 * length))


def decide_clip_bounce(calibration: dict | None, events: list[dict], rows: list[dict],
                       fps: float, width: int, height: int,
                       selected_event_id: str | None = None,
                       play_type_override: str | None = None) -> dict:
    """Classify one selected delivery while retaining timing and location limits."""
    if not calibration or not calibration.get("verified") or not calibration.get("pitch"):
        return _review("This run has no verified pitch calibration. Save the middle line and sidelines, then analyze the clip again.")
    if calibration.get("image_size") != [width, height]:
        return _review("The calibration image size does not match this recording.")
    if selected_event_id is not None and any(
            item.get("id") == selected_event_id and item.get("status") == "rejected" for item in events):
        return _review("This contact was rejected as a false bounce. It cannot support a no-ball or fair-delivery call.")
    events = [item for item in events if item.get("status") != "rejected"]
    if not events:
        return _review("No first bounce candidate was found. Inspect the video frame by frame.")
    if selected_event_id is not None:
        event = next((item for item in events if item.get("id") == selected_event_id), None)
        if event is None:
            return _review("The selected bounce is no longer in this tracking result. Select another contact.")
        event = dict(event)
        if play_type_override is not None:
            event["play_type"] = play_type_override
    else:
        selected = [item for item in events if item.get("status") == "reviewed"]
        if len(selected) > 1 or (not selected and len(events) != 1):
            return _review("Several contact candidates were found. Select the first real bounce in Bounce review.")
        event = selected[0] if selected else events[0]
    if event.get("play_type") == "fielding":
        decision = _review("This contact was marked as a fielding throw. It is not a delivery, so no no-ball or fair call applies.", event)
        decision.update(outcome_label="FIELDING PLAY", status="excluded")
        return decision
    if event.get("play_type") != "delivery" and not _delivery_evidence(
            MiddleLineCalibration.from_dict(calibration), event, rows):
        return _review("A bowler release and flight toward the batter were not confirmed on this ball path. A fielder throw cannot be judged as a delivery; review the source frames.", event)
    reviewed = event.get("status") == "reviewed"
    interval = event.get("frame_interval") or [event["frame"], event["frame"]]
    if not reviewed and (interval[1] - interval[0] > 2 or event.get("score", 0) < .55):
        return _review("Bounce timing or trajectory is too uncertain. Review the exact source frames.", event)
    point = event.get("point")
    if not isinstance(point, list) or len(point) != 2 or not np.isfinite(point).all():
        return _review("The contact point could not be located in the source frame.", event)
    measured = _observed_ball(rows, event)
    diameter = max(measured["box"][2]-measured["box"][0],
                   measured["box"][3]-measured["box"][1]) if measured else 6.0
    fit_spread = float(event.get("fit_uncertainty_px") or 0)
    if not math.isfinite(fit_spread) or fit_spread < 0:
        return _review("The bounce fit has invalid uncertainty.", event)
    # The ball's visible extent and a manual-click floor prevent pixel-perfect
    # claims. An automatic turn also carries half a frame of timing ambiguity.
    uncertainty = max(3.0, diameter * .5, fit_spread)
    if not reviewed:
        uncertainty = max(uncertainty, float(event.get("contact_uncertainty_px") or 0))
    contact = BounceEvent(frame=event["frame"], time_s=event["frame"]/fps,
                          point=np.asarray(point, dtype=float), radius_px=diameter*.5,
                          uncertainty_px=uncertainty, score=float(event.get("score") or 0),
                          method=event.get("method", "manual-review"),
                          evidence_type="reviewed_contact" if reviewed else "candidate_contact")
    decision = classify_contact(MiddleLineCalibration.from_dict(calibration), contact).to_dict()
    decision.update(status="reviewed" if reviewed else "provisional",
                    event_id=event["id"], source_frame=event["frame"],
                    contact_uncertainty_px=round(uncertainty, 1),
                    rule="underarm_turf_first_bounce")
    if decision["outcome"] == "REVIEW":
        decision["status"] = "unresolved"
    else:
        # This is a geometric clearance score, not a calibrated model
        # probability. A point barely outside its uncertainty band scores low.
        if decision.get("decision_boundary") == "pitch":
            clearance = abs(float(decision["pitch_boundary_signed_px"]))
            boundary_uncertainty = float(decision["pitch_uncertainty_px"])
        else:
            clearance = float(decision["distance_px"])
            boundary_uncertainty = float(decision["uncertainty_px"])
        clearance_fraction = max(0.0, 1.0 - boundary_uncertainty / max(clearance, 1e-6))
        decision["confidence_score"] = round(50.0 + 50.0 * clearance_fraction, 1)
        decision["confidence_basis"] = "geometric_clearance_not_model_probability"
    return decision
