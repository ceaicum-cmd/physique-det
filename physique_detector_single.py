#!/usr/bin/env python3
"""
Physique Detector - Single File Version (Zero Dependencies)

Copy this file anywhere. No installation required.

Usage:
    from physique_detector_single import compute_physique_metrics

    metrics = compute_physique_metrics(landmarks, known_height_cm=172.0)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Union


# MediaPipe Pose landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_WRIST = 15
RIGHT_WRIST = 16


def _to_xyz(lm: Union[List[float], Any]) -> List[float]:
    if hasattr(lm, "x"):
        return [float(lm.x), float(lm.y), float(lm.z)]
    if isinstance(lm, (list, tuple)):
        return [float(lm[0]), float(lm[1]), float(lm[2])]
    return [0.0, 0.0, 0.0]


def _dist(a: Union[List[float], Any], b: Union[List[float], Any]) -> float:
    ax, ay, az = _to_xyz(a)
    bx, by, bz = _to_xyz(b)
    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)


def _midpoint(a: Union[List[float], Any], b: Union[List[float], Any]) -> List[float]:
    ax, ay, az = _to_xyz(a)
    bx, by, bz = _to_xyz(b)
    return [(ax + bx) / 2, (ay + by) / 2, (az + bz) / 2]


def _angle_between(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(x * x for x in v1))
    mag2 = math.sqrt(sum(x * x for x in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    cos = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos))


def estimate_height_proxy(landmarks: List) -> float:
    if len(landmarks) <= RIGHT_ANKLE:
        return 0.0
    nose = _to_xyz(landmarks[NOSE])
    shoulder_mid = _midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip_mid = _midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    ankle_mid = _midpoint(landmarks[LEFT_ANKLE], landmarks[RIGHT_ANKLE])
    proxy = (
        abs(nose[1] - ankle_mid[1]) * 0.20 +
        abs(shoulder_mid[1] - ankle_mid[1]) * 0.60 +
        abs(hip_mid[1] - ankle_mid[1]) * 0.20
    ) + 0.12
    return proxy


def analyze_posture(landmarks: List) -> Dict[str, Any]:
    if len(landmarks) < 25:
        return {"error": "Insufficient landmarks"}
    shoulder_mid = _midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip_mid = _midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    torso_vec = [shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1], shoulder_mid[2] - hip_mid[2]]
    deviation = _angle_between(torso_vec, [0.0, 1.0, 0.0])
    l_sh_y = _to_xyz(landmarks[LEFT_SHOULDER])[1]
    r_sh_y = _to_xyz(landmarks[RIGHT_SHOULDER])[1]
    cls = "good" if deviation < 6 else ("mild_deviation" if deviation < 12 else "significant_deviation")
    return {
        "torso_vertical_deviation_deg": round(deviation, 2),
        "shoulder_height_difference": round(abs(l_sh_y - r_sh_y), 4),
        "classification": cls,
    }


def analyze_symmetry(landmarks: List) -> Dict[str, Any]:
    if len(landmarks) < 25:
        return {"error": "Insufficient landmarks"}
    shoulder_width = _dist(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]) or 0.4
    def norm_dist(li: int, ri: int) -> float:
        return _dist(landmarks[li], landmarks[ri]) / shoulder_width
    pairs = [
        (LEFT_SHOULDER, RIGHT_SHOULDER, "shoulder"),
        (LEFT_HIP, RIGHT_HIP, "hip"),
        (LEFT_KNEE, RIGHT_KNEE, "knee"),
        (LEFT_ANKLE, RIGHT_ANKLE, "ankle"),
    ]
    details, total, count = {}, 0.0, 0
    for li, ri, name in pairs:
        if len(landmarks) > max(li, ri):
            d = norm_dist(li, ri)
            details[f"{name}_asymmetry"] = round(d, 4)
            total += d
            count += 1
    avg = total / max(count, 1)
    return {
        "symmetry_score": round(1.0 / (1.0 + avg * 3.5), 4),
        "average_asymmetry": round(avg, 4),
        "details": details,
    }


def compute_physique_metrics(
    landmarks: List,
    known_height_cm: Optional[float] = None,
) -> Dict[str, Any]:
    """Main function. See full docs in the physique-detector package."""
    if not landmarks or len(landmarks) < 25:
        return {"error": "Insufficient landmarks", "received": len(landmarks) if landmarks else 0}

    raw_shoulder = _dist(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    raw_hip = _dist(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    raw_torso = abs(
        _midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])[1] -
        _midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])[1]
    )
    left_leg = _dist(landmarks[LEFT_HIP], landmarks[LEFT_ANKLE]) if len(landmarks) > LEFT_ANKLE else 0.0
    right_leg = _dist(landmarks[RIGHT_HIP], landmarks[RIGHT_ANKLE]) if len(landmarks) > RIGHT_ANKLE else 0.0
    raw_leg = (left_leg + right_leg) / 2.0
    raw_arm = 0.0
    if len(landmarks) > max(LEFT_WRIST, RIGHT_WRIST):
        raw_arm = (_dist(landmarks[LEFT_SHOULDER], landmarks[LEFT_WRIST]) +
                   _dist(landmarks[RIGHT_SHOULDER], landmarks[RIGHT_WRIST])) / 2.0

    height_proxy = estimate_height_proxy(landmarks)

    if known_height_cm and known_height_cm > 50:
        scale = known_height_cm / height_proxy if height_proxy > 0.05 else 100.0
        mode, note = "anchored_cm", f"Scaled using known height {known_height_cm} cm"
    else:
        scale, mode, note = 1.0, "relative_only", "No height anchor — relative values only"

    def maybe_cm(v: float) -> Optional[float]:
        return round(v * scale, 2) if mode == "anchored_cm" else None

    result = {
        "mode": mode,
        "input": {"known_height_cm": known_height_cm, "height_proxy_raw": round(height_proxy, 4)},
        "scaling": {"scale_factor": round(scale, 4), "note": note},
        "measurements": {
            "shoulder_width_cm": maybe_cm(raw_shoulder),
            "hip_width_cm": maybe_cm(raw_hip),
            "torso_length_cm": maybe_cm(raw_torso),
            "leg_length_cm": maybe_cm(raw_leg),
            "arm_length_cm": maybe_cm(raw_arm),
        },
        "proportions": {
            "shoulder_to_hip_ratio": round(raw_shoulder / raw_hip, 4) if raw_hip > 0 else 0,
            "leg_to_torso_ratio": round(raw_leg / raw_torso, 3) if raw_torso > 0 else 0,
        },
        "raw": {"shoulder_width": round(raw_shoulder, 4), "hip_width": round(raw_hip, 4), "height_proxy": round(height_proxy, 4)},
        "posture": analyze_posture(landmarks),
        "symmetry": analyze_symmetry(landmarks),
        "confidence": round(min(0.92, 0.45 + height_proxy * 0.35), 3),
        "limitations": [
            "Heuristic estimation only — not photogrammetry.",
            "Sensitive to pose quality and camera angle.",
            "Not for medical or high-precision use.",
        ],
    }
    if mode == "relative_only":
        result["measurements"] = {k: v for k, v in result["measurements"].items() if v is not None}
    return result


analyze_posture_3d = analyze_posture
analyze_symmetry_3d = analyze_symmetry


if __name__ == "__main__":
    print("Physique Detector Standalone - Run the package version for full examples.")
