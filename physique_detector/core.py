"""
Physique Detector - Core Analysis Module

A lightweight, dependency-free library for extracting body measurements,
proportions, posture, and symmetry from MediaPipe Pose world landmarks.

This is a heuristic estimation system — not a replacement for 3D scanning
or professional anthropometry. All centimeter values are derived.

Intended for:
- Character consistency tools (e.g. AI image generation)
- Fitness / pose analysis prototypes
- Research and rapid prototyping

Limitations are explicitly returned in the output.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union


# ============================================================
# MediaPipe Pose Landmark Indices (33 landmarks)
# ============================================================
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


# ============================================================
# Internal Utilities
# ============================================================

def _to_xyz(lm: Union[List[float], Any]) -> List[float]:
    """Convert MediaPipe landmark object or list to [x, y, z]."""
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
    """Angle in degrees between two 3D vectors."""
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(x * x for x in v1))
    mag2 = math.sqrt(sum(x * x for x in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    cos = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos))


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator != 0 else default


# ============================================================
# Height Proxy & Scaling
# ============================================================

def estimate_height_proxy(landmarks: List) -> float:
    """
    Estimate a robust full-body height proxy from world landmarks.

    Uses a weighted combination of vertical spans for stability.
    Assumes MediaPipe world landmarks convention (Y positive upward).
    """
    if len(landmarks) <= max(LEFT_ANKLE, RIGHT_ANKLE):
        return 0.0

    nose = _to_xyz(landmarks[NOSE])
    shoulder_mid = _midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip_mid = _midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    ankle_mid = _midpoint(landmarks[LEFT_ANKLE], landmarks[RIGHT_ANKLE])

    nose_to_ankle = abs(nose[1] - ankle_mid[1])
    shoulder_to_ankle = abs(shoulder_mid[1] - ankle_mid[1])
    hip_to_ankle = abs(hip_mid[1] - ankle_mid[1])

    # Weighted combination (shoulder-to-ankle is usually most reliable)
    proxy = (
        nose_to_ankle * 0.20 +
        shoulder_to_ankle * 0.60 +
        hip_to_ankle * 0.20
    )

    # Approximate head height above nose
    proxy += 0.12

    return proxy


def compute_scale(landmarks: List, known_height_cm: float) -> Tuple[float, str]:
    """Compute linear scale factor from raw landmark units to centimeters."""
    if not known_height_cm or known_height_cm <= 0:
        return 1.0, "No known height provided"

    proxy = estimate_height_proxy(landmarks)
    if proxy < 0.05:
        return 100.0, "Extremely low height proxy — using fallback scale"

    scale = known_height_cm / proxy
    return scale, f"Scaled using known height of {known_height_cm} cm"


# ============================================================
# Posture Analysis
# ============================================================

def analyze_posture(landmarks: List) -> Dict[str, Any]:
    """
    Analyze torso orientation relative to vertical.
    Returns deviation in degrees and a simple classification.
    """
    if len(landmarks) < 25:
        return {"error": "Insufficient landmarks"}

    shoulder_mid = _midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip_mid = _midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])

    torso_vec = [
        shoulder_mid[0] - hip_mid[0],
        shoulder_mid[1] - hip_mid[1],
        shoulder_mid[2] - hip_mid[2],
    ]

    vertical = [0.0, 1.0, 0.0]
    deviation = _angle_between(torso_vec, vertical)

    l_sh_y = _to_xyz(landmarks[LEFT_SHOULDER])[1]
    r_sh_y = _to_xyz(landmarks[RIGHT_SHOULDER])[1]
    shoulder_tilt = abs(l_sh_y - r_sh_y)

    if deviation < 6:
        classification = "good"
    elif deviation < 12:
        classification = "mild_deviation"
    else:
        classification = "significant_deviation"

    return {
        "torso_vertical_deviation_deg": round(deviation, 2),
        "shoulder_height_difference": round(shoulder_tilt, 4),
        "classification": classification,
    }


# ============================================================
# Symmetry Analysis
# ============================================================

def analyze_symmetry(landmarks: List) -> Dict[str, Any]:
    """
    Compute bilateral symmetry across major body segments.
    Score is normalized and roughly scale-invariant.
    """
    if len(landmarks) < 25:
        return {"error": "Insufficient landmarks"}

    shoulder_width = _dist(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]) or 0.4

    def norm_dist(left_idx: int, right_idx: int) -> float:
        return _dist(landmarks[left_idx], landmarks[right_idx]) / shoulder_width

    pairs = [
        (LEFT_SHOULDER, RIGHT_SHOULDER, "shoulder"),
        (LEFT_HIP, RIGHT_HIP, "hip"),
        (LEFT_KNEE, RIGHT_KNEE, "knee"),
        (LEFT_ANKLE, RIGHT_ANKLE, "ankle"),
    ]

    details = {}
    total = 0.0
    count = 0

    for left_idx, right_idx, name in pairs:
        if len(landmarks) > max(left_idx, right_idx):
            d = norm_dist(left_idx, right_idx)
            details[f"{name}_asymmetry"] = round(d, 4)
            total += d
            count += 1

    avg_asym = total / max(count, 1)
    symmetry_score = round(1.0 / (1.0 + avg_asym * 3.5), 4)

    return {
        "symmetry_score": symmetry_score,
        "average_asymmetry": round(avg_asym, 4),
        "details": details,
    }


# ============================================================
# Main Public Function
# ============================================================

def compute_physique_metrics(
    landmarks: List,
    known_height_cm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive physique metrics from MediaPipe world landmarks.

    This is the primary function.

    Args:
        landmarks: List of MediaPipe Pose world landmarks (33 items).
                   Can be list of lists or list of MediaPipe Landmark objects.
        known_height_cm: Real measured standing height of the person.
                         If provided, centimeter values will be calculated.

    Returns:
        Dictionary containing:
        - mode: "anchored_cm" or "relative_only"
        - measurements (cm values only when known_height_cm is given)
        - proportions (always available ratios)
        - posture and symmetry analysis
        - confidence and explicit limitations
    """
    if not landmarks or len(landmarks) < 25:
        return {
            "error": "Insufficient landmarks provided",
            "received": len(landmarks) if landmarks else 0,
        }

    # Raw measurements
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
        left_arm = _dist(landmarks[LEFT_SHOULDER], landmarks[LEFT_WRIST])
        right_arm = _dist(landmarks[RIGHT_SHOULDER], landmarks[RIGHT_WRIST])
        raw_arm = (left_arm + right_arm) / 2.0

    height_proxy = estimate_height_proxy(landmarks)

    # Scaling
    if known_height_cm and known_height_cm > 50:
        scale, scaling_note = compute_scale(landmarks, known_height_cm)
        mode = "anchored_cm"
    else:
        scale = 1.0
        scaling_note = "No valid height anchor provided — returning relative values only"
        mode = "relative_only"

    def maybe_cm(value: float) -> Optional[float]:
        return round(value * scale, 2) if mode == "anchored_cm" else None

    # Build result
    result: Dict[str, Any] = {
        "mode": mode,
        "input": {
            "known_height_cm": known_height_cm,
            "height_proxy_raw": round(height_proxy, 4),
        },
        "scaling": {
            "scale_factor": round(scale, 4),
            "note": scaling_note,
        },
        "measurements": {
            "shoulder_width_cm": maybe_cm(raw_shoulder),
            "hip_width_cm": maybe_cm(raw_hip),
            "torso_length_cm": maybe_cm(raw_torso),
            "leg_length_cm": maybe_cm(raw_leg),
            "arm_length_cm": maybe_cm(raw_arm),
        },
        "proportions": {
            "shoulder_to_hip_ratio": round(_safe_div(raw_shoulder, raw_hip), 4),
            "leg_to_torso_ratio": round(_safe_div(raw_leg, raw_torso), 3),
            "leg_to_height_proxy": round(_safe_div(raw_leg, height_proxy), 3) if height_proxy > 0 else None,
        },
        "raw": {
            "shoulder_width": round(raw_shoulder, 4),
            "hip_width": round(raw_hip, 4),
            "height_proxy": round(height_proxy, 4),
        },
        "posture": analyze_posture(landmarks),
        "symmetry": analyze_symmetry(landmarks),
        "confidence": round(min(0.92, 0.45 + (height_proxy * 0.35)), 3),
        "limitations": [
            "This is a heuristic estimation based on 2D/3D pose landmarks, not photogrammetry or 3D scanning.",
            "Accuracy is highly dependent on pose quality, camera distance, subject stance, and clothing.",
            "Depth information in MediaPipe world landmarks is approximate.",
            "Do not use for medical, tailoring, or safety-critical applications without validation."
        ],
    }

    # Clean up None values when in relative mode
    if mode == "relative_only":
        result["measurements"] = {
            k: v for k, v in result["measurements"].items() if v is not None
        }

    return result


# Backwards-compatible aliases
def analyze_posture_3d(landmarks: List) -> Dict[str, Any]:
    return analyze_posture(landmarks)

def analyze_symmetry_3d(landmarks: List) -> Dict[str, Any]:
    return analyze_symmetry(landmarks)

def compute_anthropometrics_3d(lm: List, known_height_cm: Optional[float] = None) -> Dict[str, Any]:
    return compute_physique_metrics(lm, known_height_cm)
