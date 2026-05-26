"""
Physique Detector

Lightweight library for estimating body measurements, proportions,
posture, and symmetry from MediaPipe Pose world landmarks.

Installation:
    pip install -e .

Basic usage:
    from physique_detector import compute_physique_metrics

    metrics = compute_physique_metrics(landmarks, known_height_cm=172.0)
"""

from .core import (
    compute_physique_metrics,
    analyze_posture,
    analyze_symmetry,
    estimate_height_proxy,
    analyze_posture_3d,      # legacy alias
    analyze_symmetry_3d,     # legacy alias
    compute_anthropometrics_3d,  # legacy alias
)

__version__ = "0.2.0"
__all__ = [
    "compute_physique_metrics",
    "analyze_posture",
    "analyze_symmetry",
    "estimate_height_proxy",
    "analyze_posture_3d",
    "analyze_symmetry_3d",
    "compute_anthropometrics_3d",
]