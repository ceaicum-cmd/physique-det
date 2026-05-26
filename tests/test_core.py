"""
Basic tests for Physique Detector core functionality.
Run with: pytest
"""

import pytest
from physique_detector import compute_physique_metrics, estimate_height_proxy


# Synthetic but plausible world-landmark-like data (Y up)
def make_example_landmarks():
    return [
        [0.0, 1.62, 0.0],                    # 0  Nose
        *[[0.0, 0.0, 0.0] for _ in range(10)],
        [-0.205, 1.415, 0.03],               # 11 Left Shoulder
        [0.205, 1.415, 0.03],                # 12 Right Shoulder
        *[[0.0, 0.0, 0.0] for _ in range(10)],
        [-0.165, 1.025, -0.01],              # 23 Left Hip
        [0.165, 1.025, -0.01],               # 24 Right Hip
        [-0.185, 0.505, 0.04],               # 25 Left Knee
        [0.185, 0.505, 0.04],                # 26 Right Knee
        [-0.175, 0.055, 0.02],               # 27 Left Ankle
        [0.175, 0.055, 0.02],                # 28 Right Ankle
        *[[0.0, 0.0, 0.0] for _ in range(2)],
        [-0.41, 1.19, 0.07],                 # 13 Left Elbow
        [0.41, 1.19, 0.07],                  # 14 Right Elbow
        [-0.49, 0.99, 0.01],                 # 15 Left Wrist
        [0.49, 0.99, 0.01],                  # 16 Right Wrist
    ]


def test_basic_call_no_height():
    lm = make_example_landmarks()
    result = compute_physique_metrics(lm)

    assert result["mode"] == "relative_only"
    assert "shoulder_to_hip_ratio" in result["proportions"]
    assert result["measurements"] == {} or all(v is None for v in result["measurements"].values())
    assert "limitations" in result
    assert len(result["limitations"]) > 0


def test_with_height_anchor():
    lm = make_example_landmarks()
    result = compute_physique_metrics(lm, known_height_cm=171.0)

    assert result["mode"] == "anchored_cm"
    assert result["measurements"]["shoulder_width_cm"] is not None
    assert result["measurements"]["shoulder_width_cm"] > 30
    assert result["measurements"]["shoulder_width_cm"] < 55
    assert result["scaling"]["scale_factor"] > 80


def test_height_proxy_reasonable():
    lm = make_example_landmarks()
    proxy = estimate_height_proxy(lm)
    assert 1.4 < proxy < 2.0


def test_posture_and_symmetry_present():
    lm = make_example_landmarks()
    result = compute_physique_metrics(lm, known_height_cm=170)

    assert "posture" in result
    assert "symmetry" in result
    assert "torso_vertical_deviation_deg" in result["posture"]
    assert "symmetry_score" in result["symmetry"]


def test_insufficient_landmarks():
    result = compute_physique_metrics([[0, 0, 0]] * 10)
    assert "error" in result
