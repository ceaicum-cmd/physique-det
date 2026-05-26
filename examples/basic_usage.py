#!/usr/bin/env python3
"""
Basic usage example — no MediaPipe required.
"""

from physique_detector import compute_physique_metrics

# Synthetic landmarks (replace with real MediaPipe world landmarks in practice)
example_landmarks = [
    [0.0, 1.62, 0.0],
    *[[0.0, 0.0, 0.0] for _ in range(10)],
    [-0.205, 1.415, 0.03],
    [0.205, 1.415, 0.03],
    *[[0.0, 0.0, 0.0] for _ in range(10)],
    [-0.165, 1.025, -0.01],
    [0.165, 1.025, -0.01],
    [-0.185, 0.505, 0.04],
    [0.185, 0.505, 0.04],
    [-0.175, 0.055, 0.02],
    [0.175, 0.055, 0.02],
    *[[0.0, 0.0, 0.0] for _ in range(2)],
    [-0.41, 1.19, 0.07],
    [0.41, 1.19, 0.07],
    [-0.49, 0.99, 0.01],
    [0.49, 0.99, 0.01],
]

print("=== Relative Only (no height provided) ===")
result = compute_physique_metrics(example_landmarks)
print(f"Mode: {result['mode']}")
print(f"Shoulder/Hip Ratio: {result['proportions']['shoulder_to_hip_ratio']}")
print(f"Symmetry Score:     {result['symmetry']['symmetry_score']}")
print(f"Posture deviation:  {result['posture']['torso_vertical_deviation_deg']}°")

print("\n=== With Real Height Anchor ===")
result2 = compute_physique_metrics(example_landmarks, known_height_cm=172.0)
print(f"Mode: {result2['mode']}")
print(f"Shoulder Width: {result2['measurements']['shoulder_width_cm']} cm")
print(f"Hip Width:      {result2['measurements']['hip_width_cm']} cm")
print(f"Leg Length:     {result2['measurements']['leg_length_cm']} cm")
print(f"Scale Factor:   {result2['scaling']['scale_factor']}")
