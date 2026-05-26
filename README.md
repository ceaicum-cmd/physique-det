# Physique Detector

Estimate body measurements, proportions, posture, and symmetry from **MediaPipe Pose world landmarks**.

- Zero required dependencies (pure Python stdlib)
- Designed for character consistency tools, prototyping, and computer vision pipelines
- Explicitly returns limitations and confidence information
- Supports both real centimeter scaling (when you provide height) and relative-only mode

> **Important**: This is a **heuristic estimation** library, not photogrammetry or 3D scanning. All centimeter values are derived approximations.

---

## Installation

```bash
# From source (recommended while early)
git clone https://github.com/physique-det/physique-det
cd physique-detector
pip install -e .

# Or just copy the single-file version (see below)
```

Optional (for real MediaPipe usage):

```bash
pip install -e "[mediapipe]"
```

---

## Quick Start

```python
from physique_detector import compute_physique_metrics

# landmarks = list of 33 MediaPipe world landmarks (from PoseLandmarker)
metrics = compute_physique_metrics(landmarks, known_height_cm=172.0)

print(metrics["measurements"])
print(metrics["proportions"])
print(metrics["posture"])
print(metrics["limitations"])
```

---

## Core Function

```python
compute_physique_metrics(landmarks, known_height_cm=None)
```

**Parameters**
- `landmarks`: List of 33 MediaPipe Pose world landmarks (accepts both raw lists and MediaPipe `Landmark` objects)
- `known_height_cm`: Real measured standing height of the subject (strongly recommended for cm values)

**Returns** a dictionary with:
- `mode`: `"anchored_cm"` or `"relative_only"`
- `measurements`: shoulder/hip/torso/leg/arm in cm (only when height anchor is provided)
- `proportions`: useful ratios (always available)
- `posture`, `symmetry`
- `confidence`
- `limitations` (always included — read them)

---

## Realistic Usage with MediaPipe

```python
import mediapipe as mp
from physique_detector import compute_physique_metrics

mp_pose = mp.solutions.pose

with mp_pose.Pose(static_image_mode=True, model_complexity=2) as pose:
    results = pose.process(image)
    if results.pose_world_landmarks:
        landmarks = results.pose_world_landmarks.landmark
        metrics = compute_physique_metrics(landmarks, known_height_cm=168.5)
```

See `examples/mediapipe_realtime.py` for a more complete camera example.

---

## Two Operating Modes

| Mode              | When you provide `known_height_cm` | Output                              |
|-------------------|------------------------------------|-------------------------------------|
| `anchored_cm`     | Yes                                | Real cm estimates + higher confidence |
| `relative_only`   | No                                 | Ratios + raw values only (no fake cm) |

This design respects the principle that you should not invent absolute measurements without a real anchor.

---

## What It Measures

- Shoulder width, hip width
- Torso length, leg length, arm length
- Shoulder-to-hip ratio, leg-to-torso ratio
- Torso vertical deviation (posture)
- Bilateral symmetry score
- Multiple raw values for further processing

---

## Limitations (Read This)

The output always includes a `limitations` list. Key points:

- MediaPipe world landmarks have significant depth ambiguity
- Results are very sensitive to pose quality and camera angle
- The height proxy is a heuristic
- Not suitable for medical, tailoring, or high-precision use cases
- Best used as one signal among others (especially when combined with good reference photos)

---

## Single-File Version

If you don't want to install anything, there is a self-contained single-file version:

```bash
# Download the single-file version (if you prefer not to use the package)
curl -O https://raw.githubusercontent.com/physique-det/physique-det/main/physique_detector_single.py
```

It contains the same core logic with no external dependencies.

---

## Development

```bash
pip install -e ".[dev]"
ruff check .
```

---

## License

MIT

## Contributing

Contributions that improve the height proxy, add better validation, or provide real-world evaluation data are very welcome.
