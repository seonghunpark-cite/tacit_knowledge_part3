# Hemisphere surface-point KNN estimation

This version treats contact localization as a known-surface localization problem rather than unrestricted xyz regression.

## Core method

1. Uniformly sample 2000 points on the usable hemisphere surface.
2. Simulate several force levels at each point.
3. Store the normalized five-load-cell signature for every surface point.
4. For a new measurement, find the five most similar signatures with KNN.
5. Compute an inverse-distance weighted average of those surface points.
6. Project the weighted result back onto the known hemisphere surface.

The predicted point therefore cannot start inside or outside the hemisphere.

## Install

```bash
pip install -r requirements.txt
```

## 1. Generate the surface database

```bash
python generate_dataset.py
```

Output:

```text
hemisphere_surface_database.csv
```

Default settings:

```python
NUM_SURFACE_POINTS = 2000
MAX_POLAR_ANGLE_DEG = 75.0
FORCE_LEVELS_N = [20.0, 40.0, 60.0]
FORCE_DIRECTION = "vertical"
```

For a quick functional test, reduce `NUM_SURFACE_POINTS` to 300 or 500. Restore it to 2000 for the main experiment.

## 2. Build the KNN estimator

```bash
python train_estimator.py
```

Outputs:

```text
surface_knn_estimator.joblib
surface_signature_database.csv
surface_knn_validation.csv
surface_knn_validation_error.png
```

The KNN input is:

```text
F1/Ftotal, F2/Ftotal, F3/Ftotal, F4/Ftotal, F5/Ftotal, Ftotal
```

The five nearest surface signatures are inverse-distance weighted. The weighted xyz coordinate is projected onto the known surface radius.

## 3. Replay a random path

```bash
python replay_path.py
```

The contact point moves along random great-circle segments on the hemisphere.

Output:

```text
replay_path_predictions.csv
```

## 4. Plot results

```bash
python plot_replay.py
```

Outputs:

```text
actual_vs_predicted_3d.png
position_error_vs_time.png
position_error_histogram.png
position_error_summary.csv
```

The plot intentionally does not draw the hemisphere surface. Only the actual path, predicted path, and selected error lines are shown.

## Important

With vertical pressing, the five vertical reactions contain planar contact-location information. With ideal surface-normal pressing on a rigid hemisphere, many force lines pass through the sphere center, so different surface locations may have nearly identical signatures. KNN cannot recover information that is physically absent from the sensors.

For a future arbitrary mold, replace the Fibonacci hemisphere points with sampled STL surface points. The KNN database and weighted-neighbor workflow can remain the same, but the final projection must use the nearest point on the STL surface rather than a fixed sphere radius.


## Fixed version notes

- Signed baseline-subtracted forces are preserved. Negative delta values are physically meaningful unloading reactions.
- Force levels are stored as separate KNN signatures instead of being averaged into one 40 N signature.
- Dataset settling and hold durations are longer.
- Replay uses a 50-sample moving average and slower path motion to reduce dynamic mismatch.
