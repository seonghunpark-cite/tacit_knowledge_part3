from pathlib import Path
import csv
import math
import time

import joblib
import mujoco
import mujoco.viewer
import numpy as np

from simulation_common import (
    RADIUS,
    apply_force,
    force_vector,
    load_model,
    make_features,
    object_id,
    sensor_values,
    set_site_local_position
)

MODEL_FILE = Path(__file__).with_name("surface_knn_estimator.joblib")
OUTPUT_PATH = Path(__file__).with_name("replay_path_predictions.csv")
TARGET_FORCE_N = 50.0
SETTLE_TIME_S = 2.0
SEGMENT_TIME_S = 1.0
NUM_SEGMENTS = 5
FORCE_RAMP_TIME_S = 0.5
PRELOAD_SETTLE_TIME_S = 1.5
MIN_VALID_FORCE_N = 10.0
MAX_POLAR_ANGLE_DEG = 75.0
RANDOM_SEED = None
RUN_WITH_VIEWER = True
REALTIME = False
DISTANCE_EPSILON = 1e-8


def random_surface_direction(rng):
    max_theta = math.radians(MAX_POLAR_ANGLE_DEG)
    cos_theta = rng.uniform(math.cos(max_theta), 1.0)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    phi = rng.uniform(0.0, 2.0 * math.pi)
    return np.array([
        sin_theta * math.cos(phi),
        sin_theta * math.sin(phi),
        cos_theta
    ])


def slerp(start, end, ratio):
    dot = float(np.clip(np.dot(start, end), -1.0, 1.0))
    angle = math.acos(dot)
    if angle < 1e-8:
        return start.copy()
    sin_angle = math.sin(angle)
    direction = (
        math.sin((1.0 - ratio) * angle) / sin_angle * start
        + math.sin(ratio * angle) / sin_angle * end
    )
    return direction / np.linalg.norm(direction)


def create_random_path(rng):
    points = [random_surface_direction(rng)]
    for _ in range(NUM_SEGMENTS):
        next_point = random_surface_direction(rng)
        while np.dot(points[-1], next_point) > 0.98:
            next_point = random_surface_direction(rng)
        points.append(next_point)
    return points


def path_point(path_directions, elapsed):
    segment_index = min(int(elapsed / SEGMENT_TIME_S), NUM_SEGMENTS - 1)
    segment_elapsed = elapsed - segment_index * SEGMENT_TIME_S
    ratio = np.clip(segment_elapsed / SEGMENT_TIME_S, 0.0, 1.0)
    direction = slerp(path_directions[segment_index], path_directions[segment_index + 1], ratio)
    return RADIUS * direction, direction, segment_index, ratio


def preload_force_ratio(preload_elapsed):
    if preload_elapsed <= 0.0:
        return 0.0
    return min(preload_elapsed / FORCE_RAMP_TIME_S, 1.0)


def predict_surface_point(features, estimator):
    scaled = (features - estimator["feature_mean"]) / estimator["feature_std"]
    k = estimator["k_neighbors"]
    distances, indices = estimator["neighbor_model"].kneighbors(scaled.reshape(1, -1), n_neighbors=k)
    distances = distances[0]
    indices = indices[0]
    weights = 1.0 / np.maximum(distances, DISTANCE_EPSILON)
    weights /= np.sum(weights)

    points = estimator["database_points_mm"][indices]
    predicted = np.sum(points * weights[:, None], axis=0)
    norm = np.linalg.norm(predicted)
    if norm > DISTANCE_EPSILON:
        predicted *= estimator["radius_mm"] / norm

    point_ids = estimator["database_point_ids"][indices]
    return predicted, point_ids, distances, weights


def main():
    estimator = joblib.load(MODEL_FILE)
    force_direction = estimator["force_direction"]
    model, data = load_model()
    rng = np.random.default_rng(RANDOM_SEED)
    path_directions = create_random_path(rng)
    total_path_time = NUM_SEGMENTS * SEGMENT_TIME_S
    preload_time = FORCE_RAMP_TIME_S + PRELOAD_SETTLE_TIME_S
    total_simulation_time = SETTLE_TIME_S + preload_time + total_path_time

    body_id = object_id(model, mujoco.mjtObj.mjOBJ_BODY, "table_body")
    center_site_id = object_id(model, mujoco.mjtObj.mjOBJ_SITE, "sphere_center")
    baseline_samples = []
    baseline = np.zeros(5)
    delta_buffer = []
    viewer = mujoco.viewer.launch_passive(model, data) if RUN_WITH_VIEWER else None

    headers = [
        "time_s",
        "segment_index",
        "segment_ratio",
        "actual_x_mm",
        "actual_y_mm",
        "actual_z_mm",
        "predicted_x_mm",
        "predicted_y_mm",
        "predicted_z_mm",
        "position_error_mm",
        "prediction_valid",
        "nearest_point_id",
        "nearest_feature_distance",
        *[f"delta_F{i}_N" for i in range(1, 6)],
        "delta_total_N"
    ]

    try:
        with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()

            while data.time < total_simulation_time:
                step_start = time.perf_counter()
                preload_elapsed = data.time - SETTLE_TIME_S
                path_elapsed = preload_elapsed - preload_time
                data.qfrc_applied[:] = 0.0

                if preload_elapsed < 0.0:
                    mujoco.mj_step(model, data)
                    if data.time > SETTLE_TIME_S - 0.5:
                        baseline_samples.append(sensor_values(model, data))
                    if baseline_samples:
                        baseline = np.mean(baseline_samples, axis=0)
                else:
                    if path_elapsed < 0.0:
                        point_local = RADIUS * path_directions[0]
                        normal = path_directions[0]
                        segment_index = 0
                        segment_ratio = 0.0
                        magnitude = TARGET_FORCE_N * preload_force_ratio(preload_elapsed)
                    else:
                        point_local, normal, segment_index, segment_ratio = path_point(path_directions, path_elapsed)
                        magnitude = TARGET_FORCE_N

                    force = force_vector(normal, magnitude, force_direction)
                    set_site_local_position(model, "force_point", point_local)
                    mujoco.mj_forward(model, data)
                    center_world = data.site_xpos[center_site_id].copy()
                    apply_force(model, data, body_id, center_world + point_local, force)
                    mujoco.mj_step(model, data)

                    delta = sensor_values(model, data) - baseline
                    delta_buffer.append(delta.copy())
                    if len(delta_buffer) > 50:
                        delta_buffer.pop(0)
                    filtered_delta = np.mean(delta_buffer, axis=0)

                    if path_elapsed >= 0.0:
                        actual_mm = point_local * 1000.0
                        delta_total = float(np.sum(filtered_delta))
                        prediction_valid = delta_total >= MIN_VALID_FORCE_N
                        predicted_mm = np.full(3, np.nan)
                        error = np.nan
                        nearest_point_id = -1
                        nearest_feature_distance = np.nan

                        if prediction_valid:
                            features = make_features(filtered_delta)
                            if features is not None:
                                predicted_mm, point_ids, distances, _ = predict_surface_point(features, estimator)
                                set_site_local_position(model, "predicted_point", predicted_mm / 1000.0)
                                error = np.linalg.norm(predicted_mm - actual_mm)
                                nearest_point_id = int(point_ids[0])
                                nearest_feature_distance = distances[0]
                            else:
                                prediction_valid = False

                        writer.writerow({
                            "time_s": path_elapsed,
                            "segment_index": segment_index,
                            "segment_ratio": segment_ratio,
                            "actual_x_mm": actual_mm[0],
                            "actual_y_mm": actual_mm[1],
                            "actual_z_mm": actual_mm[2],
                            "predicted_x_mm": predicted_mm[0],
                            "predicted_y_mm": predicted_mm[1],
                            "predicted_z_mm": predicted_mm[2],
                            "position_error_mm": error,
                            "prediction_valid": int(prediction_valid),
                            "nearest_point_id": nearest_point_id,
                            "nearest_feature_distance": nearest_feature_distance,
                            **{f"delta_F{i + 1}_N": filtered_delta[i] for i in range(5)},
                            "delta_total_N": delta_total
                        })

                if viewer is not None:
                    viewer.sync()
                    if not viewer.is_running():
                        break

                if REALTIME:
                    elapsed = time.perf_counter() - step_start
                    remaining = model.opt.timestep - elapsed
                    if remaining > 0.0:
                        time.sleep(remaining)
    finally:
        if viewer is not None:
            viewer.close()

    print(f"Saved: {OUTPUT_PATH}")
    print(f"K neighbors: {estimator['k_neighbors']}")
    print(f"Minimum valid force: {MIN_VALID_FORCE_N:.1f} N")
    print("Orange: actual contact point")
    print("Green: KNN surface prediction")


if __name__ == "__main__":
    main()
