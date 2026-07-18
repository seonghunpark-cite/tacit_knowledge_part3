from pathlib import Path
import csv

import mujoco
import numpy as np

from simulation_common import (
    RADIUS,
    apply_force,
    force_vector,
    load_model,
    object_id,
    sensor_values,
    set_site_local_position
)

OUTPUT_PATH = Path(__file__).with_name("hemisphere_surface_database.csv")
FORCE_DIRECTION = "vertical"
NUM_SURFACE_POINTS = 2000
MAX_POLAR_ANGLE_DEG = 75.0
FORCE_LEVELS_N = [20.0, 40.0, 60.0]
REPEATS = 1
SETTLE_TIME_S = 1.0
BASELINE_AVERAGE_S = 0.25
RAMP_TIME_S = 0.30
HOLD_TIME_S = 0.60
SENSOR_NOISE_STD_N = 0.03
RANDOM_SEED = None


def fibonacci_hemisphere_points(count, max_polar_angle_deg):
    if count < 2:
        raise ValueError("count must be at least 2.")

    max_theta = np.deg2rad(max_polar_angle_deg)
    min_z = np.cos(max_theta)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    indices = np.arange(count, dtype=float)
    z = 1.0 - (1.0 - min_z) * (indices + 0.5) / count
    phi = indices * golden_angle
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))

    directions = np.column_stack([
        radial * np.cos(phi),
        radial * np.sin(phi),
        z
    ])
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def simulate_sample(model, data, point_local, normal, target_force, body_id, center_site_id, rng):
    mujoco.mj_resetData(model, data)
    baseline_samples = []

    while data.time < SETTLE_TIME_S:
        data.qfrc_applied[:] = 0.0
        mujoco.mj_step(model, data)
        if data.time >= SETTLE_TIME_S - BASELINE_AVERAGE_S:
            baseline_samples.append(sensor_values(model, data))

    baseline = np.mean(baseline_samples, axis=0)
    set_site_local_position(model, "force_point", point_local)
    mujoco.mj_forward(model, data)

    start_time = data.time
    measured_samples = []
    command_force = np.zeros(3)

    while data.time < start_time + RAMP_TIME_S + HOLD_TIME_S:
        elapsed = data.time - start_time
        ratio = min(1.0, elapsed / RAMP_TIME_S)
        command_force = force_vector(normal, target_force * ratio, FORCE_DIRECTION)
        center_world = data.site_xpos[center_site_id].copy()
        apply_force(model, data, body_id, center_world + point_local, command_force)
        mujoco.mj_step(model, data)

        if elapsed >= RAMP_TIME_S + HOLD_TIME_S * 0.45:
            measured_samples.append(sensor_values(model, data))

    measured = np.mean(measured_samples, axis=0)
    delta = measured - baseline
    delta += rng.normal(0.0, SENSOR_NOISE_STD_N, size=5)
    return baseline, measured, delta, command_force


def main():
    model, data = load_model()
    body_id = object_id(model, mujoco.mjtObj.mjOBJ_BODY, "table_body")
    center_site_id = object_id(model, mujoco.mjtObj.mjOBJ_SITE, "sphere_center")
    rng = np.random.default_rng(RANDOM_SEED)
    directions = fibonacci_hemisphere_points(NUM_SURFACE_POINTS, MAX_POLAR_ANGLE_DEG)

    fieldnames = [
        "point_id",
        "force_direction",
        "true_x_mm",
        "true_y_mm",
        "true_z_mm",
        "normal_x",
        "normal_y",
        "normal_z",
        "target_force_N",
        "repeat",
        *[f"baseline_F{i}_N" for i in range(1, 6)],
        *[f"measured_F{i}_N" for i in range(1, 6)],
        *[f"delta_F{i}_N" for i in range(1, 6)],
        "delta_total_N"
    ]

    total_samples = NUM_SURFACE_POINTS * len(FORCE_LEVELS_N) * REPEATS
    sample_index = 0

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for point_id, normal in enumerate(directions):
            point_local = RADIUS * normal

            for force in FORCE_LEVELS_N:
                for repeat in range(REPEATS):
                    baseline, measured, delta, _ = simulate_sample(
                        model,
                        data,
                        point_local,
                        normal,
                        force,
                        body_id,
                        center_site_id,
                        rng
                    )

                    row = {
                        "point_id": point_id,
                        "force_direction": FORCE_DIRECTION,
                        "true_x_mm": point_local[0] * 1000.0,
                        "true_y_mm": point_local[1] * 1000.0,
                        "true_z_mm": point_local[2] * 1000.0,
                        "normal_x": normal[0],
                        "normal_y": normal[1],
                        "normal_z": normal[2],
                        "target_force_N": force,
                        "repeat": repeat,
                        "delta_total_N": float(np.sum(delta))
                    }

                    for i in range(5):
                        row[f"baseline_F{i + 1}_N"] = baseline[i]
                        row[f"measured_F{i + 1}_N"] = measured[i]
                        row[f"delta_F{i + 1}_N"] = delta[i]

                    writer.writerow(row)
                    sample_index += 1

                    if sample_index % 100 == 0 or sample_index == total_samples:
                        print(f"Generated {sample_index}/{total_samples}")

    print(f"Saved: {OUTPUT_PATH}")
    print(f"Surface points: {NUM_SURFACE_POINTS}")
    print(f"Samples: {total_samples}")
    print(f"Force direction: {FORCE_DIRECTION}")


if __name__ == "__main__":
    main()
