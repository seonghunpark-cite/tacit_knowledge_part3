from pathlib import Path
import csv
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = Path(__file__).with_name("hemisphere_loadcell.xml")
CSV_PATH = Path(__file__).with_name("hemisphere_loadcell_log.csv")

RADIUS = 0.300
SETTLE_TIME = 3.0
PRESS_TIME = 15.0
TARGET_FORCE_N = 50.0
RAMP_TIME = 1.0
POLAR_ANGLE_DEG = 45.0
REVOLUTIONS = 1.0

FORCE_DIRECTION = "normal"
RUN_WITH_VIEWER = True
REALTIME = True

SENSOR_POSITIONS = np.array([
    [0.0, 0.0],
    [-0.300, -0.300],
    [0.300, -0.300],
    [0.300, 0.300],
    [-0.300, 0.300]
], dtype=float)


def sensor_values(model, data):
    values = np.zeros(5)
    for i, name in enumerate(("F1", "F2", "F3", "F4", "F5")):
        sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        address = model.sensor_adr[sensor_id]
        values[i] = data.sensordata[address]
    return values


def force_ratio(press_elapsed):
    if press_elapsed <= 0.0:
        return 0.0
    if press_elapsed < RAMP_TIME:
        return press_elapsed / RAMP_TIME
    if press_elapsed > PRESS_TIME - RAMP_TIME:
        return max(0.0, (PRESS_TIME - press_elapsed) / RAMP_TIME)
    return 1.0


def trajectory(press_elapsed):
    theta = math.radians(POLAR_ANGLE_DEG)
    phase = np.clip(press_elapsed / PRESS_TIME, 0.0, 1.0)
    phi = 2.0 * math.pi * REVOLUTIONS * phase

    normal = np.array([
        math.sin(theta) * math.cos(phi),
        math.sin(theta) * math.sin(phi),
        math.cos(theta)
    ])

    point_from_center = RADIUS * normal
    return point_from_center, normal, theta, phi


def applied_force(normal, magnitude):
    if FORCE_DIRECTION == "normal":
        return -magnitude * normal
    if FORCE_DIRECTION == "vertical":
        return np.array([0.0, 0.0, -magnitude])
    raise ValueError('FORCE_DIRECTION must be "normal" or "vertical".')


def center_of_pressure(delta_forces):
    total = np.sum(delta_forces)
    if total <= 1e-6:
        return np.nan, np.nan
    x = np.dot(delta_forces, SENSOR_POSITIONS[:, 0]) / total
    y = np.dot(delta_forces, SENSOR_POSITIONS[:, 1]) / total
    return x, y


def set_force_point_site(model, point_from_center):
    site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "force_point"
    )
    model.site_pos[site_id] = np.array([0.0, 0.0, 0.009]) + point_from_center


def apply_force(model, data, force, point_world, body_id):
    data.qfrc_applied[:] = 0.0
    torque = np.zeros(3)
    mujoco.mj_applyFT(
        model,
        data,
        force,
        torque,
        point_world,
        body_id,
        data.qfrc_applied
    )


def run():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    table_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "table_body"
    )
    sphere_center_site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "sphere_center"
    )

    baseline_samples = []
    baseline = np.zeros(5)

    headers = [
        "time_s",
        "press_elapsed_s",
        "force_mode",
        "command_force_N",
        "command_Fx_N",
        "command_Fy_N",
        "command_Fz_N",
        "actual_x_mm",
        "actual_y_mm",
        "actual_z_mm",
        "theta_deg",
        "phi_deg",
        "raw_F1_N",
        "raw_F2_N",
        "raw_F3_N",
        "raw_F4_N",
        "raw_F5_N",
        "delta_F1_N",
        "delta_F2_N",
        "delta_F3_N",
        "delta_F4_N",
        "delta_F5_N",
        "delta_total_N",
        "cop_x_mm",
        "cop_y_mm"
    ]

    viewer_context = (
        mujoco.viewer.launch_passive(model, data)
        if RUN_WITH_VIEWER
        else None
    )

    try:
        with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(headers)

            while data.time < SETTLE_TIME + PRESS_TIME:
                step_start = time.perf_counter()
                press_elapsed = data.time - SETTLE_TIME

                command_force = np.zeros(3)
                command_magnitude = 0.0
                point_from_center = np.array([0.0, 0.0, RADIUS])
                theta = 0.0
                phi = 0.0

                if press_elapsed >= 0.0:
                    point_from_center, normal, theta, phi = trajectory(press_elapsed)
                    command_magnitude = TARGET_FORCE_N * force_ratio(press_elapsed)
                    command_force = applied_force(normal, command_magnitude)

                    set_force_point_site(model, point_from_center)
                    mujoco.mj_forward(model, data)

                    sphere_center_world = data.site_xpos[sphere_center_site_id].copy()
                    point_world = sphere_center_world + point_from_center
                    apply_force(
                        model,
                        data,
                        command_force,
                        point_world,
                        table_body_id
                    )
                else:
                    data.qfrc_applied[:] = 0.0

                mujoco.mj_step(model, data)

                forces = sensor_values(model, data)

                if 1.5 <= data.time < SETTLE_TIME - 0.2:
                    baseline_samples.append(forces.copy())

                if baseline_samples:
                    baseline = np.mean(baseline_samples, axis=0)

                delta = forces - baseline
                delta_total = np.sum(delta)
                cop_x, cop_y = center_of_pressure(delta)

                if press_elapsed >= 0.0:
                    actual = point_from_center
                    row = [
                        data.time,
                        press_elapsed,
                        FORCE_DIRECTION,
                        command_magnitude,
                        *command_force,
                        actual[0] * 1000.0,
                        actual[1] * 1000.0,
                        actual[2] * 1000.0,
                        math.degrees(theta),
                        math.degrees(phi),
                        *forces,
                        *delta,
                        delta_total,
                        cop_x * 1000.0,
                        cop_y * 1000.0
                    ]
                    writer.writerow(row)

                if viewer_context is not None:
                    viewer_context.sync()
                    if not viewer_context.is_running():
                        break

                if REALTIME:
                    elapsed = time.perf_counter() - step_start
                    remaining = model.opt.timestep - elapsed
                    if remaining > 0.0:
                        time.sleep(remaining)

    finally:
        if viewer_context is not None:
            viewer_context.close()

    print(f"Saved: {CSV_PATH}")
    print("Baseline sensor forces [N]:", np.round(baseline, 4))
    print("Baseline total [N]:", round(float(np.sum(baseline)), 4))
    print("Expected plywood weight [N]:", round(9.0 * 9.81, 4))


if __name__ == "__main__":
    run()
