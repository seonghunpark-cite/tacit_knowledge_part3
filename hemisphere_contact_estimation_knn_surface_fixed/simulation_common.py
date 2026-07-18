from pathlib import Path
import math

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).with_name("hemisphere_loadcell.xml")
RADIUS = 0.300
TABLE_TOP_LOCAL_Z = 0.009
SENSOR_NAMES = ("F1", "F2", "F3", "F4", "F5")
SENSOR_POSITIONS = np.array([
    [0.000, 0.000],
    [-0.300, -0.300],
    [0.300, -0.300],
    [0.300, 0.300],
    [-0.300, 0.300]
], dtype=float)


def load_model():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    return model, data


def object_id(model, object_type, name):
    return mujoco.mj_name2id(model, object_type, name)


def sensor_values(model, data):
    values = np.zeros(len(SENSOR_NAMES))
    for i, name in enumerate(SENSOR_NAMES):
        sensor_id = object_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        values[i] = data.sensordata[model.sensor_adr[sensor_id]]
    return values


def hemisphere_point(theta, phi):
    normal = np.array([
        math.sin(theta) * math.cos(phi),
        math.sin(theta) * math.sin(phi),
        math.cos(theta)
    ], dtype=float)
    return RADIUS * normal, normal


def force_vector(normal, magnitude, force_direction):
    if force_direction == "normal":
        return -magnitude * normal
    if force_direction == "vertical":
        return np.array([0.0, 0.0, -magnitude])
    raise ValueError('force_direction must be "normal" or "vertical".')


def apply_force(model, data, body_id, point_world, force):
    data.qfrc_applied[:] = 0.0
    mujoco.mj_applyFT(
        model,
        data,
        force,
        np.zeros(3),
        point_world,
        body_id,
        data.qfrc_applied
    )


def set_site_local_position(model, site_name, point_from_center):
    site_id = object_id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    model.site_pos[site_id] = np.array([0.0, 0.0, TABLE_TOP_LOCAL_Z]) + point_from_center


def make_features(delta_forces):
    delta_forces = np.asarray(delta_forces, dtype=float)
    total = float(np.sum(delta_forces))
    if total <= 1e-6:
        return None
    ratios = delta_forces / total
    return np.concatenate([ratios, [total]])

