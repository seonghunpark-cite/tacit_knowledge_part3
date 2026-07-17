import time

import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard


# =====================================================
# Utility
# =====================================================

def unit(v, fallback=None):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        if fallback is None:
            return np.zeros_like(v)
        return np.asarray(fallback, dtype=float)
    return v / n


def add_marker(viewer, geom_type, pos, size, rgba):
    if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
        return

    idx = viewer.user_scn.ngeom
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[idx],
        type=geom_type,
        size=np.asarray(size, dtype=float),
        pos=np.asarray(pos, dtype=float),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=float),
    )
    viewer.user_scn.ngeom += 1


# =====================================================
# Virtual FT Hemisphere Model
# =====================================================

class VirtualFTHemisphere:
    """
    Virtual FT model for a rigid hemispherical bowl.

    Important geometry:
      - mesh_origin is the STL/MJCF body position. In your STL this is treated as
        the lowest outer point of the bowl.
      - outer_radius is the STL outer radius, 0.21 m.
      - inner_radius is the real inner contact surface radius, 0.20 m.
      - sphere_center is mesh_origin + [0, 0, outer_radius].
      - Contact is only valid on the lower hemisphere: n.z <= 0.

    Sensor layout:
      FT1: bottom
      FT2~FT5: latitude -45 deg, longitude 0/90/180/270 deg
    """

    def __init__(
        self,
        mesh_origin,
        outer_radius=0.21,
        inner_radius=0.20,
        sensor_radius=None,
        alpha=2.0,
    ):
        self.mesh_origin = np.asarray(mesh_origin, dtype=float)
        self.outer_radius = float(outer_radius)
        self.inner_radius = float(inner_radius)
        self.sensor_radius = float(sensor_radius if sensor_radius is not None else outer_radius)
        self.alpha = float(alpha)

        self.sphere_center = self.mesh_origin + np.array([0.0, 0.0, self.outer_radius])

        self.sensor_names = [
            "FT1_bottom",
            "FT2_lon0",
            "FT3_lon90",
            "FT4_lon180",
            "FT5_lon270",
        ]
        self.sensor_dirs = self._make_sensor_dirs()
        self.sensor_pos = self.sphere_center + self.sensor_radius * self.sensor_dirs

    def _make_sensor_dirs(self):
        dirs = [np.array([0.0, 0.0, -1.0])]

        lat = np.deg2rad(-45.0)
        for lon_deg in [0.0, 90.0, 180.0, 270.0]:
            lon = np.deg2rad(lon_deg)
            dirs.append(
                np.array([
                    np.cos(lat) * np.cos(lon),
                    np.cos(lat) * np.sin(lon),
                    np.sin(lat),
                ])
            )

        return np.array([unit(d) for d in dirs])

    def probe_state(self, probe_pos):
        probe_pos = np.asarray(probe_pos, dtype=float)
        v = probe_pos - self.sphere_center
        dist = np.linalg.norm(v)
        n = unit(v, fallback=np.array([1.0, 0.0, 0.0]))
        inside_depth = self.sphere_center[2] - probe_pos[2]
        free_space_margin = self.inner_radius - dist

        return {
            "v": v,
            "dist": dist,
            "normal": n,
            "inside_depth": inside_depth,
            "free_space_margin": free_space_margin,
        }

    def contact_from_probe(self, probe_pos):
        """
        Compute contact from a probe point after contact has been armed.

        Pressing condition for inside-out bowl pressing:
          - dist <= inner_radius: probe is still inside free space, force = 0
          - dist > inner_radius: probe has pushed through the inner contact surface,
            force appears proportional to penetration
          - n.z must be <= 0 because the physical bowl is a lower hemisphere only
        """
        state = self.probe_state(probe_pos)
        n = state["normal"]
        dist = state["dist"]

        if n[2] > 0.0:
            return None

        contact_point = self.sphere_center + self.inner_radius * n
        penetration = max(0.0, dist - self.inner_radius)

        return {
            "contact_point": contact_point,
            "normal": n,
            "distance": dist,
            "penetration": penetration,
            "inside_depth": state["inside_depth"],
            "free_space_margin": state["free_space_margin"],
        }

    def compute_sensor_ft(self, contact_point, force_mag):
        contact_point = np.asarray(contact_point, dtype=float)
        force_mag = float(force_mag)

        if force_mag <= 0.0:
            return np.zeros((5, 6)), np.zeros(5)

        n = unit(contact_point - self.sphere_center, fallback=np.array([0.0, 0.0, -1.0]))

        raw = np.maximum(0.0, self.sensor_dirs @ n) ** self.alpha

        if np.sum(raw) < 1e-12:
            cosang = np.clip(self.sensor_dirs @ n, -1.0, 1.0)
            ang = np.arccos(cosang)
            raw = 1.0 / (ang + 1e-3) ** 2

        weights = raw / np.sum(raw)
        sensor_values = np.zeros((5, 6))
        total_force_vec = force_mag * n

        for i in range(5):
            force_i = weights[i] * total_force_vec
            r_i = contact_point - self.sensor_pos[i]
            torque_i = np.cross(r_i, force_i)
            sensor_values[i, :3] = force_i
            sensor_values[i, 3:] = torque_i

        return sensor_values, weights

    def estimate_contact_from_weights(self, weights):
        weights = np.asarray(weights, dtype=float)
        if np.sum(weights) < 1e-12:
            return None

        d = unit(
            np.sum(weights[:, None] * self.sensor_dirs, axis=0),
            fallback=np.array([0.0, 0.0, -1.0]),
        )

        if d[2] > 0.0:
            d[2] = 0.0
            d = unit(d, fallback=np.array([1.0, 0.0, 0.0]))

        return self.sphere_center + self.inner_radius * d


# =====================================================
# Keyboard
# =====================================================

keys = set()


def key_token(key):
    try:
        return key.char.lower()
    except Exception:
        return key


def on_press(key):
    keys.add(key_token(key))


def on_release(key):
    keys.discard(key_token(key))


listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()


# =====================================================
# Robot / MuJoCo model
# =====================================================

MODEL_PATH = "./fairino_description/urdf/fairino5_v6_converted.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

data.qpos[:] = [
    0.0,
    -1.57,
    1.57,
    0.0,
    0.0,
    0.0,
]

mujoco.mj_forward(model, data)

ee_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "wrist3_link",
)

if ee_id < 0:
    raise RuntimeError("Cannot find body named 'wrist3_link'. Check the FR5 model body names.")

target_pos = data.xpos[ee_id].copy()
print("Initial EE =", target_pos)


# =====================================================
# Hemisphere setup
# =====================================================

# This must match the hemisphere body pos in the MJCF/XML.
HEMI_MESH_ORIGIN = np.array([-0.45, 0.0, 0.04])

# STL outer radius = 210 mm, inner contact radius = 200 mm.
OUTER_RADIUS = 0.21
INNER_RADIUS = 0.20

hemisphere = VirtualFTHemisphere(
    mesh_origin=HEMI_MESH_ORIGIN,
    outer_radius=OUTER_RADIUS,
    inner_radius=INNER_RADIUS,
    sensor_radius=OUTER_RADIUS,
    alpha=2.0,
)

HEMI_SPHERE_CENTER = hemisphere.sphere_center

print("Hemisphere mesh origin  =", HEMI_MESH_ORIGIN)
print("Hemisphere sphere center=", HEMI_SPHERE_CENTER)
print("Outer radius            =", OUTER_RADIUS)
print("Inner/contact radius    =", INNER_RADIUS)


# =====================================================
# Force / Motion control
# =====================================================

TARGET_FORCE = 10.0
K_CONTACT = 1000.0

# Probe point relative to wrist3_link frame.
probe_offset = np.array([0.0, 0.0, -0.08])

# The virtual FT model is not allowed to generate force until the probe has
# first entered the empty inner bowl region.
# This prevents the old outside-to-inside pressing behavior.
CONTACT_ARM_DEPTH = 0.025       # probe must be at least 25 mm below rim/center plane
CONTACT_ARM_MARGIN = 0.005      # probe must be at least 5 mm inside the inner radius
contact_armed = False

# After arming, the force controller gently pushes outward in XY to reach target force.
FORCE_XY_GAIN = 0.00003

# Manual controls, same direct-control style as the plate version.
MANUAL_XY_STEP = 0.001
MANUAL_Z_STEP = 0.001

# Workspace limits
X_MIN = -0.70
X_MAX = -0.20
Y_MIN = -0.35
Y_MAX = 0.35
Z_MIN = 0.12
Z_MAX = 0.60

last_print = time.time()


# =====================================================
# Viewer
# =====================================================

try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():

            # -----------------------------------------
            # Manual keyboard command
            # -----------------------------------------
            # WASD: move EE target in XY.
            # Up/Down arrow or R/F: move EE target in Z.
            # Q/E: target force +/-.
            # C: reset contact armed state.

            if "w" in keys:
                target_pos[1] += MANUAL_XY_STEP
            if "s" in keys:
                target_pos[1] -= MANUAL_XY_STEP
            if "a" in keys:
                target_pos[0] -= MANUAL_XY_STEP
            if "d" in keys:
                target_pos[0] += MANUAL_XY_STEP

            if keyboard.Key.up in keys or "r" in keys:
                target_pos[2] += MANUAL_Z_STEP
            if keyboard.Key.down in keys or "f" in keys:
                target_pos[2] -= MANUAL_Z_STEP

            if "q" in keys:
                TARGET_FORCE += 1.0
                keys.discard("q")
            if "e" in keys:
                TARGET_FORCE = max(0.0, TARGET_FORCE - 1.0)
                keys.discard("e")

            if "c" in keys:
                contact_armed = False
                keys.discard("c")
                print("Contact gate reset. Move probe into the bowl free space to arm again.")

            target_pos[0] = np.clip(target_pos[0], X_MIN, X_MAX)
            target_pos[1] = np.clip(target_pos[1], Y_MIN, Y_MAX)
            target_pos[2] = np.clip(target_pos[2], Z_MIN, Z_MAX)

            # -----------------------------------------
            # Current EE / probe
            # -----------------------------------------

            mujoco.mj_forward(model, data)

            ee_pos = data.xpos[ee_id].copy()
            R_ee = data.xmat[ee_id].reshape(3, 3)
            probe_pos = ee_pos + R_ee @ probe_offset

            probe_state = hemisphere.probe_state(probe_pos)
            probe_dist = probe_state["dist"]
            inside_depth = probe_state["inside_depth"]
            free_space_margin = probe_state["free_space_margin"]
            lower_hemi = probe_state["normal"][2] <= 0.0

            # -----------------------------------------
            # Contact gate: must enter empty bowl first
            # -----------------------------------------
            # This is the key change. It does not move the robot automatically.
            # It only decides when virtual contact/force is allowed to start.

            if not contact_armed:
                if (
                    inside_depth >= CONTACT_ARM_DEPTH
                    and free_space_margin >= CONTACT_ARM_MARGIN
                    and lower_hemi
                ):
                    contact_armed = True
                    print("Contact gate armed: probe is inside the bowl free space.")

            # -----------------------------------------
            # Virtual contact and FT calculation
            # -----------------------------------------

            if contact_armed:
                contact = hemisphere.contact_from_probe(probe_pos)
            else:
                contact = None

            if contact is None:
                contact_point = None
                contact_normal = None
                penetration = 0.0
                measured_force = 0.0
                total_sensors = np.zeros((5, 6))
                weights = np.zeros(5)
                estimated_contact = None
            else:
                contact_point = contact["contact_point"]
                contact_normal = contact["normal"]
                penetration = contact["penetration"]
                measured_force = K_CONTACT * penetration
                total_sensors, weights = hemisphere.compute_sensor_ft(contact_point, measured_force)
                estimated_contact = hemisphere.estimate_contact_from_weights(weights)

            # -----------------------------------------
            # Force controller after contact gate is armed
            # -----------------------------------------
            # Before arming: no virtual force, no radial push. The user moves the
            # probe into the bowl manually with WASD + Z controls.
            # After arming: if measured force is low, push outward along XY radial.

            if contact_armed:
                force_error = TARGET_FORCE - measured_force
                radial_xy = np.array([
                    probe_pos[0] - HEMI_SPHERE_CENTER[0],
                    probe_pos[1] - HEMI_SPHERE_CENTER[1],
                ])
                radial_xy_dir = unit(radial_xy, fallback=np.array([1.0, 0.0]))
                target_pos[0:2] += FORCE_XY_GAIN * force_error * radial_xy_dir

            target_pos[0] = np.clip(target_pos[0], X_MIN, X_MAX)
            target_pos[1] = np.clip(target_pos[1], Y_MIN, Y_MAX)
            target_pos[2] = np.clip(target_pos[2], Z_MIN, Z_MAX)

            # -----------------------------------------
            # Jacobian IK: position only
            # -----------------------------------------

            current_pos = data.xpos[ee_id].copy()
            error = target_pos - current_pos

            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, jacp, jacr, ee_id)

            J = jacp
            lam = 0.05
            dq = J.T @ np.linalg.inv(J @ J.T + lam * lam * np.eye(3)) @ error

            data.qpos[:] += 0.5 * dq

            for i in range(model.njnt):
                lo = model.jnt_range[i][0]
                hi = model.jnt_range[i][1]
                data.qpos[i] = np.clip(data.qpos[i], lo, hi)

            mujoco.mj_forward(model, data)

            # -----------------------------------------
            # Print FT values
            # -----------------------------------------

            if time.time() - last_print > 0.5:
                print("\n" + "=" * 76)
                print(f"Target Force       : {TARGET_FORCE:.2f} N")
                print(f"Measured Force     : {measured_force:.2f} N")
                print(f"Contact Armed      : {contact_armed}")
                print(f"Arm Depth Required : {CONTACT_ARM_DEPTH:.3f} m")
                print(f"Arm Margin Required: {CONTACT_ARM_MARGIN:.3f} m")
                print(f"Probe Position     : ({probe_pos[0]:+.4f}, {probe_pos[1]:+.4f}, {probe_pos[2]:+.4f})")
                print(f"Sphere Center      : ({HEMI_SPHERE_CENTER[0]:+.4f}, {HEMI_SPHERE_CENTER[1]:+.4f}, {HEMI_SPHERE_CENTER[2]:+.4f})")
                print(f"Probe Radius       : {probe_dist:.4f} m")
                print(f"Inner Radius       : {INNER_RADIUS:.4f} m")
                print(f"Inside Depth       : {inside_depth:.4f} m")
                print(f"Free Space Margin  : {free_space_margin:.4f} m")
                print(f"Lower Hemisphere   : {lower_hemi}")
                print(f"Penetration        : {penetration:.6f} m")

                if contact_point is not None:
                    print(f"Contact Point      : ({contact_point[0]:+.4f}, {contact_point[1]:+.4f}, {contact_point[2]:+.4f})")
                    print(f"Contact Normal     : ({contact_normal[0]:+.4f}, {contact_normal[1]:+.4f}, {contact_normal[2]:+.4f})")
                else:
                    print("Contact Point      : None")

                print("-" * 76)

                for i, s in enumerate(total_sensors):
                    print(
                        f"FT{i + 1} {hemisphere.sensor_names[i]:>12s} | "
                        f"w={weights[i]:5.3f} | "
                        f"Fx={s[0]:8.3f} Fy={s[1]:8.3f} Fz={s[2]:8.3f} | "
                        f"Tx={s[3]:8.3f} Ty={s[4]:8.3f} Tz={s[5]:8.3f}"
                    )

                if estimated_contact is not None and contact_point is not None:
                    err = np.linalg.norm(estimated_contact - contact_point)
                    print("-" * 76)
                    print(f"Estimated Contact  : ({estimated_contact[0]:+.4f}, {estimated_contact[1]:+.4f}, {estimated_contact[2]:+.4f})")
                    print(f"Contact Error      : {err:.6f} m")

                print("Keys: WASD XY | Up/Down or R/F Z | Q/E force +/- | C reset gate")
                print("ee =", ee_pos)
                print("probe offset world =", probe_pos - ee_pos)

                last_print = time.time()

            # -----------------------------------------
            # Visual markers only. STL hemisphere is loaded from MJCF.
            # -----------------------------------------

            viewer.user_scn.ngeom = 0

            # sphere center marker: red
            add_marker(
                viewer,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                HEMI_SPHERE_CENTER,
                [0.010, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            )

            # sensor markers: blue
            for p in hemisphere.sensor_pos:
                add_marker(
                    viewer,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    p,
                    [0.010, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0],
                )

            # probe marker: yellow if not armed, orange if armed
            add_marker(
                viewer,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                probe_pos,
                [0.012, 0.0, 0.0],
                [1.0, 0.7, 0.0, 1.0] if contact_armed else [1.0, 1.0, 0.0, 1.0],
            )

            # actual contact marker: green
            if contact_point is not None:
                add_marker(
                    viewer,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    contact_point,
                    [0.009, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 1.0],
                )

            # estimated contact marker: magenta
            if estimated_contact is not None:
                add_marker(
                    viewer,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    estimated_contact,
                    [0.007, 0.0, 0.0],
                    [1.0, 0.0, 1.0, 1.0],
                )

            viewer.sync()

finally:
    listener.stop()
