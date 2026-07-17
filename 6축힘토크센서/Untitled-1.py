import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard


# =====================================================
# Virtual FT Plate
# =====================================================

class VirtualFTPlate:

    def __init__(self):

        self.a = 0.2
        self.b = 0.2

        self.sensor_pos = np.array([
            [-0.2,  0.2],   # FT1
            [ 0.2,  0.2],   # FT2
            [ 0.2, -0.2],   # FT3
            [-0.2, -0.2],   # FT4
        ])

    def compute(self, Fx, Fy, Fz, x, y):

        a = self.a
        b = self.b

        x = np.clip(x, -a, a)
        y = np.clip(y, -b, b)

        R1 = Fz*(a-x)*(b+y)/(4*a*b)
        R2 = Fz*(a+x)*(b+y)/(4*a*b)
        R3 = Fz*(a+x)*(b-y)/(4*a*b)
        R4 = Fz*(a-x)*(b-y)/(4*a*b)

        R = np.array([R1, R2, R3, R4])

        result = []

        for i in range(4):

            force = np.array([
                0.0,
                0.0,
                R[i]
            ])

            r = np.array([
                x - self.sensor_pos[i, 0],
                y - self.sensor_pos[i, 1],
                0.0
            ])

            torque = np.cross(r, force)

            result.append(
                np.concatenate([
                    force,
                    torque
                ])
            )

        return np.array(result)


# =====================================================
# Keyboard
# =====================================================

keys = set()


def on_press(key):

    try:
        keys.add(key.char)
    except:
        pass


def on_release(key):

    try:
        keys.remove(key.char)
    except:
        pass


listener = keyboard.Listener(
    on_press=on_press,
    on_release=on_release
)

listener.start()


# =====================================================
# Robot
# =====================================================

model = mujoco.MjModel.from_xml_path(
    "./fairino_description/urdf/fairino5_v6_converted.xml"
)

data = mujoco.MjData(model)

data.qpos[:] = [
    0.0,
    -1.57,
    1.57,
    0.0,
    0.0,
    0.0
]

mujoco.mj_forward(model, data)

plate = VirtualFTPlate()

ee_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "wrist3_link"
)

target_pos = data.xpos[ee_id].copy()

print("Initial EE =", target_pos)


# =====================================================
# Plate
# =====================================================

PLATE_CENTER = np.array([
    -0.45,
     0.00,
     0.25
])

PLATE_HALF_X = 0.20
PLATE_HALF_Y = 0.20


# =====================================================
# Force Control
# =====================================================

TARGET_FORCE = 10.0

K_CONTACT = 1000.0

probe_offset = np.array([
    0.0,
    0.0,
    -0.08
])


# =====================================================
# Contact Pad
# =====================================================

PAD_SIZE = 0.02

GRID_N = 5

offsets = np.linspace(
    -PAD_SIZE / 2,
     PAD_SIZE / 2,
     GRID_N
)

NUM_POINTS = GRID_N * GRID_N


# =====================================================
# Workspace
# =====================================================

X_MIN = -0.65
X_MAX = -0.25

Y_MIN = -0.30
Y_MAX = 0.30


# =====================================================
# Print Timer
# =====================================================

last_print = time.time()


# =====================================================
# Viewer
# =====================================================

with mujoco.viewer.launch_passive(
    model,
    data
) as viewer:

    while viewer.is_running():

        # -----------------------------------------
        # WASD
        # -----------------------------------------

        step = 0.001

        if 'w' in keys:
            target_pos[1] += step

        if 's' in keys:
            target_pos[1] -= step

        if 'a' in keys:
            target_pos[0] -= step

        if 'd' in keys:
            target_pos[0] += step

        if 'q' in keys:
            TARGET_FORCE += 1.0
            keys.remove('q')

        if 'e' in keys:
            TARGET_FORCE = max(
                0.0,
                TARGET_FORCE - 1.0
            )
            keys.remove('e')

        target_pos[0] = np.clip(
            target_pos[0],
            X_MIN,
            X_MAX
        )

        target_pos[1] = np.clip(
            target_pos[1],
            Y_MIN,
            Y_MAX
        )

        # -----------------------------------------
        # Current EE
        # -----------------------------------------

        mujoco.mj_forward(
            model,
            data
        )

        ee_pos = data.xpos[
            ee_id
        ].copy()

        R = data.xmat[
            ee_id
        ].reshape(
            3,
            3
        )

        probe_pos = (
            ee_pos
            + R @ probe_offset
        )

        # -----------------------------------------
        # Virtual Contact
        # -----------------------------------------

        penetration = max(
            0.0,
            PLATE_CENTER[2]
            - probe_pos[2]
        )

        Fz = (
            K_CONTACT
            * penetration
        )

        # -----------------------------------------
        # Force Controller
        # -----------------------------------------

        force_error = (
            TARGET_FORCE
            - Fz
        )

        target_pos[2] -= (
            0.00005
            * force_error
        )

        target_pos[2] = np.clip(
            target_pos[2],
            0.15,
            0.60
        )

        # -----------------------------------------
        # Jacobian IK
        # -----------------------------------------

        current_pos = data.xpos[
            ee_id
        ].copy()

        error = (
            target_pos
            - current_pos
        )

        jacp = np.zeros(
            (3, model.nv)
        )

        jacr = np.zeros(
            (3, model.nv)
        )

        mujoco.mj_jacBody(
            model,
            data,
            jacp,
            jacr,
            ee_id
        )

        J = jacp

        lam = 0.05

        dq = (
            J.T
            @ np.linalg.inv(
                J @ J.T
                + lam * lam * np.eye(3)
            )
            @ error
        )

        data.qpos[:] += (
            0.5 * dq
        )

        for i in range(model.njnt):

            lo = model.jnt_range[i][0]
            hi = model.jnt_range[i][1]

            data.qpos[i] = np.clip(
                data.qpos[i],
                lo,
                hi
            )

        mujoco.mj_forward(
            model,
            data
        )

        # -----------------------------------------
        # FT Calculation (Pad Model)
        # -----------------------------------------

        local_x = (
            probe_pos[0]
            - PLATE_CENTER[0]
        )

        local_y = (
            probe_pos[1]
            - PLATE_CENTER[1]
        )

        local_x = np.clip(local_x, -0.2, 0.2)
        local_y = np.clip(local_y, -0.2, 0.2)

        total_sensors = np.zeros(
            (4, 6)
        )

        point_force = (
            Fz / NUM_POINTS
        )

        for dx in offsets:

            for dy in offsets:

                sx = local_x + dx
                sy = local_y + dy

                sensors = plate.compute(
                    0.0,
                    0.0,
                    point_force,
                    sx,
                    sy
                )

                total_sensors += sensors
        # -----------------------------------------
        # CoP Estimation
        # -----------------------------------------

        sensor_xy = np.array([
            [-0.2,  0.2],
            [ 0.2,  0.2],
            [ 0.2, -0.2],
            [-0.2, -0.2]
        ])

        fz_values = total_sensors[:, 2]

        fz_sum = np.sum(
            fz_values
        )

        if fz_sum > 1e-9:

            cop_x = (
                np.sum(
                    sensor_xy[:, 0]
                    * fz_values
                )
                / fz_sum
            )

            cop_y = (
                np.sum(
                    sensor_xy[:, 1]
                    * fz_values
                )
                / fz_sum
            )

        else:

            cop_x = 0.0
            cop_y = 0.0

        # ==========================================
        # Visual Markers
        # ==========================================

        plate_world = PLATE_CENTER

        cop_world = np.array([
            PLATE_CENTER[0] + cop_x,
            PLATE_CENTER[1] + cop_y,
            PLATE_CENTER[2] + 0.005
        ])

        ft_world = np.array([
            [PLATE_CENTER[0]-0.2, PLATE_CENTER[1]+0.2, PLATE_CENTER[2]],
            [PLATE_CENTER[0]+0.2, PLATE_CENTER[1]+0.2, PLATE_CENTER[2]],
            [PLATE_CENTER[0]+0.2, PLATE_CENTER[1]-0.2, PLATE_CENTER[2]],
            [PLATE_CENTER[0]-0.2, PLATE_CENTER[1]-0.2, PLATE_CENTER[2]],
        ])

        # -----------------------------------------
        # FT Print
        # -----------------------------------------

        if time.time() - last_print > 0.5:

            print(
                "\n"
                + "=" * 60
            )

            print(
                f"Target Force : "
                f"{TARGET_FORCE:.2f} N"
            )

            print(
                f"Measured Fz  : "
                f"{Fz:.2f} N"
            )

            print(
                f"Probe XY     : "
                f"({local_x:.3f}, "
                f"{local_y:.3f})"
            )

            print(
                "-" * 60
            )

            for i, s in enumerate(
                total_sensors
            ):

                print(
                    f"FT{i+1} | "
                    f"Fx={s[0]:8.3f} "
                    f"Fy={s[1]:8.3f} "
                    f"Fz={s[2]:8.3f} | "
                    f"Tx={s[3]:8.3f} "
                    f"Ty={s[4]:8.3f} "
                    f"Tz={s[5]:8.3f}"
                )

            print(
                "-" * 60
            )

            print(
                f"Real Position : "
                f"({local_x:+.4f}, "
                f"{local_y:+.4f})"
            )

            print(
                f"Estimated CoP : "
                f"({cop_x:+.4f}, "
                f"{cop_y:+.4f})"
            )

            err = np.linalg.norm(
                [
                    local_x - cop_x,
                    local_y - cop_y
                ]
            )

            print(
                f"Position Error : "
                f"{err:.6f} m"
            )

            print("ee =", ee_pos)
            print("probe =", probe_pos)
            print("Offset =", probe_pos - ee_pos)

            last_print = time.time()

        viewer.user_scn.ngeom = 0

        HEMI_CENTER = np.array([-0.45, 0.0, 0.04])
        HEMI_RADIUS = 0.21

        idx = viewer.user_scn.ngeom
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[idx],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.015, 0, 0]),
            pos=HEMI_CENTER,
            mat=np.eye(3).flatten(),
            rgba=np.array([1, 0, 0, 1])
        )
        viewer.user_scn.ngeom += 1

        viewer.sync()


listener.stop()