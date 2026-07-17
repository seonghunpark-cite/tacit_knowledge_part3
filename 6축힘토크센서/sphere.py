import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard


# =====================================================
# Virtual FT Bowl
# =====================================================

class VirtualFTBowl:

    def __init__(self):

        self.radius = 0.20

        self.sensor_pos = np.array([

            # FT1 Bottom
            [0.0, 0.0, -0.20],

            # FT2 North
            [0.1414, 0.0, -0.1414],

            # FT3 East
            [0.0, 0.1414, -0.1414],

            # FT4 South
            [-0.1414, 0.0, -0.1414],

            # FT5 West
            [0.0, -0.1414, -0.1414]

        ])

    def compute(
        self,
        force_vector,
        contact_pos
    ):

        eps = 1e-6

        dist = np.linalg.norm(
            self.sensor_pos - contact_pos,
            axis=1
        )

        weight = 1.0 / (
            dist * dist + eps
        )

        weight /= np.sum(weight)

        result = []

        for i in range(5):

            Fi = (
                weight[i]
                * force_vector
            )

            r = (
                contact_pos
                - self.sensor_pos[i]
            )

            Ti = np.cross(
                r,
                Fi
            )

            result.append(
                np.concatenate([
                    Fi,
                    Ti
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
    "./fairino_description/urdf/fairino5_v6.urdf"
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

bowl = VirtualFTBowl()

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

BOWL_CENTER = np.array([
    -0.45,
     0.00,
     0.25
])

BOWL_RADIUS = 0.20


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
            BOWL_CENTER[2]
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
        # Bowl Contact
        # -----------------------------------------

        contact_pos = probe_pos - BOWL_CENTER

        force_vector = np.array([
            0.0,
            0.0,
            Fz
        ])

        total_sensors = bowl.compute(
            force_vector,
            contact_pos
        )

        if time.time() - last_print > 0.5:

            names = [
                "Bottom",
                "North",
                "East",
                "South",
                "West"
            ]

            print("\n" + "="*60)

            for i, s in enumerate(total_sensors):

                print(
                    f"{names[i]:6s} | "
                    f"Fx={s[0]:8.3f} "
                    f"Fy={s[1]:8.3f} "
                    f"Fz={s[2]:8.3f} | "
                    f"Tx={s[3]:8.3f} "
                    f"Ty={s[4]:8.3f} "
                    f"Tz={s[5]:8.3f}"
                )

            last_print = time.time()

        viewer.user_scn.ngeom = 0
        ft_world = bowl.sensor_pos + BOWL_CENTER

        for p in ft_world:

            idx = viewer.user_scn.ngeom

            mujoco.mjv_initGeom(
                viewer.user_scn.geoms[idx],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([0.01,0,0]),
                pos=p,
                mat=np.eye(3).flatten(),
                rgba=np.array([0,0,1,1])
            )

            viewer.user_scn.ngeom += 1
                
        viewer.sync()


listener.stop()