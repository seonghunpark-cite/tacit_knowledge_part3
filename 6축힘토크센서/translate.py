import mujoco

# 1. 기존 FR5 URDF 로드
model = mujoco.MjModel.from_xml_path(
    "./fairino_description/urdf/fairino5_v6.urdf"
)

# 2. MuJoCo가 변환한 MJCF 저장
mujoco.mj_saveLastXML(
    "./fairino_description/urdf/fairino5_v6_converted.xml",
    model
)