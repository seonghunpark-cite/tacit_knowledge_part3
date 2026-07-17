import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard


# =====================================================
# Keyboard
# =====================================================

key_state = set()


def on_press(key):
    try:
        key_state.add(key.char)

    except:
        try:
            key_state.add(key.name)
        except:
            pass



def on_release(key):
    try:
        key_state.discard(key.char)

    except:
        try:
            key_state.discard(key.name)
        except:
            pass



listener = keyboard.Listener(
    on_press=on_press,
    on_release=on_release
)

listener.start()



# =====================================================
# Virtual FT sensor
# =====================================================

class VirtualFTPlate:


    def __init__(self):

        self.a = 0.2
        self.b = 0.2


        self.sensor_pos = np.array([

            [ 0.2,  0.2],
            [-0.2,  0.2],
            [-0.2, -0.2],
            [ 0.2, -0.2]

        ])



    def compute(self, Fx, Fy, Fz, x, y):


        a = self.a
        b = self.b


        R = np.array([

            Fz*(a+x)*(b+y)/(4*a*b),

            Fz*(a-x)*(b+y)/(4*a*b),

            Fz*(a-x)*(b-y)/(4*a*b),

            Fz*(a+x)*(b-y)/(4*a*b)

        ])


        if np.sum(np.abs(R)) < 1e-8:

            return np.zeros((4,6))


        w = R / np.sum(R)


        result=[]


        for i in range(4):


            force=np.array([

                Fx*w[i],
                Fy*w[i],
                Fz*w[i]

            ])



            r=np.array([

                x-self.sensor_pos[i,0],
                y-self.sensor_pos[i,1],
                0

            ])


            torque=np.cross(
                r,
                force
            )


            result.append(

                np.concatenate(
                    [
                        force,
                        torque
                    ]
                )

            )


        return np.array(result)




# =====================================================
# Load MuJoCo
# =====================================================

model=mujoco.MjModel.from_xml_path(
    "robot_ft_sensors.xml"
)

data=mujoco.MjData(model)


ft=VirtualFTPlate()



# =====================================================
# EE ID
# =====================================================

ee_body_id=mujoco.mj_name2id(

    model,

    mujoco.mjtObj.mjOBJ_BODY,

    "ee"

)


ee_joint_id=mujoco.mj_name2id(

    model,

    mujoco.mjtObj.mjOBJ_JOINT,

    "freejoint"

)


qpos_id=model.jnt_qposadr[ee_joint_id]

qvel_id=model.jnt_dofadr[ee_joint_id]




# =====================================================
# XY control
# =====================================================

target_x=0
target_y=0


kp=1000
kd=100



# =====================================================
# Simulation
# =====================================================

with mujoco.viewer.launch_passive(
    model,
    data
) as viewer:


    while viewer.is_running():


        # reset forces

        data.xfrc_applied[:]=0

        data.qfrc_applied[:]=0




        # =================================================
        # EE downward force 10N
        # =================================================

        data.xfrc_applied[ee_body_id][2]=-10




        # =================================================
        # Keyboard XY
        # =================================================

        move=0.0005


        if 'a' in key_state:

            target_x-=move


        if 'd' in key_state:

            target_x+=move



        if 'w' in key_state:

            target_y+=move



        if 's' in key_state:

            target_y-=move




        target_x=np.clip(
            target_x,
            -0.18,
            0.18
        )


        target_y=np.clip(
            target_y,
            -0.18,
            0.18
        )




        # =================================================
        # XY PD force
        # =================================================

        x=data.qpos[qpos_id]

        y=data.qpos[qpos_id+1]


        vx=data.qvel[qvel_id]

        vy=data.qvel[qvel_id+1]



        fx=kp*(target_x-x)-kd*vx

        fy=kp*(target_y-y)-kd*vy




        fx=np.clip(
            fx,
            -30,
            30
        )


        fy=np.clip(
            fy,
            -30,
            30
        )



        data.qfrc_applied[qvel_id]=fx

        data.qfrc_applied[qvel_id+1]=fy




        # =================================================
        # Remove EE rotation
        # =================================================

        data.qvel[qvel_id+3:qvel_id+6]=0





        # Physics

        mujoco.mj_step(
            model,
            data
        )





        # =================================================
        # Find all contacts
        # =================================================

        contact_ids=[]



        for i in range(data.ncon):


            c=data.contact[i]


            g1=model.geom(c.geom1).name

            g2=model.geom(c.geom2).name



            if (

                "ee_geom" in [g1,g2]

                and

                "plate_geom" in [g1,g2]

            ):

                contact_ids.append(i)





        print(
            "EE pos:",
            data.qpos[qpos_id:qpos_id+3],
            "contacts:",
            len(contact_ids)
        )






        if len(contact_ids)>0:



            total_force=np.zeros(3)


            contact_positions=[]



            for cid in contact_ids:


                wrench=np.zeros(6)


                mujoco.mj_contactForce(

                    model,

                    data,

                    cid,

                    wrench

                )



                c=data.contact[cid]


                R=c.frame.reshape(3,3)


                f_world=R @ wrench[:3]


                total_force += f_world


                contact_positions.append(
                    c.pos
                )




            Fx,Fy,Fz=total_force



            # 평균 접촉 위치

            contact_pos=np.mean(
                contact_positions,
                axis=0
            )



            print(
                "Total contact force:",
                Fx,
                Fy,
                Fz
            )




            sensors=ft.compute(

                Fx,
                Fy,
                Fz,

                contact_pos[0],
                contact_pos[1]

            )



            print("-"*60)



            for i,s in enumerate(sensors):


                print(

                    f"FT{i+1} | "

                    f"Fx={s[0]:8.3f} "

                    f"Fy={s[1]:8.3f} "

                    f"Fz={s[2]:8.3f} | "

                    f"Tx={s[3]:8.3f} "

                    f"Ty={s[4]:8.3f} "

                    f"Tz={s[5]:8.3f}"

                )



        viewer.sync()



listener.stop()