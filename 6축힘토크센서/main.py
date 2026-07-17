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
# Virtual FT Plate
# =====================================================

class VirtualFTPlate:


    def __init__(self):

        self.a = 0.2
        self.b = 0.2


        self.sensor_pos = np.array([

            [ 0.2,  0.2],   # FT1
            [-0.2,  0.2],   # FT2
            [-0.2, -0.2],   # FT3
            [ 0.2, -0.2]    # FT4

        ])




    def compute(self,Fx,Fy,Fz,x,y):


        a=self.a
        b=self.b


        # 센서 위치 순서와 동일하게 분배

        R=np.array([


            # FT1 (+,+)

            Fz*(a+x)*(b+y)/(4*a*b),



            # FT2 (-,+)

            Fz*(a-x)*(b+y)/(4*a*b),



            # FT3 (-,-)

            Fz*(a-x)*(b-y)/(4*a*b),



            # FT4 (+,-)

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



            # 센서 기준 접촉점 위치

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

                np.concatenate([

                    force,
                    torque

                ])

            )



        return np.array(result)





# =====================================================
# Load model
# =====================================================

model=mujoco.MjModel.from_xml_path(
    "plate_ft_sensors.xml"
)


data=mujoco.MjData(model)



plate=VirtualFTPlate()




# =====================================================
# Press joint
# =====================================================

joint_id=mujoco.mj_name2id(

    model,

    mujoco.mjtObj.mjOBJ_JOINT,

    "press_joint"

)



qpos_id=model.jnt_qposadr[joint_id]

qvel_id=model.jnt_dofadr[joint_id]





# =====================================================
# XY target
# =====================================================

target_x=0.0
target_y=0.0



kp_xy=200
kd_xy=30



# =====================================================
# Simulation
# =====================================================

with mujoco.viewer.launch_passive(
    model,
    data
) as viewer:



    while viewer.is_running():


        # 외력 초기화

        data.qfrc_applied[:] = 0




        # =================================================
        # XY movement
        # =================================================

        move_xy=0.001




        if 'a' in key_state:

            target_x -= move_xy



        if 'd' in key_state:

            target_x += move_xy



        if 'w' in key_state:

            target_y += move_xy



        if 's' in key_state:

            target_y -= move_xy





        # 판 영역 제한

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
        # XY PD control only
        # =================================================


        x=data.qpos[qpos_id]

        y=data.qpos[qpos_id+1]


        vx=data.qvel[qvel_id]

        vy=data.qvel[qvel_id+1]




        fx = (

            kp_xy*(target_x-x)

            -

            kd_xy*vx

        )



        fy = (

            kp_xy*(target_y-y)

            -

            kd_xy*vy

        )





        fx=np.clip(
            fx,
            -5,
            5
        )


        fy=np.clip(
            fy,
            -5,
            5
        )




        data.qfrc_applied[qvel_id]=fx

        data.qfrc_applied[qvel_id+1]=fy





        # =================================================
        # Physics
        # =================================================

        mujoco.mj_step(
            model,
            data
        )





        # =================================================
        # Find press-plate contact
        # =================================================

        contact_id=-1



        for i in range(data.ncon):


            c=data.contact[i]


            g1=model.geom(c.geom1).name

            g2=model.geom(c.geom2).name



            if (

                ("press_geom" in [g1,g2])

                and

                ("plate_geom" in [g1,g2])

            ):

                contact_id=i

                break





        print(

            "pos:",
            data.qpos[qpos_id:qpos_id+3],

            "target:",
            [

                target_x,

                target_y

            ],

            "contact:",

            contact_id

        )





        if contact_id >=0:



            wrench=np.zeros(6)



            mujoco.mj_contactForce(

                model,

                data,

                contact_id,

                wrench

            )




            contact=data.contact[contact_id]



            R=contact.frame.reshape(3,3)



            force_world=R @ wrench[:3]



            Fx,Fy,Fz=force_world




            print(
                "world force:",
                Fx,
                Fy,
                Fz
            )





            sensors=plate.compute(

                Fx,

                Fy,

                Fz,

                contact.pos[0],

                contact.pos[1]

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