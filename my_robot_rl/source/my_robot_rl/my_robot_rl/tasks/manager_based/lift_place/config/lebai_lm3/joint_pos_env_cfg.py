# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg

#from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.schemas.schemas_cfg import (
    RigidBodyPropertiesCfg,
    ArticulationRootPropertiesCfg,
)
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from my_robot_rl.tasks.manager_based.lift_place import mdp
from my_robot_rl.tasks.manager_based.lift_place.lift_env_cfg import LiftEnvCfg

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from my_robot_rl.assets.lebai_lm3_lmg90 import LEBAI_LM3_LMG90_CFG  # isort: skip

import math
import isaaclab.sim as sim_utils


COMPONENTS_NEW_DIR = "/home/l/isaac_space_01/components/new"

# 多种自建工业CNC零件的尺寸、质量与阳极氧化/机加工金属外观配置（目标抓取件为经典工业灰色）
PART_SPECS = {
    "nut18": {
        "usd": f"{COMPONENTS_NEW_DIR}/nut18_1.usd",
        # 原始USD尺寸 0.18x0.208x0.15 -> scale=0.20 后为 36x41.6x30 mm，适配LMG-90夹爪
        "scale": (0.20, 0.20, 0.20),
        "mass": 0.035,
        # 目标零件：在3000光照下呈现清晰的中性工业灰色
        "color": (0.20, 0.22, 0.25),
        "metallic": 0.40,
        "roughness": 0.44,
    },
    "shaft": {
        "usd": f"{COMPONENTS_NEW_DIR}/shaft_01.usd",
        # 原始USD尺寸 0.40x0.40x0.40 -> scale=0.10 后为 40x40x40 mm
        "scale": (0.10, 0.10, 0.10),
        "mass": 0.115,
        # 阳极氧化钢蓝色
        "color": (0.24, 0.45, 0.68),
        "metallic": 0.45,
        "roughness": 0.36,
    },
    "shaft_sleeve": {
        "usd": f"{COMPONENTS_NEW_DIR}/shaft_sleeve_01.usd",
        # 原始USD尺寸 0.40x0.40x0.10 -> scale=0.16 后为 64x64x16 mm
        "scale": (0.16, 0.16, 0.16),
        "mass": 0.065,
        # 拉丝黄铜色
        "color": (0.80, 0.63, 0.25),
        "metallic": 0.55,
        "roughness": 0.34,
    },
    "tool1": {
        "usd": f"{COMPONENTS_NEW_DIR}/tool1_01.usd",
        # 原始USD尺寸 0.90x0.60x0.20 -> scale=0.10 后为 90x60x20 mm
        "scale": (0.10, 0.10, 0.10),
        "mass": 0.185,
        # 阳极氧化铜棕色（与上层灰色目标零件形成清晰对比）
        "color": (0.68, 0.37, 0.25),
        "metallic": 0.45,
        "roughness": 0.38,
    },
    "tool2": {
        "usd": f"{COMPONENTS_NEW_DIR}/tool2_01.usd",
        # 原始USD尺寸 0.60x0.60x0.60 -> scale=0.10 后为 60x60x60 mm
        "scale": (0.10, 0.10, 0.10),
        "mass": 0.290,
        # 阳极氧化深军绿/深松石绿（最重，与灰色目标零件区分明显）
        "color": (0.14, 0.28, 0.23),
        "metallic": 0.42,
        "roughness": 0.42,
    },
}


def make_cad_part_cfg(
    prim_name: str,
    part_type: str,
    pos: tuple[float, float, float],
    yaw: float = 0.0,
) -> RigidObjectCfg:
    """Create a RigidObjectCfg for one of the custom industrial CNC parts."""
    spec = PART_SPECS[part_type]
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=pos,
            rot=(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=spec["usd"],
            scale=spec["scale"],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=2,
                max_angular_velocity=500.0,
                max_linear_velocity=500.0,
                max_depenetration_velocity=2.0,
                linear_damping=0.5,
                angular_damping=0.8,
                disable_gravity=False,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=spec["color"],
                metallic=spec["metallic"],
                roughness=spec["roughness"],
            ),
        ),
    )


def make_nut_cfg(name, pos, yaw=0.0, display_only=False):
    """Create an M16 nut for scene visualization."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=pos,
            rot=[
                math.cos(yaw / 2),
                0.0,
                0.0,
                math.sin(yaw / 2),
            ],
        ),
        spawn=UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_nut_m16.usd",

            articulation_props=ArticulationRootPropertiesCfg(
                articulation_enabled=False,
            ),
            scale=(1.0, 1.0, 1.5),#修改规格，长宽高

            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=display_only,
                kinematic_enabled=display_only,
            ),

            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.72, 0.74, 0.78),
                metallic=0.85,
                roughness=0.28,
            ),
        ),
    )



@configclass
class LebaiCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        self.sim.physx.gpu_collision_stack_size = 2**31

        # Aggregate 碰撞对容量
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**22
        # Set Lebai as robot
        self.scene.robot = LEBAI_LM3_LMG90_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Set actions for the specific robot type (Lebai)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["joint_[1-6]"], scale=0.5, use_default_offset=True
        )

        # #这是用原本的manager-based的gripper动作配置，如果用ik的话什么的需要换回来这个版本
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["gripper_r_joint1"],
            open_command_expr={"gripper_r_joint1": 1.0},  #弧度制
            close_command_expr={"gripper_r_joint1": 0.0},
        )

        
        
        
        # Set the body name for the end effector
        self.commands.object_pose.body_name = "gripper_base_link"

        # # Set Cube as object  设置小方块
        # self.scene.object = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Object",
        #     init_state=RigidObjectCfg.InitialStateCfg(pos=[0.4, 0, 0.055], rot=[1, 0, 0, 0]),
        #     spawn=UsdFileCfg(
        #         usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
        #         scale=(0.8, 0.8, 0.8),
        #         rigid_props=RigidBodyPropertiesCfg(
        #             solver_position_iteration_count=16,
        #             solver_velocity_iteration_count=1,
        #             max_angular_velocity=1000.0,
        #             max_linear_velocity=1000.0,
        #             max_depenetration_velocity=5.0,
        #             disable_gravity=False,
        #         ),
        #     ),
        # )

        # # Set M16 Nut as object
        # self.scene.object = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Object",
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.4, 0.0, 0.055],
        #         rot=[1.0, 0.0, 0.0, 0.0],
        #     ),
        #     spawn=UsdFileCfg(
        #         usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_nut_m16.usd",
        #         scale=(1.0, 1.0, 1.5),#修改规格，长宽高

        #         # Disable the articulation root in the original USD
        #         articulation_props=ArticulationRootPropertiesCfg(
        #             articulation_enabled=False,
        #         ),

        #         rigid_props=RigidBodyPropertiesCfg(
        #             solver_position_iteration_count=16,
        #             solver_velocity_iteration_count=1,
        #             max_angular_velocity=1000.0,
        #             max_linear_velocity=1000.0,
        #             max_depenetration_velocity=5.0,
        #             disable_gravity=False,
        #         ),
        #         # visual_material=sim_utils.PreviewSurfaceCfg(
        #         #     diffuse_color=(0.75, 0.75, 0.78),
        #         # ),
        #     ),
        # )


        # Main target nut: dynamically simulated
        # self.scene.object = make_nut_cfg(
        #     "Object",
        #     [0.40, 0.0, 0.055],
        #     yaw=0.0,
        #     display_only=False,
        # )

        # # Additional nuts: visualization only
        # self.scene.nut_01 = make_nut_cfg(
        #     "Nut_01", [0.32, -0.10, 0.055], yaw=-0.4,# display_only=True
        # )

        # self.scene.nut_02 = make_nut_cfg(
        #     "Nut_02", [0.40, -0.10, 0.055], yaw=0.3, #display_only=True
        # )

        # self.scene.nut_03 = make_nut_cfg(
        #     "Nut_03", [0.48, -0.10, 0.055], yaw=0.8, #display_only=True
        # )

        # self.scene.nut_04 = make_nut_cfg(
        #     "Nut_04", [0.32, 0.10, 0.055], yaw=1.1, #display_only=True
        # )

        # self.scene.nut_05 = make_nut_cfg(
        #     "Nut_05", [0.48, 0.10, 0.055], yaw=-0.7, #display_only=True
        # )
        
        # =====================================================================
        # 五类自建CAD零件重复混料微堆叠场景（共15件：每类各3件）
        #   - self.scene.object       : 指定抓取目标 nut18_1（位于上层微堆叠位）
        #   - self.scene.clutter_parts: 其余14件混料零件（含2件干扰nut18_1 + 3件shaft + 3件shaft_sleeve + 3件tool1 + 3件tool2）
        # 每次 reset 由 mdp.reset_micro_stacked_parts 统一随机生成1-2层自然微堆叠布局
        # =====================================================================
        self.scene.object = make_cad_part_cfg(
            prim_name="Object",
            part_type="nut18",
            pos=(0.400, -0.005, 0.038),
            yaw=0.0,
        )

        self.scene.clutter_parts = RigidObjectCollectionCfg(
            rigid_objects={
                # --- Layer 1: 底层10件紧致排布 ---
                "tool1_01": make_cad_part_cfg("Clutter_Tool1_01", "tool1", (0.400, -0.005, 0.012), yaw=0.0),
                "tool1_02": make_cad_part_cfg("Clutter_Tool1_02", "tool1", (0.385, 0.078, 0.012), yaw=0.0),
                "tool1_03": make_cad_part_cfg("Clutter_Tool1_03", "tool1", (0.415, -0.088, 0.012), yaw=0.0),
                "shaft_sleeve_01": make_cad_part_cfg("Clutter_Sleeve_01", "shaft_sleeve", (0.482, 0.066, 0.010), yaw=0.2),
                "shaft_sleeve_02": make_cad_part_cfg("Clutter_Sleeve_02", "shaft_sleeve", (0.314, -0.005, 0.010), yaw=-0.4),
                "shaft_01": make_cad_part_cfg("Clutter_Shaft_01", "shaft", (0.475, -0.010, 0.022), yaw=0.5),
                "shaft_02": make_cad_part_cfg("Clutter_Shaft_02", "shaft", (0.308, 0.082, 0.022), yaw=-0.8),
                "tool2_01": make_cad_part_cfg("Clutter_Tool2_01", "tool2", (0.315, -0.085, 0.032), yaw=0.3),
                "tool2_02": make_cad_part_cfg("Clutter_Tool2_02", "tool2", (0.508, -0.078, 0.032), yaw=-0.6),
                "nut18_clutter_01": make_cad_part_cfg("Clutter_Nut18_01", "nut18", (0.412, 0.138, 0.017), yaw=0.4),
                # --- Layer 2: 上层4件微堆叠干扰零件（与目标 Object 共组成5件上层微堆叠） ---
                "nut18_clutter_02": make_cad_part_cfg("Clutter_Nut18_02", "nut18", (0.385, 0.078, 0.038), yaw=-0.5),
                "shaft_sleeve_03": make_cad_part_cfg("Clutter_Sleeve_03", "shaft_sleeve", (0.415, -0.088, 0.032), yaw=0.7),
                "shaft_03": make_cad_part_cfg("Clutter_Shaft_03", "shaft", (0.482, 0.066, 0.040), yaw=-0.2),
                "tool2_03": make_cad_part_cfg("Clutter_Tool2_03", "tool2", (0.314, -0.005, 0.050), yaw=0.9),
            }
        )


        # Listens to the required transforms
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/lebai_lm3/base_link",   #这两个link不是很确定
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/lmg90_gripper_inertial_stable/gripper/gripper_base_link",
                    name="end_effector",
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, 0.21],
                    ),
                ),
            ],
        )


# @configclass
# class LebaiCubeLiftEnvCfg_PLAY(LebaiCubeLiftEnvCfg):
#     def __post_init__(self):
#         # post init of parent
#         super().__post_init__()
#         # make a smaller scene for play
#         self.scene.num_envs = 50
#         self.scene.env_spacing = 2.5
#         # disable randomization for play
#         self.observations.policy.enable_corruption = False
