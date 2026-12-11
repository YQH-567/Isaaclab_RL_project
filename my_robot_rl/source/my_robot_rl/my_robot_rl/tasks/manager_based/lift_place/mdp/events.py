# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reset events for multi-part micro-stacked industrial grasping scenes."""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject, RigidObjectCollection
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two (..., 4) quaternions in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _euler_xyz_to_quat_wxyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Convert XYZ Euler angles (radians) to (w, x, y, z) quaternions."""
    cr = torch.cos(0.5 * roll)
    sr = torch.sin(0.5 * roll)
    cp = torch.cos(0.5 * pitch)
    sp = torch.sin(0.5 * pitch)
    cy = torch.cos(0.5 * yaw)
    sy = torch.sin(0.5 * yaw)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack((w, x, y, z), dim=-1)


def reset_micro_stacked_parts(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pile_center: tuple[float, float] = (0.40, 0.02),
    center_jitter: tuple[float, float] = (0.02, 0.03),
    global_yaw_range: tuple[float, float] = (-0.30, 0.30),
    slot_xy_jitter: float = 0.005,
    upper_xy_jitter: float = 0.008,
    target_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    clutter_cfg: SceneEntityCfg = SceneEntityCfg("clutter_parts"),
):
    """Reset the target nut18_1 and 14 repeated clutter parts into a physically settled 2-layer micro-stack.

    All 5 SolidWorks-exported USD parts were authored Y-up (with xformOp:rotateX:unitsResolve=90 on the
    rigid body prim). Writing root poses directly to PhysX overwrites that xformOp, so we compose a base
    Rx(+90 deg) rotation into every flat-resting part quaternion before applying world-Z yaw and tilt.

    The supply zone contains 15 parts total (3 instances of each of the 5 CAD parts):
      - Layer 1 (10 parts on tabletop): 3 tool1, 2 shaft_sleeve, 2 shaft, 2 tool2, 1 distractor nut18_1
      - Layer 2 (5 micro-stacked upper parts resting atop / bridging Layer 1):
          1 target nut18_1 (`object`), 1 distractor nut18_1, 1 shaft, 1 shaft_sleeve, 1 tool2
    """
    if env_ids is None or len(env_ids) == 0:
        return

    device = env.device
    num_resets = len(env_ids)

    target_obj: RigidObject = env.scene[target_cfg.name]
    clutter_col: RigidObjectCollection | None = (
        env.scene[clutter_cfg.name] if clutter_cfg.name in env.scene.keys() else None
    )

    # Half-heights (m) in world Z-up frame (after Rx(+90 deg) converts SolidWorks Y-up -> Z-up):
    #   nut18_1 (scale 0.20): 36 x 41.6 x 30 mm  -> half_z = 0.015
    #   shaft_01 (scale 0.10): 40 x 40 x 40 mm   -> half_z = 0.020
    #   shaft_sleeve_01 (scale 0.16): 64 x 64 x 16 mm -> half_z = 0.008
    #   tool1_01 (scale 0.10): 90 x 60 x 20 mm   -> half_z = 0.010
    #   tool2_01 (scale 0.10): 60 x 60 x 60 mm   -> half_z = 0.030
    half_z_map = {
        "nut": 0.015,
        "shaft": 0.020,
        "sleeve": 0.008,
        "tool1": 0.010,
        "tool2": 0.030,
    }

    # Base quaternion Rx(+90 deg) that maps SolidWorks Y-up -> world Z-up
    s2 = math.sqrt(0.5)
    quat_rx90 = torch.tensor([s2, s2, 0.0, 0.0], device=device).expand(num_resets, 4)
    quat_ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).expand(num_resets, 4)

    # Global pile translation + mild rotation per environment
    cx = pile_center[0] + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * center_jitter[0]
    cy = pile_center[1] + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * center_jitter[1]
    pile_yaw = global_yaw_range[0] + torch.rand(num_resets, device=device) * (global_yaw_range[1] - global_yaw_range[0])
    cos_p = torch.cos(pile_yaw)
    sin_p = torch.sin(pile_yaw)

    def local_to_env_xy(u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = cx + cos_p * u - sin_p * v
        y = cy + sin_p * u + cos_p * v
        return x, y

    env_origins = env.scene.env_origins[env_ids]

    def build_pose(
        u: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor,
        yaw_local: torch.Tensor,
        tilt_std: float = 0.0,
        flat_z_up: bool = True,
    ) -> torch.Tensor:
        x, y = local_to_env_xy(u, v)
        pos_w = torch.stack((x, y, z), dim=-1) + env_origins
        if tilt_std > 0.0:
            roll = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * tilt_std
            pitch = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * tilt_std
        else:
            roll = torch.zeros(num_resets, device=device)
            pitch = torch.zeros(num_resets, device=device)
        q_world = _euler_xyz_to_quat_wxyz(roll, pitch, pile_yaw + yaw_local)
        q_base = quat_rx90 if flat_z_up else quat_ident
        quat_w = _quat_mul_wxyz(q_world, q_base)
        return torch.cat((pos_w, quat_w), dim=-1)

    # ------------------------------------------------------------------
    # Layer 1: 10 bottom parts tightly packed on tabletop (no initial penetration)
    # (name, u, v, half_z, base_yaw, yaw_span, flat_z_up)
    # ------------------------------------------------------------------
    layer1_specs = [
        # Three flat-lying tool1 brackets (90x60x20 mm) forming primary micro-stack supports
        ("tool1_01", 0.000, -0.015, half_z_map["tool1"], 0.0, 0.18, True),
        ("tool1_02", -0.012, 0.056, half_z_map["tool1"], 0.0, 0.18, True),
        ("tool1_03", 0.014, -0.088, half_z_map["tool1"], 0.0, 0.18, True),
        # Two flat-lying brass shaft_sleeve rings (64x64x16 mm) forming secondary supports
        ("shaft_sleeve_01", 0.080, 0.044, half_z_map["sleeve"], 0.0, math.pi, True),
        ("shaft_sleeve_02", -0.084, -0.018, half_z_map["sleeve"], 0.0, math.pi, True),
        # Compact surrounding parts: 1 upright shaft, 1 sideways shaft, 2 tool2 hubs, 1 distractor nut18
        ("shaft_01", 0.074, -0.025, half_z_map["shaft"], 0.0, math.pi, True),
        ("shaft_02", -0.088, 0.056, half_z_map["shaft"], 0.0, math.pi, False),   # 侧躺圆柱轴，增强自然杂乱感
        ("tool2_01", -0.084, -0.095, half_z_map["tool2"], 0.0, math.pi, True),
        ("tool2_02", 0.102, -0.086, half_z_map["tool2"], 0.0, math.pi, False),   # 侧躺阶梯件
        ("nut18_clutter_01", 0.016, 0.114, half_z_map["nut"], 0.0, math.pi, True),
    ]

    # ------------------------------------------------------------------
    # Layer 2: 5 micro-stacked upper slots sitting atop / bridging Layer 1
    # (u, v, support_top_z)
    # ------------------------------------------------------------------
    upper_slots = torch.tensor(
        [
            [0.000, -0.015, 0.020],   # U0: atop tool1_01 (center)
            [-0.012, 0.056, 0.020],   # U1: atop tool1_02 (upper-left)
            [0.014, -0.088, 0.020],   # U2: atop tool1_03 (lower-center)
            [0.080, 0.044, 0.016],    # U3: atop shaft_sleeve_01 (right-back)
            [-0.084, -0.018, 0.016],  # U4: atop shaft_sleeve_02 (left-front)
        ],
        device=device,
        dtype=torch.float32,
    )

    # Randomly assign target nut18_1 to one of the 3 tool1 micro-stack slots (U0, U1, U2)
    target_slot_idx = torch.randint(0, 3, (num_resets,), device=device)
    other_u_idx_a = (target_slot_idx + 1) % 3
    other_u_idx_b = (target_slot_idx + 2) % 3
    slot_u3 = torch.full((num_resets,), 3, device=device, dtype=torch.long)
    slot_u4 = torch.full((num_resets,), 4, device=device, dtype=torch.long)

    swap_12 = torch.rand(num_resets, device=device) > 0.5
    clutter_upper_slot_a = torch.where(swap_12, other_u_idx_b, other_u_idx_a)
    clutter_upper_slot_b = torch.where(swap_12, other_u_idx_a, other_u_idx_b)

    swap_34 = torch.rand(num_resets, device=device) > 0.5
    clutter_upper_slot_c = torch.where(swap_34, slot_u4, slot_u3)
    clutter_upper_slot_d = torch.where(swap_34, slot_u3, slot_u4)

    # ------------------------------------------------------------------
    # 1. Target nut18_1 (`scene["object"]`) micro-stacked atop flat tool1 bracket
    # ------------------------------------------------------------------
    t_slot = upper_slots[target_slot_idx]
    t_u = t_slot[:, 0] + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * upper_xy_jitter
    t_v = t_slot[:, 1] + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * upper_xy_jitter
    t_z = t_slot[:, 2] + half_z_map["nut"] + 0.003
    t_yaw = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * math.pi
    target_pose = build_pose(t_u, t_v, t_z, t_yaw, tilt_std=0.04, flat_z_up=True)
    target_vel = torch.zeros((num_resets, 6), device=device)
    target_obj.write_root_pose_to_sim(target_pose, env_ids=env_ids)
    target_obj.write_root_velocity_to_sim(target_vel, env_ids=env_ids)

    # ------------------------------------------------------------------
    # 2. Clutter parts (`scene["clutter_parts"]`) — 14 parts across 5 CAD types
    # ------------------------------------------------------------------
    if clutter_col is None:
        return

    name_to_idx = {name: i for i, name in enumerate(clutter_col.object_names)}
    num_clutter = clutter_col.num_objects
    clutter_poses = torch.zeros((num_resets, num_clutter, 7), device=device)
    clutter_poses[..., 3] = 1.0
    clutter_vels = torch.zeros((num_resets, num_clutter, 6), device=device)

    for name, u0, v0, hz, base_yaw, yaw_span, flat_up in layer1_specs:
        if name not in name_to_idx:
            continue
        idx = name_to_idx[name]
        u = torch.full((num_resets,), u0, device=device) + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * slot_xy_jitter
        v = torch.full((num_resets,), v0, device=device) + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * slot_xy_jitter
        z = torch.full((num_resets,), hz + 0.002, device=device)
        yaw = base_yaw + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * yaw_span
        clutter_poses[:, idx, :] = build_pose(u, v, z, yaw, tilt_std=0.0, flat_z_up=flat_up)

    # Layer 2 upper micro-stacked clutter parts (4 parts resting on / bridging Layer 1)
    # Give shaft_sleeve_03 a 14 mm offset so it visibly leans obliquely across the bracket edge!
    upper_clutter_specs = [
        ("nut18_clutter_02", clutter_upper_slot_a, half_z_map["nut"], upper_xy_jitter, 0.05, True),
        ("shaft_sleeve_03", clutter_upper_slot_b, half_z_map["sleeve"], 0.014, 0.08, True),
        ("shaft_03", clutter_upper_slot_c, half_z_map["shaft"], 0.006, 0.04, True),
        ("tool2_03", clutter_upper_slot_d, half_z_map["tool2"], 0.005, 0.03, True),
    ]
    for name, slot_indices, hz, xy_jit, tilt, flat_up in upper_clutter_specs:
        if name not in name_to_idx:
            continue
        idx = name_to_idx[name]
        s = upper_slots[slot_indices]
        u = s[:, 0] + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * xy_jit
        v = s[:, 1] + (torch.rand(num_resets, device=device) * 2.0 - 1.0) * xy_jit
        z = s[:, 2] + hz + 0.003
        yaw = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * math.pi
        clutter_poses[:, idx, :] = build_pose(u, v, z, yaw, tilt_std=tilt, flat_z_up=flat_up)

    clutter_col.write_object_pose_to_sim(clutter_poses, env_ids=env_ids)
    clutter_col.write_object_velocity_to_sim(clutter_vels, env_ids=env_ids)


def apply_cnc_part_masses(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    target_mass: float = 0.035,
    clutter_mass_by_prefix: dict[str, float] | None = None,
    target_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    clutter_cfg: SceneEntityCfg = SceneEntityCfg("clutter_parts"),
):
    """Apply realistic differentiated masses (and proportionally scaled inertias) to all CNC parts in PhysX.

    Because SolidWorks-exported USD meshes may not carry a pre-authored UsdPhysics.MassAPI on the wrapper prim,
    setting masses directly on the PhysX rigid-body views at startup guarantees accurate mass differentiation
    across part classes without USD schema warnings.
    """
    if clutter_mass_by_prefix is None:
        clutter_mass_by_prefix = {
            "nut18": 0.040,
            "shaft_sleeve": 0.065,
            "shaft_": 0.115,
            "tool1": 0.185,
            "tool2": 0.290,
        }

    # 1. Target part (grey nut18_1)
    target_obj: RigidObject = env.scene[target_cfg.name]
    cur_masses = target_obj.root_physx_view.get_masses()
    cur_inertias = target_obj.root_physx_view.get_inertias()
    all_env_cpu = torch.arange(env.num_envs, dtype=torch.int32, device="cpu")
    new_masses = torch.full_like(cur_masses, float(target_mass))
    ratio = new_masses / cur_masses.clamp_min(1e-6)
    new_inertias = cur_inertias * ratio.reshape(-1, 1)
    target_obj.root_physx_view.set_masses(new_masses, all_env_cpu)
    target_obj.root_physx_view.set_inertias(new_inertias, all_env_cpu)

    # 2. Clutter CNC parts collection (differentiated mass per part class)
    if clutter_cfg.name not in env.scene.keys():
        return
    clutter_col: RigidObjectCollection = env.scene[clutter_cfg.name]
    c_masses = clutter_col.root_physx_view.get_masses()      # shape (num_objects * num_envs, 1)
    c_inertias = clutter_col.root_physx_view.get_inertias()  # shape (num_objects * num_envs, 9)
    num_objs = clutter_col.num_objects
    c_masses_view = c_masses.clone().reshape(num_objs, env.num_envs, 1)
    orig_masses_view = c_masses.reshape(num_objs, env.num_envs, 1)

    for obj_i, obj_name in enumerate(clutter_col.object_names):
        assigned = 0.080
        # Match more specific prefix first (shaft_sleeve before shaft_)
        for pref, m_val in clutter_mass_by_prefix.items():
            if obj_name.startswith(pref):
                assigned = m_val
                break
        c_masses_view[obj_i, :, 0] = float(assigned)

    c_ratio = c_masses_view / orig_masses_view.clamp_min(1e-6)
    new_c_masses = c_masses_view.reshape_as(c_masses)
    new_c_inertias = (c_inertias.reshape(num_objs, env.num_envs, 9) * c_ratio).reshape_as(c_inertias)
    all_view_cpu = torch.arange(num_objs * env.num_envs, dtype=torch.int32, device="cpu")
    clutter_col.root_physx_view.set_masses(new_c_masses, all_view_cpu)
    clutter_col.root_physx_view.set_inertias(new_c_inertias, all_view_cpu)
