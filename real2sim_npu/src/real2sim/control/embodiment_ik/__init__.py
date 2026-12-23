"""Per-embodiment IK and manipulation primitive library for Real2Sim v6.

Provides dedicated, ergonomically constrained IK and motor control classes for each robot family:
  - Unitree G1 Humanoid (Dex1 parallel grippers & Dex3 5-finger hands)
  - Franka Panda 7-DOF
  - Piper 6-DOF & SO-101 5-DOF tabletop arms
  - Fixed Dual-Arm Tabletop (ALOHA / VX300s / bimanual)
"""
from .base import (
    EmbodimentFamily,
    EmbodimentSpec,
    IKResult,
    BaseEmbodimentController,
    detect_embodiment,
    smoothstep5,
    rot_error_vec,
    approach_axis_error,
    check_main_cam_occlusion,
)
from .g1_humanoid import G1HumanoidController
from .franka_panda import FrankaPandaController
from .six_dof_arm import SixDofArmController
from .dual_arm import DualArmTabletopController
from .registry import load_embodiment_controller

__all__ = [
    "EmbodimentFamily",
    "EmbodimentSpec",
    "IKResult",
    "BaseEmbodimentController",
    "detect_embodiment",
    "smoothstep5",
    "rot_error_vec",
    "approach_axis_error",
    "check_main_cam_occlusion",
    "G1HumanoidController",
    "FrankaPandaController",
    "SixDofArmController",
    "DualArmTabletopController",
    "load_embodiment_controller",
]
