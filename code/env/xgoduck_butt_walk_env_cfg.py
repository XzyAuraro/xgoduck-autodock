"""XGO Duck *butt walk* task — seated locomotion for autonomous charging (MicroDock v2/v3).

Ported from Vottivott/microduck-playground (Mjlab-ButtWalk-Flat-MicroDuck, Apache-2.0)
onto the domestic Luwu Dynamics XGO Duck platform:
  - Robot: XGODUCK_SITSTAND_ROBOT_CFG (robot_allcollisions_backlash.xml, HLS1910 BAM
    1910_m6.json, +-1.5 deg serial gear play, 7.4-8.0 V sag, 0-30 ms delay).
  - Exact CAD V5 rear protective enclosure (+22 g, 2-part convex collision, exact
    parallel-axis inertia) via v5_enclosure.py (enabled by default).
  - Measured XGO Duck seated height band (official xgoduck_sitstand.onnx + V5 shell
    settles at trunk_z = 89.3 mm vs standing 136.8 mm):
      SEATED_Z = 0.093 m, SEATED_Z_SOFT = 0.108 m, SEATED_Z_MAX = 0.120 m.
  - Frictional seat contacts (condim=3, priority=1) on all collision geoms including
    trunk_collision and trunk_v5_upper/lower_collision, with seat friction curriculum
    ramping from slippery (0.05-0.25) to smooth-tile/PLA range (0.20-0.80).
  - Undocking magnetic latch & hood ceiling/yaw-stop forces anchored to XGO Duck's
    rear V5 shell frame: PORT_B = (-0.063, 0.0, -0.012), TOP_B = (-0.038, 0.0, +0.0177).
  - Same 61D obs -> 14D action 50 Hz interface as official v0.3.10 runtime (policy.py).
"""
from copy import deepcopy
from dataclasses import replace
import math
import os
from pathlib import Path
import sys

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_GETUP_COLLISION,
    XGODUCK_SIT_Z,
    XGODUCK_SITSTAND_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    SITTING_TARGET_OVERRIDES,
    _LEG_JOINTS,
    MicroduckSitStandRlCfg,
    make_microduck_sitstand_env_cfg,
)
from mjlab_microduck.tasks.xgoduck_physics import configure_xgoduck_physics


def _env_opt(name: str, default: str) -> str:
    """Read XGODUCK_BW_<name> with fallback to MICRODUCK_BW_<name>."""
    return os.environ.get(f"XGODUCK_BW_{name}", os.environ.get(f"MICRODUCK_BW_{name}", default))


def _resolve_project_root() -> Path:
    if os.environ.get("XGO_ROOT"):
        return Path(os.environ["XGO_ROOT"])
    # .../code/official_rl/src/mjlab_microduck/tasks/xgoduck_butt_walk_env_cfg.py -> parents[4]
    return Path(__file__).resolve().parents[4]


EPISODE_LENGTH_S = 12.0

# Trunk-frame velocity command ranges (biased backward for docking).
LIN_VEL_X_RANGE = (-0.10, 0.06)
LIN_VEL_Y_RANGE = (-0.01, 0.01)
ANG_VEL_Z_RANGE = (-0.30, 0.30)
ZERO_COMMAND_FRAC = 0.20
COMMAND_RESAMPLE_S = (2.5, 6.0)

# Measured XGO Duck + V5 enclosure seated band (official sitstand settles at 89.3 mm; standing 136.8 mm).
SEATED_Z = 0.093
SEATED_Z_SOFT = 0.108
SEATED_Z_MAX = 0.120
SIT_RESET_Z_MIN = XGODUCK_SIT_Z         # 0.085868 m
SIT_RESET_Z_MAX = XGODUCK_SIT_Z + 0.014 # 0.099868 m

TRACK_LIN_STD = 0.04   # m/s: sharp gradient at ~0.05 m/s docking speeds
TRACK_ANG_STD = 0.25   # rad/s

_HIP_JOINTS = ("left_hip_roll", "left_hip_yaw", "right_hip_roll", "right_hip_yaw")
_LEG_ACTUATORS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
_OWN_CURRICULA = ("seat_friction_range", "undock_magnet", "leg_torques_weight")


def _attach_v5_shell(robot_cfg, root_dir: Path):
    """Attach exact CAD-aligned V5 rear protective enclosure if assets are present."""
    code_dir = str(root_dir / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import v5_enclosure
    v5_enclosure.patch_robot_cfg_with_v5_enclosure(
        robot_cfg,
        root_dir,
        shell_mass_kg=float(_env_opt("SHELL_MASS_KG", str(v5_enclosure.ENCLOSURE_DEFAULT_MASS_KG))),
        extra_rear_mass_kg=float(_env_opt("EXTRA_REAR_MASS_KG", "0.0")),
    )


def make_xgoduck_butt_walk_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create domestic XGO Duck seated docking/undocking environment configuration."""
    use_v5_shell = _env_opt("V5_SHELL", "1") != "0"
    straight_frac = float(_env_opt("STRAIGHT", "0.30"))
    yaw_l1_weight = float(_env_opt("YAW_L1", "1.0"))
    seat_mu_range = tuple(float(v) for v in _env_opt("SEAT_MU", "0.20,0.80").split(","))
    enable_mu_curr = _env_opt("MU_CURRICULUM", "1") != "0"
    enable_progress = _env_opt("PROGRESS", "1") != "0"
    enable_upright = _env_opt("UPRIGHT", "1") != "0"
    upright_std = float(_env_opt("UPRIGHT_STD", "0.07"))
    upright_weight = float(_env_opt("UPRIGHT_WEIGHT", "1.5"))
    tilt_l1_weight = float(_env_opt("TILT_L1", "0.0"))
    pitch_target_deg = float(_env_opt("PITCH_TARGET", "3.0"))
    pitch_l1_weight = float(_env_opt("PITCH_L1", "0.0"))
    rest_pitch_weight = float(_env_opt("REST_PITCH", "0.0"))
    head_l1_weight = float(_env_opt("HEAD_L1", "5.0"))
    head_max_err = float(_env_opt("HEAD_TERM", "0.8"))
    hip_limit_weight = float(_env_opt("HIP_LIMIT", "3.0"))
    hip_limit_margin = float(_env_opt("HIP_LIMIT_MARGIN", "0.15"))
    leg_torque_raw = _env_opt("TORQUE", "")
    leg_torque_stages = [tuple(float(v) for v in s.split(":")) for s in leg_torque_raw.split(",") if s]

    undock_prob = float(_env_opt("UNDOCK", "0.0"))
    undock_f_stages = [
        (int(it), tuple(float(v) for v in rng.split("-")))
        for it, rng in (
            s.split(":")
            for s in _env_opt("UNDOCK_F", "0:0.5-1.5,400:0.5-2.5,800:1-3.5,1200:1.5-4.5,1600:2-6").split(",")
        )
    ]
    undock_vx_range = tuple(float(v) for v in _env_opt("UNDOCK_VX", "0.03,0.06").split(","))
    undock_cmd_s = float(_env_opt("UNDOCK_CMD_S", "5.0"))
    undock_progress_weight = float(_env_opt("UNDOCK_PROGRESS", "1.0"))
    undock_critic = _env_opt("UNDOCK_CRITIC", "1") != "0"
    undock_yaw_k = float(_env_opt("UNDOCK_YAW_K", "2.0"))
    curriculum_cap = int(_env_opt("CURRICULUM_CAP", "1499"))

    seat_mu_stages = (
        (0, (0.05, 0.25)),
        (400, (0.15, 0.45)),
        (900, (0.25, 0.70)),
        (1500, seat_mu_range),
    )

    cfg = make_microduck_sitstand_env_cfg(play=play, rough=rough)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Build XGO Duck full-collision backlash robot + optional exact CAD V5 enclosure.
    robot_cfg = deepcopy(XGODUCK_SITSTAND_ROBOT_CFG)
    robot_cfg.collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    if use_v5_shell:
        _attach_v5_shell(robot_cfg, _resolve_project_root())

    # CRITICAL: Enable frictional sliding (condim=3, priority=1) on all seat/body geoms
    # while keeping XGODUCK_GETUP_COLLISION contype/conaffinity masks (no fake self-collisions).
    seated_col = deepcopy(robot_cfg.collisions[0])
    seated_col.geom_names_expr = tuple(seated_col.geom_names_expr)
    feet_pat = r"^(left|right)_foot_collision$"
    seated_col.condim = {feet_pat: 3, r".*_collision": 3}
    seated_col.priority = {feet_pat: 1, r".*_collision": 1}
    seated_col.friction = {feet_pat: (1.0,), r".*_collision": (sum(seat_mu_range) / 2.0,)}
    robot_cfg.collisions = (seated_col,)
    cfg.scene.entities = {"robot": robot_cfg}

    # Seat friction randomization (all non-foot collision geoms including trunk + V5 shell).
    cfg.events["seat_friction"] = EventTermCfg(
        mode="reset",
        func=dr.geom_friction,
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(r"^(?!(left|right)_foot_collision$).*_collision$",)),
            "operation": "abs",
            "ranges": seat_mu_stages[0][1] if (enable_mu_curr and not play) else seat_mu_range,
            "shared_random": True,
        },
    )
    if enable_mu_curr and not play:
        cfg.curriculum["seat_friction_range"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={
                "event_name": "seat_friction",
                "param_stages": [{"step": it * 24, "params": {"ranges": rng}} for it, rng in seat_mu_stages],
            },
        )

    # XgoDuck neck pitch HOME is +20 deg, upper stop +60 deg: cap positive commands at +36 deg.
    if "head_pose_range" in cfg.curriculum:
        for stage in cfg.curriculum["head_pose_range"].params["range_stages"]:
            ranges = list(stage["ranges"])
            lo, hi = ranges[0]
            ranges[0] = (lo, min(hi, math.radians(36)))
            stage["ranges"] = tuple(ranges)

    # Replace SitStand posture command with trunk-frame velocity twist on the same slot (61D parity).
    sit_cmd = cfg.commands["twist"]
    straight_kw = dict(rel_straight_envs=straight_frac) if (straight_frac > 0 and not play) else {}
    cfg.commands["twist"] = (microduck_mdp.VelocityCommandCommandOnlyCfg if straight_kw else UniformVelocityCommandCfg)(
        **straight_kw,
        entity_name=sit_cmd.entity_name,
        resampling_time_range=COMMAND_RESAMPLE_S,
        rel_standing_envs=ZERO_COMMAND_FRAC,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
        heading_command=False,
        debug_vis=play,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=LIN_VEL_X_RANGE,
            lin_vel_y=LIN_VEL_Y_RANGE,
            ang_vel_z=ANG_VEL_Z_RANGE,
            heading=None,
        ),
    )

    # Drop SitStand posture-flag terms.
    for name in (
        "posture_pose_legs", "posture_pose_l1", "posture_height", "posture_height_sharp",
        "posture_height_l1", "rise_bootstrap", "posture_stillness", "posture_composite",
        "upright_while_tall", "neck_strain_leaned",
    ):
        cfg.rewards.pop(name, None)
    for name in ("seated_head_jerk", "seated_tip"):
        cfg.events.pop(name, None)
    for name in ("seated_head_jerk_prob", "seated_tip_range"):
        cfg.curriculum.pop(name, None)

    # Task rewards: track seated twist + linear progress + stay in XGO Duck seated band.
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
        func=mdp.track_linear_velocity, weight=3.0, params={"command_name": "twist", "std": TRACK_LIN_STD},
    )
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=mdp.track_angular_velocity, weight=1.5, params={"command_name": "twist", "std": TRACK_ANG_STD},
    )
    if enable_progress:
        cfg.rewards["progress_lin"] = RewardTermCfg(
            func=microduck_mdp.command_progress, weight=2.0,
            params={"command_name": "twist", "axis": "lin_x", "min_cmd": 0.01},
        )
        cfg.rewards["progress_ang"] = RewardTermCfg(
            func=microduck_mdp.command_progress, weight=1.0,
            params={"command_name": "twist", "axis": "ang_z", "min_cmd": 0.05},
        )
    if yaw_l1_weight > 0:
        cfg.rewards["yaw_rate_l1"] = RewardTermCfg(
            func=microduck_mdp.yaw_rate_error_l1, weight=yaw_l1_weight, params={"command_name": "twist"},
        )
    cfg.rewards["still_at_zero_command"] = RewardTermCfg(
        func=microduck_mdp.stillness_at_zero_command, weight=1.0,
        params={"command_name": "twist", "command_threshold": 0.01, "vel_std": 0.03},
    )
    cfg.rewards["seated_height"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian, weight=1.0,
        params={"target_height": SEATED_Z, "std": 0.02},
    )
    cfg.rewards["seated_height_cap"] = RewardTermCfg(
        func=microduck_mdp.height_above_l1_penalty, weight=20.0,
        params={"max_height": SEATED_Z_SOFT},
    )
    cfg.rewards["seated_leg_pose"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match, weight=0.5,
        params={"std": 0.6, "joint_indices": _LEG_JOINTS, "target_overrides": SITTING_TARGET_OVERRIDES},
    )
    if enable_upright:
        cfg.rewards["seated_upright"] = RewardTermCfg(
            func=mdp.upright, weight=upright_weight,
            params={"std": upright_std, "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
        )
    if tilt_l1_weight > 0:
        cfg.rewards["tilt_l1"] = RewardTermCfg(func=microduck_mdp.tilt_l1, weight=tilt_l1_weight)
    if pitch_l1_weight > 0:
        cfg.rewards["pitch_target_l1"] = RewardTermCfg(
            func=microduck_mdp.pitch_target_l1, weight=pitch_l1_weight, params={"target_deg": pitch_target_deg},
        )
    if rest_pitch_weight > 0:
        cfg.rewards["rest_pitch_l1"] = RewardTermCfg(
            func=microduck_mdp.rest_pitch_l1, weight=rest_pitch_weight,
            params={"target_deg": pitch_target_deg, "command_name": "twist"},
        )

    cfg.rewards["head_pose_tracking"].params.update({"fine_std": 0.15, "fine_weight": 0.5})
    cfg.rewards["head_pose_tracking"].weight = 1.5
    if head_l1_weight > 0:
        cfg.rewards["head_pose_l1"] = RewardTermCfg(
            func=microduck_mdp.head_pose_l1, weight=head_l1_weight, params={"command_name": "head_pose"},
        )

    # Keep hip roll/yaw off mechanical hard stops (prevents ~18 W continuous stall heating).
    if hip_limit_weight > 0:
        cfg.rewards["hip_limit_proximity"] = RewardTermCfg(
            func=microduck_mdp.joint_pos_limit_proximity, weight=-hip_limit_weight,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_JOINTS), "margin": hip_limit_margin},
        )
    if leg_torque_stages:
        first_it, first_w = leg_torque_stages[0]
        cfg.rewards["leg_torques"] = RewardTermCfg(
            func=mdp.joint_torques_l2, weight=-first_w if first_it == 0 else 0.0,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=_LEG_ACTUATORS)},
        )
        cfg.curriculum["leg_torques_weight"] = CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "leg_torques",
                "weight_stages": [{"step": int(it) * 24, "weight": -w} for it, w in leg_torque_stages],
            },
        )

    # Undocking against XGO Duck rear V5 magnetic connector & floating hood.
    if undock_prob > 0:
        cfg.events["undock_reset"] = EventTermCfg(
            mode="reset",
            func=microduck_mdp.undock_reset,
            params={
                "prob": undock_prob,
                "fmax_range": undock_f_stages[0][1],
                "vx_range": undock_vx_range,
                "cmd_s": undock_cmd_s,
            },
        )
        cfg.events["undock_forces"] = EventTermCfg(
            mode="step",
            func=microduck_mdp.undock_forces,
            params={
                "command_name": "twist",
                "k_yaw": undock_yaw_k,
                "port_b": microduck_mdp.XGODUCK_UNDOCK_PORT_B,
                "top_b": microduck_mdp.XGODUCK_UNDOCK_TOP_B,
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            },
        )
        if undock_progress_weight > 0:
            cfg.rewards["undock_progress"] = RewardTermCfg(
                func=microduck_mdp.undock_progress, weight=undock_progress_weight,
            )
        if undock_critic:
            cfg.observations["critic"].terms["undock"] = ObservationTermCfg(func=microduck_mdp.undock_critic_obs)
        cfg.curriculum["undock_magnet"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={
                "event_name": "undock_reset",
                "param_stages": [{"step": it * 24, "params": {"fmax_range": rng}} for it, rng in undock_f_stages],
            },
        )

    # Terminations.
    cfg.terminations["stood_up"] = TerminationTermCfg(
        func=microduck_mdp.root_height_above, params={"max_height": SEATED_Z_MAX},
    )
    if head_max_err > 0:
        cfg.terminations["head_off_command"] = TerminationTermCfg(
            func=microduck_mdp.head_off_command,
            params={"max_error": head_max_err, "command_name": "head_pose"},
        )
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)},
    )

    # Resets: always start seated in XGO Duck's measured seated height band.
    cfg.events["reset_base"].params["pose_range"]["z"] = (SIT_RESET_Z_MIN, SIT_RESET_Z_MAX)
    gs = cfg.events["set_ground_state"].params
    gs["face_down_prob"] = 0.0
    gs["face_up_prob"] = 0.0
    gs["sitting_prob"] = 1.0
    gs["standing_prob"] = 0.0
    gs["sitting_z_min"] = SIT_RESET_Z_MIN
    gs["sitting_z_max"] = SIT_RESET_Z_MAX

    # Cap inherited SitStand curricula before their iter-1500 hardening jump (prevents collapse).
    if curriculum_cap > 0:
        for name, term in cfg.curriculum.items():
            if name in _OWN_CURRICULA:
                continue
            for k, stages in term.params.items():
                if k.endswith("_stages") and isinstance(stages, list):
                    term.params[k] = [st for st in stages if st["step"] < curriculum_cap * 24]

    if play:
        cfg.events.pop("push_robot", None)
        cfg.curriculum.pop("push_magnitude", None)
        cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
        cfg.commands["head_pose"].zero_command_prob = 1.0
        cfg.curriculum.pop("head_pose_range", None)

    cfg = configure_xgoduck_physics(cfg)
    # Keep foot soles realistically grippier than the sliding plastic seat shell
    # (covering smooth porcelain tile rubber soles ~0.45 up to desk/mat ~1.30).
    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["ranges"] = (0.45, 1.30)
    return cfg


XgoduckButtWalkRlCfg = replace(
    MicroduckSitStandRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_butt_walk",
    run_name="xgoduck_butt_walk",
    upload_model=False,
    save_interval=200,
    max_iterations=2000,
)
