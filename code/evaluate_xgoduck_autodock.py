"""Closed-loop evaluator & visual renderer for XGO Duck autonomous charging (MicroDock v2/v3 port).

Evaluates trained XGO Duck seated docking/undocking ONNX policies on the exact domestic
XGO Duck full-collision backlash physics model (HLS1910 BAM 1910_m6.json, +-1.5 deg play,
exact CAD V5 rear protective enclosure +22 g, condim=3 frictional seat contacts, 0-30 ms
command latency, 7.6 V battery sag) paired with official v0.3.10 xgoduck_walk.onnx and
xgoduck_sitstand.onnx.

Modes:
  1. battery     : Seated command battery across multiple seat friction values (0.25/0.45/0.70).
  2. closed_loop : End-to-end N-trial autonomous charging benchmark:
                   Walk approach -> Turn 180 deg -> Official SitStand sit ->
                   Scoot backward into V5 magnetic dock -> 2 s zero-cmd rest ->
                   Scoot forward out against 4 N / 6 N magnet + hood ceiling & yaw stop ->
                   Official SitStand stand up -> Walk away.
  3. render      : Record a single complete end-to-end autonomous charging cycle with the
                   exact V5 rear enclosure visual mesh + virtual charging dock marker,
                   exporting an MP4 video and an 8-frame keyframe contact sheet PNG.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time

# Must translate gpu_run.py UUID -> integer index before importing torch/mjlab/warp.
if "MUJOCO_EGL_DEVICE_ID" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"]

import mujoco
import numpy as np
import torch

ROOT = Path(os.environ.get("XGO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "official_rl" / "src"))

import policy_bridge
import v5_enclosure
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply, wrap_to_pi
from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_GETUP_COLLISION,
    XGODUCK_SITSTAND_ROBOT_CFG,
    XGODUCK_STAND_Z,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.xgoduck_butt_walk_env_cfg import (
    SEATED_Z_MAX,
    make_xgoduck_butt_walk_env_cfg,
)

# Dock geometry anchored in XGO Duck trunk_base frame (exact CAD V5 enclosure + v1.2 Part 2 clip).
PORT_B = microduck_mdp.XGODUCK_UNDOCK_PORT_B  # (-0.063, 0.0, -0.012) m (legacy V5 face)
PORT_B_CLIP = (-0.06802, 0.0, -0.012)         # exact outer dock-facing surface of v1.2 Part 2 clip (m)
TOP_B = microduck_mdp.XGODUCK_UNDOCK_TOP_B    # (-0.038, 0.0, +0.0177) m

# Magnetic dock latch geometry in world frame: dock faces +X at x=0, y=0.
DOCK_PORT_WORLD_X = 0.0
DOCK_PORT_WORLD_Y = 0.0
DOCK_PORT_WORLD_Z = 0.0775  # legacy fallback
DOCK_CAD_Z_BED = 0.0520     # v1.2 fixed CAD mating center above floor Z=0 (2.0 mm apron + 50.0 mm clip center)
LATCH_DX_MM = 4.0           # axial capture/connected threshold (mm)
LATCH_DY_MM = 22.0          # legacy floating-hood tolerance (mm)
LATCH_DZ_MM = 14.0          # legacy floating-hood tolerance (mm)
ELEC_DX_MM = 3.5            # rigid-dock v1.2 Pogo-Pin compression contact threshold (mm)
ELEC_DY_MM = 12.0           # rigid-dock v1.2 41 mm wide copper strip safe contact zone (+-12 mm)
ELEC_DZ_MM = 3.5            # rigid-dock v1.2 8 mm tall copper strip vertical contact zone (+-3.5 mm)

BATTERY_CMDS = [
    (-0.08, 0.0),
    (-0.05, 0.0),
    (-0.03, 0.0),
    (0.00, 0.0),
    (+0.05, 0.0),
    (-0.05, +0.20),
    (-0.05, -0.20),
    (0.00, +0.30),
]


def _add_rigid_dock_v12_to_spec(spec: mujoco.MjSpec, seat_mu: float, dock_z_bed: float = DOCK_CAD_Z_BED):
    """Attach 1:1 v1.2 static rigid-body charging dock geoms to MuJoCo worldbody.

    Includes: 2.0 mm apron, 15 mm front bevel (2.0 -> 0.4 mm), 15.0 deg slanted mating tower,
    low 20 mm rear-only flared funnel rails (|Y|=32.5 -> 56.0 mm, clearing Part 2 clip by >10 mm),
    and rear AprilTag stand. NO virtual floating hood!
    """
    wb = spec.worldbody
    tilt = math.radians(15.0)
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    tan_t = math.tan(tilt)

    def add_box(name, pos, size, quat=None, mu=0.25, rgba=(0.20, 0.42, 0.72, 1.0)):
        g = wb.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        if quat is not None:
            g.quat = list(quat)
        g.contype = 3
        g.conaffinity = 3
        g.condim = 3
        g.priority = 1
        g.friction = [float(mu), 0.005, 0.0001]
        g.rgba = list(rgba)
        return g

    # 1. 2.0 mm smooth PLA sliding apron (X in [-30, 130] mm, |Y| <= 68 mm, Z in [0, 2] mm)
    add_box("dock_apron", (0.050, 0.0, 0.001), (0.080, 0.068, 0.001), mu=seat_mu, rgba=(0.28, 0.50, 0.80, 1.0))
    # 2. 15 mm front entry ramp bevel (2.0 -> 0.4 mm at X in [130, 145] mm)
    bev = math.radians(6.09)
    add_box(
        "dock_apron_bevel",
        (0.1375, 0.0, 0.0006),
        (0.0076, 0.068, 0.0006),
        quat=(math.cos(bev / 2), 0.0, math.sin(bev / 2), 0.0),
        mu=seat_mu,
        rgba=(0.35, 0.56, 0.84, 1.0),
    )
    # 3. 15.0 deg slanted mating tower: front (+X) face passes through (0, 0, dock_z_bed) tilted -15 deg about +Y
    z_mid = 0.042
    x_face_mid = -(z_mid - dock_z_bed) * tan_t
    half_x = 0.015
    pos_tower = (x_face_mid - half_x * cos_t, 0.0, z_mid - half_x * sin_t)
    add_box(
        "dock_tower_main",
        pos_tower,
        (half_x, 0.041, 0.042),
        quat=(math.cos(-tilt / 2), 0.0, math.sin(-tilt / 2), 0.0),
        mu=0.25,
        rgba=(0.18, 0.36, 0.65, 1.0),
    )
    # 4. LOW 20 mm straight rear funnel rails (X in [0, 24] mm, |Y| in [33.0, 41.0] mm, Z in [2, 22] mm)
    #    Captures the seated V5 lower edge (X=20..28 mm, |Y|=29.9 mm) inside |Y|=33.0 mm (+-3.1 mm play)
    for sgn, tag in ((+1.0, "L"), (-1.0, "R")):
        add_box(f"dock_rail_straight_{tag}", (0.012, sgn * 0.037, 0.012), (0.012, 0.004, 0.010), mu=0.22)
    # 5. LOW 20 mm flared entry rails (X in [24, 48] mm, inner face |Y|=33.0 -> 56.0 mm, Z in [2, 22] mm)
    dx_r, dy_r = 0.024, 0.023
    hlen = 0.5 * math.hypot(dx_r, dy_r)
    hthick = 0.004
    gam = math.atan2(dy_r, dx_r)
    nx_u, ny_u = -dy_r / (2.0 * hlen), dx_r / (2.0 * hlen)
    for sgn, tag in ((+1.0, "L"), (-1.0, "R")):
        cx = 0.036 + hthick * nx_u
        cy = sgn * (0.0445 + hthick * ny_u)
        add_box(
            f"dock_rail_flare_{tag}",
            (cx, cy, 0.012),
            (hlen, hthick, 0.010),
            quat=(math.cos(sgn * gam / 2), 0.0, 0.0, math.sin(sgn * gam / 2)),
            mu=0.22,
        )
    # 6. Rear AprilTag stand (X = -20.75 mm, |Y| <= 40 mm, Z in [72, 200] mm)
    add_box("dock_tag_stand", (-0.02075, 0.0, 0.136), (0.0025, 0.040, 0.064), mu=0.25, rgba=(0.85, 0.87, 0.90, 1.0))


def _make_eval_env(
    num_envs: int,
    seat_mu: float,
    foot_mu: float = 0.85,
    vin: float = 7.6,
    add_visual: bool = False,
    seed: int = 100,
    delay_range: tuple[int, int] = (0, 6),
    realistic_dr: bool = True,
    rigid_dock: bool = False,
    dock_z_bed: float = DOCK_CAD_Z_BED,
) -> ManagerBasedRlEnv:
    """Create evaluation env on XGO Duck + exact V5 rear enclosure (and optional 1:1 v1.2 rigid dock)."""
    os.environ["XGODUCK_BW_UNDOCK"] = "0"
    os.environ["XGODUCK_BW_V5_SHELL"] = "1"
    cfg = make_xgoduck_butt_walk_env_cfg(play=not realistic_dr)
    cfg.scene.num_envs = int(num_envs)
    if rigid_dock:
        # In MuJoCo Warp, each parallel world is isolated; env_spacing=0 places every world's
        # env_origin at (0,0,0) so static worldbody dock geoms sit identically in all N worlds.
        cfg.scene.env_spacing = 0.0
        cfg.scene.spec_fn = lambda sp: _add_rigid_dock_v12_to_spec(sp, seat_mu=seat_mu, dock_z_bed=dock_z_bed)
    cfg.episode_length_s = 120.0
    cfg.terminations = {}  # never auto-reset mid-trial during closed-loop evaluation
    cfg.curriculum = {}    # no training curricula during evaluation

    # Rebuild robot with optional visual V5 mesh and real 12 g Part 2 clip box when rigid_dock=True.
    robot_cfg = deepcopy(XGODUCK_SITSTAND_ROBOT_CFG)
    robot_cfg.collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    v5_enclosure.patch_robot_cfg_with_v5_enclosure(
        robot_cfg,
        ROOT,
        add_visual=add_visual,
        extra_rear_mass_kg=0.012 if rigid_dock else 0.0,
    )
    if rigid_dock:
        base_spec_fn = robot_cfg.spec_fn
        def _spec_with_clip():
            sp = base_spec_fn()
            trunk = sp.body("trunk_base")
            g = trunk.add_geom()
            g.name = "trunk_v5_clip_collision"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            # Exact v1.2 Part 2 rear boss: X_v5 in [-68.02, -60.52], |Y|<=32.75, Z_v5 in [-31.5, +5.5] mm
            g.pos = [-0.06427, 0.0, -0.0130]
            g.size = [0.00375, 0.03275, 0.0185]
            g.group = 3
            g.contype = 3
            g.conaffinity = 2
            g.condim = 3
            g.priority = 1
            g.friction = [0.25, 0.005, 0.0001]
            g.rgba = [0.85, 0.42, 0.12, 0.95]
            return sp
        robot_cfg.spec_fn = _spec_with_clip
    seated_col = deepcopy(robot_cfg.collisions[0])
    seated_col.geom_names_expr = tuple(seated_col.geom_names_expr)
    feet_pat = r"^(left|right)_foot_collision$"
    seated_col.condim = {feet_pat: 3, r".*_collision": 3}
    seated_col.priority = {feet_pat: 1, r".*_collision": 1}
    seated_col.friction = {feet_pat: (foot_mu,), r".*_collision": (seat_mu,)}
    robot_cfg.collisions = (seated_col,)
    for act in robot_cfg.articulation.actuators:
        act.vin_range = (7.4, 8.0) if realistic_dr else (vin, vin)
        act.vin_drop_gain_range = (0.05, 0.20) if realistic_dr else (0.12, 0.12)
        act.vin_min = 7.0
        act.delay_min_lag = int(delay_range[0])
        act.delay_max_lag = int(delay_range[1])
    cfg.scene.entities = {"robot": robot_cfg}

    # Always disable random pushes and random ground-state resets (we set exact initial standing poses).
    cfg.events.pop("push_robot", None)
    cfg.events.pop("set_ground_state", None)
    if not realistic_dr:
        for ev in ("encoder_bias", "randomize_armature", "randomize_joint_friction",
                   "randomize_mass_inertia", "randomize_head_com", "base_com"):
            cfg.events.pop(ev, None)
        for term in cfg.observations["actor"].terms.values():
            term.noise = None
    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["ranges"] = (foot_mu, foot_mu)
    if "seat_friction" in cfg.events:
        cfg.events["seat_friction"].params["ranges"] = (seat_mu, seat_mu)

    cfg.seed = int(seed)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    return env


def _set_standing_poses(env: ManagerBasedRlEnv, x: np.ndarray, y: np.ndarray, yaw_rad: np.ndarray):
    """Reset all envs cleanly to standing HOME pose at specified (x, y, yaw) relative to env origins."""
    env.reset()
    n = env.num_envs
    dev = env.device
    asset = env.scene["robot"]
    origins = env.scene.terrain.env_origins  # (N, 3)

    qpos = env.sim.data.qpos.clone()
    qvel = torch.zeros_like(env.sim.data.qvel)
    qpos[:, 0] = origins[:, 0] + torch.as_tensor(x, device=dev, dtype=qpos.dtype)
    qpos[:, 1] = origins[:, 1] + torch.as_tensor(y, device=dev, dtype=qpos.dtype)
    qpos[:, 2] = origins[:, 2] + XGODUCK_STAND_Z
    yaw_t = torch.as_tensor(yaw_rad, device=dev, dtype=qpos.dtype)
    qpos[:, 3] = torch.cos(0.5 * yaw_t)
    qpos[:, 4] = 0.0
    qpos[:, 5] = 0.0
    qpos[:, 6] = torch.sin(0.5 * yaw_t)
    # Set exact default joints (including passive backlash = 0)
    qpos[:, 7 : 7 + asset.data.default_joint_pos.shape[1]] = asset.data.default_joint_pos
    env.sim.data.qpos[:] = qpos
    env.sim.data.qvel[:] = qvel
    env.sim.forward()
    # Zero external wrench & clear previous action history
    trunk_id = int(asset.find_bodies(("trunk_base",))[0][0])
    zeros = torch.zeros((n, 1, 3), device=dev, dtype=qpos.dtype)
    asset.write_external_wrench_to_sim(forces=zeros, torques=zeros, body_ids=[trunk_id])
    if hasattr(env.action_manager, "_action"):
        env.action_manager._action.zero_()
    if hasattr(env.action_manager, "_prev_action"):
        env.action_manager._prev_action.zero_()


def _set_cmd(env: ManagerBasedRlEnv, vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor):
    cmd = env.command_manager.get_term("twist").vel_command_b
    cmd[:, 0] = vx
    cmd[:, 1] = vy
    cmd[:, 2] = wz
    if "head_pose" in env.command_manager._terms:
        env.command_manager.get_term("head_pose").command.zero_()


def _trunk_metrics(env: ManagerBasedRlEnv, port_b=PORT_B):
    asset = env.scene["robot"]
    origins = env.scene.terrain.env_origins
    pos = asset.data.root_link_pos_w - origins  # (N, 3)
    quat = asset.data.root_link_quat_w         # (N, 4) wxyz
    g = asset.data.projected_gravity_b         # (N, 3)
    pitch_deg = torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2]))
    roll_deg = torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2]))
    tilt_deg = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1.0, 1.0)))
    x_w = quat_apply(quat, torch.tensor((1.0, 0.0, 0.0), device=env.device, dtype=pos.dtype).expand_as(pos))
    yaw_rad = torch.atan2(x_w[:, 1], x_w[:, 0])
    port = pos + quat_apply(quat, torch.tensor(port_b, device=env.device, dtype=pos.dtype).expand_as(pos))
    top = pos + quat_apply(quat, torch.tensor(TOP_B, device=env.device, dtype=pos.dtype).expand_as(pos))
    return dict(pos=pos, quat=quat, pitch_deg=pitch_deg, roll_deg=roll_deg, tilt_deg=tilt_deg,
                yaw_rad=yaw_rad, port=port, top=top)


def _hip_margin_deg(env: ManagerBasedRlEnv) -> np.ndarray:
    asset = env.scene["robot"]
    ids, _ = asset.find_joints(("left_hip_roll", "left_hip_yaw", "right_hip_roll", "right_hip_yaw"))
    q = asset.data.joint_pos[:, ids]
    lim = asset.data.joint_pos_limits[:, ids]
    margin = torch.minimum(q - lim[..., 0], lim[..., 1] - q).min(dim=-1).values
    return torch.rad2deg(margin).cpu().numpy()


def _neck_and_head_z_mm(env: ManagerBasedRlEnv) -> tuple[np.ndarray, np.ndarray]:
    asset = env.scene["robot"]
    neck_id = int(asset.find_joints(("neck_pitch",))[0][0])
    neck_deg = torch.rad2deg(asset.data.joint_pos[:, neck_id]).cpu().numpy()
    head_ids, _ = asset.find_bodies(("jaw_soft", "yaw_roll_motion", "neck_pitch"))
    origins_z = env.scene.terrain.env_origins[:, 2:3]
    hz = (asset.data.body_link_pos_w[:, head_ids, 2] - origins_z).min(dim=-1).values * 1000.0
    return neck_deg, hz.cpu().numpy()


@torch.no_grad()
def run_command_battery(
    policy_path: Path,
    sitstand_path: Path,
    seat_mus: list[float],
    seconds: float = 4.0,
    vin: float = 7.6,
) -> dict:
    """Run Vottivott-style 8-command seated locomotion battery across seat_mu sweep."""
    scoot_actor, scoot_meta = policy_bridge.load_actor(policy_path, device="cuda:0")
    sit_actor, _ = policy_bridge.load_actor(sitstand_path, device="cuda:0")
    n_cmd = len(BATTERY_CMDS)
    all_out = {}

    for mu in seat_mus:
        env = _make_eval_env(num_envs=n_cmd, seat_mu=mu, vin=vin, seed=100 + int(mu * 100))
        try:
            _set_standing_poses(env, np.zeros(n_cmd), np.zeros(n_cmd), np.zeros(n_cmd))
            z0 = torch.zeros(n_cmd, device=env.device)
            o1 = torch.ones(n_cmd, device=env.device)
            # 1. Brief stand settle (0.5 s) then official sitstand SIT (3.5 s)
            for _ in range(25):
                _set_cmd(env, z0, z0, z0)
                obs = env.observation_manager.compute_group("actor")
                env.step(sit_actor(obs))
            for _ in range(175):
                _set_cmd(env, o1, z0, z0)
                obs = env.observation_manager.compute_group("actor")
                env.step(sit_actor(obs))
            # 2. Handover settle on scoot policy at zero command (0.5 s)
            for _ in range(25):
                _set_cmd(env, z0, z0, z0)
                obs = env.observation_manager.compute_group("actor")
                env.step(scoot_actor(obs))

            m0 = _trunk_metrics(env)
            x0 = m0["pos"][:, 0].cpu().numpy().copy()
            y0 = m0["pos"][:, 1].cpu().numpy().copy()
            yaw0 = m0["yaw_rad"].cpu().numpy().copy()

            vx_t = torch.tensor([c[0] for c in BATTERY_CMDS], device=env.device, dtype=torch.float32)
            wz_t = torch.tensor([c[1] for c in BATTERY_CMDS], device=env.device, dtype=torch.float32)

            n_steps = int(round(seconds * 50))
            Z, PI, RO, HM, HZ, NK = [], [], [], [], [], []
            for k in range(n_steps):
                _set_cmd(env, vx_t, z0, wz_t)
                obs = env.observation_manager.compute_group("actor")
                env.step(scoot_actor(obs))
                m = _trunk_metrics(env)
                Z.append((m["pos"][:, 2] * 1000.0).cpu().numpy())
                PI.append(m["pitch_deg"].cpu().numpy())
                RO.append(m["roll_deg"].cpu().numpy())
                if k % 5 == 0:
                    HM.append(_hip_margin_deg(env))
                    nk, hz = _neck_and_head_z_mm(env)
                    NK.append(nk)
                    HZ.append(hz)

            Z = np.asarray(Z)    # (T, N)
            PI = np.asarray(PI)
            RO = np.asarray(RO)
            HM = np.asarray(HM)
            HZ = np.asarray(HZ)
            NK = np.asarray(NK)
            m1 = _trunk_metrics(env)
            x1 = m1["pos"][:, 0].cpu().numpy()
            y1 = m1["pos"][:, 1].cpu().numpy()
            yaw1 = m1["yaw_rad"].cpu().numpy()

            rows = []
            for i, (cvx, cwz) in enumerate(BATTERY_CMDS):
                dx, dy = float(x1[i] - x0[i]), float(y1[i] - y0[i])
                c, s = math.cos(float(yaw0[i])), math.sin(float(yaw0[i]))
                fwd = dx * c + dy * s
                side = -dx * s + dy * c
                dyaw = math.atan2(math.sin(float(yaw1[i] - yaw0[i])), math.cos(float(yaw1[i] - yaw0[i])))
                row = dict(
                    cmd=[cvx, cwz],
                    vx=round(fwd / seconds, 4),
                    vy=round(side / seconds, 4),
                    wz=round(dyaw / seconds, 3),
                    z_mm=[round(float(Z[:, i].mean()), 1), round(float(Z[:, i].min()), 1), round(float(Z[:, i].max()), 1)],
                    pitch_deg=[round(float(PI[:, i].mean()), 1), round(float(PI[:, i].min()), 1), round(float(PI[:, i].max()), 1)],
                    roll_deg=round(float(RO[:, i].mean()), 1),
                    hip_min_margin_deg=round(float(HM[:, i].min()), 1),
                    head_min_z_mm=round(float(HZ[:, i].min()), 1),
                    neck_pitch_deg=round(float(NK[:, i].mean()), 1),
                    fell=bool(abs(PI[-1, i]) > 45.0 or abs(RO[-1, i]) > 45.0),
                    stood_up=bool(Z[:, i].max() > SEATED_Z_MAX * 1000.0),
                )
                rows.append(row)
                print(
                    f"[mu={mu:.2f}] cmd ({cvx:+.2f},{cwz:+.2f}) -> "
                    f"vx {row['vx']:+.4f} vy {row['vy']:+.4f} wz {row['wz']:+.3f} | "
                    f"z {row['z_mm']} mm | pitch {row['pitch_deg']} deg | "
                    f"hip_margin {row['hip_min_margin_deg']:+.1f} deg | head_z {row['head_min_z_mm']:.0f} mm"
                    f"{' FELL' if row['fell'] else ''}{' STOOD' if row['stood_up'] else ''}",
                    flush=True,
                )
            all_out[f"mu_{mu:.2f}"] = rows
        finally:
            env.close()

    return dict(policy=str(policy_path), sha256=scoot_meta["sha256"], seconds=seconds, vin=vin, results=all_out)


@torch.no_grad()
def run_closed_loop(
    dock_path: Path,
    undock_path: Path,
    walk_path: Path,
    sitstand_path: Path,
    *,
    num_trials: int = 30,
    seat_mu: float = 0.45,
    mag_N: float = 4.0,
    vin: float = 7.6,
    seed: int = 41,
    noise_scale: float = 1.0,
    wake_sit_s: float = 0.5,
    disarm_s: float = 2.0,
    realistic_dr: bool = True,
    scoot_alpha_leg: float = 0.0,
    scoot_alpha_head: float = 0.0,
    fine_align: bool = False,
    funnel_walls: bool = False,
    rigid_dock: bool = False,
    dock_z_bed: float = DOCK_CAD_Z_BED,
    max_attempts: int = 1,
    save_video: Path | None = None,
    save_montage: Path | None = None,
) -> dict:
    """Full end-to-end closed-loop auto-charging cycle benchmark on XGO Duck + V5 enclosure."""
    walk_actor, _ = policy_bridge.load_actor(walk_path, device="cuda:0")
    sit_actor, _ = policy_bridge.load_actor(sitstand_path, device="cuda:0")
    dock_actor, dock_meta = policy_bridge.load_actor(dock_path, device="cuda:0")
    undock_actor, undock_meta = policy_bridge.load_actor(undock_path, device="cuda:0")

    port_b_active = PORT_B_CLIP if rigid_dock else PORT_B
    record_video = save_video is not None
    env = _make_eval_env(
        num_envs=num_trials,
        seat_mu=seat_mu,
        vin=vin,
        add_visual=record_video,
        seed=seed,
        realistic_dr=realistic_dr,
        rigid_dock=rigid_dock,
        dock_z_bed=dock_z_bed,
    )
    dev = env.device
    asset = env.scene["robot"]
    trunk_bid = int(asset.find_bodies(("trunk_base",))[0][0])

    rng = np.random.default_rng(seed)
    if num_trials == 1:
        x0 = np.array([0.42], dtype=np.float32)
        y0 = np.array([0.01], dtype=np.float32)
        yaw0_deg = np.array([178.0], dtype=np.float32)
        nx = np.array([0.0], dtype=np.float32)
        ny = np.array([0.0], dtype=np.float32)
        nyaw_deg = np.array([0.0], dtype=np.float32)
    else:
        x0 = rng.uniform(0.38, 0.46, size=num_trials).astype(np.float32)
        y0 = rng.uniform(-0.04, 0.04, size=num_trials).astype(np.float32)
        yaw0_deg = (180.0 + rng.uniform(-12.0, 12.0, size=num_trials)).astype(np.float32)
        nx = (rng.normal(0.0, 0.005, size=num_trials) * noise_scale).astype(np.float32)
        ny = (rng.normal(0.0, 0.003, size=num_trials) * noise_scale).astype(np.float32)
        nyaw_deg = (rng.normal(0.0, 1.0, size=num_trials) * noise_scale).astype(np.float32)

    nx_t = torch.as_tensor(nx, device=dev)
    ny_t = torch.as_tensor(ny, device=dev)
    nyaw_t = torch.as_tensor(np.deg2rad(nyaw_deg), device=dev)
    zeros = torch.zeros(num_trials, device=dev)
    ones = torch.ones(num_trials, device=dev)

    frames_qpos = []
    frames_phase = []
    frames_meta = []

    def record(phase_name: str, extra: str = ""):
        if record_video:
            frames_qpos.append(env.sim.data.qpos[0].cpu().numpy().copy())
            frames_phase.append(phase_name)
            frames_meta.append(extra)

    def clear_wrench():
        z3 = torch.zeros((num_trials, 1, 3), device=dev, dtype=torch.float32)
        asset.write_external_wrench_to_sim(forces=z3, torques=z3, body_ids=[trunk_bid])

    # Optional official v0.3.10 EMA action filter for scoot policies (leg=0.35, head=0.45 or 0.0 unfiltered).
    act_filt = torch.zeros((num_trials, 14), device=dev, dtype=torch.float32)
    alpha_vec = torch.tensor(
        [scoot_alpha_leg] * 5 + [scoot_alpha_head] * 4 + [scoot_alpha_leg] * 5,
        device=dev,
        dtype=torch.float32,
    )

    def scoot_step(actor):
        raw = actor(env.observation_manager.compute_group("actor"))
        if scoot_alpha_leg > 0.0 or scoot_alpha_head > 0.0:
            act_filt.mul_(alpha_vec).add_(raw * (1.0 - alpha_vec))
            env.step(act_filt)
        else:
            act_filt.copy_(raw)
            env.step(raw)

    def disarm_step():
        """Simulate real servo torque-off (DISARM) during charging: zero motor drive voltage/torque."""
        # Temporarily set actuator vin to 0.0 so BAM produces zero motor torque (gearbox friction remains).
        saved_vins = []
        for act in asset.actuators:
            if hasattr(act, "_vin"):
                saved_vins.append((act, act._vin.clone()))
                act._vin.zero_()
        try:
            env.step(act_filt)
        finally:
            for act, v_old in saved_vins:
                act._vin.copy_(v_old)

    def hip_max_torque_nm() -> np.ndarray:
        ids, _ = asset.find_joints(("left_hip_roll", "left_hip_yaw", "right_hip_roll", "right_hip_yaw"))
        if hasattr(asset.data, "applied_torque") and asset.data.applied_torque is not None:
            return asset.data.applied_torque[:, ids].abs().max(dim=-1).values.cpu().numpy()
        return np.zeros(num_trials, dtype=np.float32)

    cos15, sin15 = math.cos(math.radians(15.0)), math.sin(math.radians(15.0))

    def get_metrics():
        return _trunk_metrics(env, port_b=port_b_active)

    def rigid_port_err_mm(port_w: torch.Tensor, z_bed: float):
        """Exact (gap_normal_mm, dy_mm, dz_tangent_mm) relative to the 15 deg mating face through (0, 0, z_bed)."""
        dx = port_w[:, 0]
        dy = port_w[:, 1]
        dz = port_w[:, 2] - z_bed
        gap_mm = (dx * cos15 + dz * sin15) * 1000.0
        dy_mm = dy * 1000.0
        dz_face_mm = (-dx * sin15 + dz * cos15) * 1000.0
        return gap_mm, dy_mm, dz_face_mm

    def apply_dock_forces(
        active_mask: torch.Tensor,
        anchor_pos: torch.Tensor,
        z0_hood: torch.Tensor,
        yaw0_dock: torch.Tensor,
        fmax_N: float,
        k_yaw: float = 2.0,
        latched_mode: bool = False,
    ) -> torch.Tensor:
        """Apply rear magnetic attraction.

        When rigid_dock=True: ZERO virtual floating hood (f_top=0, k_yaw=0), ZERO fake stop wall,
        ZERO fake funnel force — 100% real MuJoCo rigid-body contact + realistic lateral/vertical
        overlap-attenuated magnetic attraction onto the 41 x 8 mm steel attraction bar.
        """
        origins = env.scene.terrain.env_origins
        p = asset.data.body_link_pos_w[:, trunk_bid] - origins
        com = asset.data.body_com_pos_w[:, trunk_bid] - origins
        q = asset.data.body_link_quat_w[:, trunk_bid]
        v = asset.data.body_link_lin_vel_w[:, trunk_bid]
        wz = asset.data.body_link_ang_vel_w[:, trunk_bid, 2]

        port = p + quat_apply(q, torch.tensor(port_b_active, device=dev, dtype=p.dtype).expand_as(p))

        if rigid_dock:
            gap_mm, dy_s_mm, dz_s_mm = rigid_port_err_mm(port, dock_z_bed)
            dy_mm = dy_s_mm.abs()
            dz_mm = dz_s_mm.abs()
            # Realistic magnet-to-steel-bar overlap attenuation:
            # 20 mm duck magnet vs 41 mm steel bar -> 100% pull for |dy|<=10.5 mm, linear decay to 0 at 30.5 mm
            w_y = ((30.5 - dy_mm) / 20.0).clamp(0.0, 1.0)
            # 8 mm duck magnet vs 8 mm steel bar -> 100% pull for |dz|<=3.0 mm, linear decay to 0 at 10.0 mm
            w_z = ((10.0 - dz_mm) / 7.0).clamp(0.0, 1.0)
            fmax_t = torch.full((num_trials,), float(fmax_N), device=dev, dtype=p.dtype)
            # Pure magnetic pull perpendicular into the 15 deg face (NO stop wall, NO hood, NO yaw torque!)
            pull_ax = fmax_t * (1.25 - gap_mm.clamp(min=0.0) / 4.0).clamp(0.0, 1.0) * (gap_mm < 4.0).float() * (gap_mm > -8.0).float()
            pull_ax = pull_ax * w_y * w_z * active_mask.float()
            normal_in = torch.tensor((-cos15, 0.0, -sin15), device=dev, dtype=p.dtype).expand_as(p)
            f_port = normal_in * pull_ax[:, None]
            torque = torch.cross(port - com, f_port, dim=-1)
            asset.write_external_wrench_to_sim(forces=f_port[:, None, :], torques=torque[:, None, :], body_ids=[trunk_bid])
            return gap_mm

        top = p + quat_apply(q, torch.tensor(TOP_B, device=dev, dtype=p.dtype).expand_as(p))
        axis = torch.tensor((1.0, 0.0, 0.0), device=dev, dtype=p.dtype).expand_as(p)

        rel = port - anchor_pos
        gap_mm = rel[:, 0] * 1000.0
        dy_mm = rel[:, 1].abs() * 1000.0
        dz_mm = rel[:, 2].abs() * 1000.0
        if latched_mode:
            in_funnel = active_mask & (gap_mm < 25.0) & (gap_mm > -15.0)
            under = active_mask & (gap_mm < microduck_mdp.UNDOCK_UNDER_MM + microduck_mdp.UNDOCK_LIP_MM) & (gap_mm > -15.0)
        else:
            in_funnel = active_mask & (dy_mm <= LATCH_DY_MM) & (dz_mm <= LATCH_DZ_MM) & (gap_mm < 25.0) & (gap_mm > -15.0)
            under = active_mask & (dy_mm <= LATCH_DY_MM + 8.0) & (gap_mm < microduck_mdp.UNDOCK_UNDER_MM + microduck_mdp.UNDOCK_LIP_MM) & (gap_mm > -15.0)
        act = in_funnel.float()
        fmax_t = torch.full((num_trials,), float(fmax_N), device=dev, dtype=p.dtype)
        f_ax = microduck_mdp.magnet_axial_force(gap_mm, fmax_t, v[:, 0]) * act
        f_port = axis * f_ax[:, None]
        pen = (p[:, 2] + 0.01 * v[:, 2] - microduck_mdp.hood_ceiling(gap_mm, z0_hood)).clamp(min=0.0) * under.float()
        f_top = torch.zeros_like(p)
        f_top[:, 2] = -(3000.0 * pen + 40.0 * v[:, 2].clamp(min=0.0) * (pen > 0).float())

        # Legacy analytical funnel (only used when rigid_dock=False and funnel_walls=True)
        f_funnel = torch.zeros_like(p)
        if funnel_walls and (not latched_mode):
            in_x = active_mask & (gap_mm >= -2.0) & (gap_mm <= 36.0)
            y_clear_mm = 3.0 + (26.0 - 3.0) * (gap_mm / 36.0).clamp(0.0, 1.0)
            hit_wall = in_x & (dy_mm > y_clear_mm) & (dy_mm <= 30.0) & (dz_mm <= 20.0)
            if bool(hit_wall.any()):
                sin_t, cos_t = 0.5383, 0.8427
                sgn_y = torch.where(rel[:, 1] >= 0.0, ones, -ones)
                nx_w = torch.full_like(gap_mm, sin_t)
                ny_w = -sgn_y * cos_t
                pen_n = ((dy_mm - y_clear_mm) * 1e-3) * cos_t
                v_n = v[:, 0] * nx_w + v[:, 1] * ny_w
                f_n = (1200.0 * pen_n - 15.0 * v_n).clamp(0.0, 18.0) * hit_wall.float()
                tx_w = -cos_t
                ty_w = -sgn_y * sin_t
                v_t = v[:, 0] * tx_w + v[:, 1] * ty_w
                f_t = -0.25 * f_n * torch.tanh(v_t / 0.015)
                f_funnel[:, 0] = f_n * nx_w + f_t * tx_w
                f_funnel[:, 1] = f_n * ny_w + f_t * ty_w

        force = f_port + f_top + f_funnel
        torque = torch.cross(port - com, f_port + f_funnel, dim=-1) + torch.cross(top - com, f_top, dim=-1)
        x_w = quat_apply(q, torch.tensor((1.0, 0.0, 0.0), device=dev, dtype=p.dtype).expand_as(p))
        dyaw = wrap_to_pi(torch.atan2(x_w[:, 1], x_w[:, 0]) - yaw0_dock)
        torque[:, 2] += microduck_mdp.hood_yaw_torque(dyaw, wz, gap_mm, k=k_yaw, c=0.03) * under.float()
        asset.write_external_wrench_to_sim(forces=force[:, None, :], torques=torque[:, None, :], body_ids=[trunk_bid])
        return gap_mm

    try:
        _set_standing_poses(env, x0, y0, np.deg2rad(yaw0_deg))
        clear_wrench()

        # Phase 0: Look / settle (0.5 s)
        for _ in range(25):
            _set_cmd(env, zeros, zeros, zeros)
            env.step(walk_actor(env.observation_manager.compute_group("actor")))
            record("1. Look & Align", "walk.onnx | cmd=(0,0,0)")

        xturn = 0.235
        yaim = 0.022
        sit_yaw_comp = math.radians(3.5)

        connected = torch.zeros(num_trials, dtype=torch.bool, device=dev)
        con_step = np.full(num_trials, -1, dtype=np.int32)
        dock_attempt = np.zeros(num_trials, dtype=np.int32)
        dock_hip_margin = np.full(num_trials, 999.0, dtype=np.float32)
        dock_max_tilt = np.zeros(num_trials, dtype=np.float32)
        cross_dy_mm = np.full(num_trials, np.nan, dtype=np.float32)
        cross_dz_mm = np.full(num_trials, np.nan, dtype=np.float32)
        crossed_x = np.zeros(num_trials, dtype=bool)
        dock_port_z = 0.0515
        port_z_std_mm = 0.0
        z0_hood_val = 0.0788
        dock_anchor = torch.zeros((num_trials, 3), device=dev, dtype=torch.float32)
        dock_anchor[:, 0] = DOCK_PORT_WORLD_X
        dock_anchor[:, 1] = DOCK_PORT_WORLD_Y
        dock_anchor[:, 2] = dock_port_z
        z0_hood = torch.full((num_trials,), z0_hood_val, device=dev, dtype=torch.float32)
        yaw0_dock = torch.zeros(num_trials, device=dev, dtype=torch.float32)
        sat_z_mm = np.zeros(num_trials, dtype=np.float32)
        sat_x_mm = np.zeros(num_trials, dtype=np.float32)
        sat_y_mm = np.zeros(num_trials, dtype=np.float32)
        sat_yaw_deg = np.zeros(num_trials, dtype=np.float32)

        def step_mixed(active_actor, vx_a, vy_a, wz_a, use_scoot_for_active: bool = False):
            """Step active (~connected) envs with active_actor while holding already-connected envs parked."""
            if not bool(connected.any()):
                _set_cmd(env, vx_a, vy_a, wz_a)
                if use_scoot_for_active:
                    scoot_step(active_actor)
                else:
                    env.step(active_actor(env.observation_manager.compute_group("actor")))
                return
            apply_dock_forces(connected, dock_anchor, z0_hood, yaw0_dock, fmax_N=mag_N, k_yaw=2.0, latched_mode=True)
            _set_cmd(env, torch.where(connected, zeros, vx_a), torch.where(connected, zeros, vy_a), torch.where(connected, zeros, wz_a))
            obs_m = env.observation_manager.compute_group("actor")
            a_act = active_actor(obs_m)
            a_park = dock_actor(obs_m)
            a_mix = torch.where(connected[:, None], a_park, a_act)
            env.step(a_mix)

        for attempt in range(1, max_attempts + 1):
            active = ~connected
            if not bool(active.any()):
                break

            if attempt > 1:
                # Retry recovery for unlatched envs: stand up -> walk out to x>=0.45 -> turn to face dock (pi)
                clear_wrench()
                for _ in range(160):
                    step_mixed(sit_actor, zeros, zeros, zeros)
                walked_out = connected.clone()
                for _ in range(180):
                    m = _trunk_metrics(env)
                    x_est = m["pos"][:, 0] + nx_t
                    walked_out |= (x_est >= 0.45)
                    if bool(walked_out.all()):
                        break
                    yaw_est = wrap_to_pi(m["yaw_rad"] + nyaw_t)
                    err_yaw = wrap_to_pi(-yaw_est)
                    vx_r = torch.where(walked_out, zeros, torch.full_like(zeros, 0.22))
                    wz_r = torch.where(walked_out, zeros, (1.5 * err_yaw).clamp(-0.5, 0.5))
                    step_mixed(walk_actor, vx_r, zeros, wz_r)
                # Turn 180 deg back to face dock (yaw = pi)
                faced = connected.clone()
                for _ in range(300):
                    m = _trunk_metrics(env)
                    yaw_est = wrap_to_pi(m["yaw_rad"] + nyaw_t)
                    err_f = wrap_to_pi(math.pi - yaw_est)
                    faced |= err_f.abs() < math.radians(5.0)
                    if bool(faced.all()):
                        break
                    wz_r = torch.where(faced, zeros, torch.where(err_f.abs() > math.radians(15.0), err_f.sign() * 0.85, (2.2 * err_f).clamp(-0.55, 0.55)))
                    step_mixed(walk_actor, zeros, zeros, wz_r)
                # Fresh AprilTag observation noise on new approach
                nx_t = torch.tensor(rng.normal(0.0, 0.008 * noise_scale, num_trials), device=dev, dtype=torch.float32)
                ny_t = torch.tensor(rng.normal(0.0, 0.004 * noise_scale, num_trials), device=dev, dtype=torch.float32)
                nyaw_t = torch.tensor(np.deg2rad(rng.normal(0.0, 1.5 * noise_scale, num_trials)), device=dev, dtype=torch.float32)

            # Phase 1: Walk approach toward dock axis until x_est <= xturn (0.235 m).
            arrived = connected.clone()
            for _ in range(300):
                m = _trunk_metrics(env)
                x_est = m["pos"][:, 0] + nx_t
                y_est = m["pos"][:, 1] + ny_t
                yaw_est = wrap_to_pi(m["yaw_rad"] + nyaw_t)
                arrived |= x_est <= xturn
                if bool(arrived.all()):
                    break
                des_yaw = torch.atan2(-(y_est - yaim), torch.full_like(y_est, -0.18))
                err_yaw = wrap_to_pi(des_yaw - yaw_est)
                vx = torch.where(arrived, zeros, torch.full_like(zeros, 0.22))
                wz = torch.where(arrived, zeros, (1.5 * err_yaw).clamp(-0.6, 0.6))
                step_mixed(walk_actor, vx, zeros, wz)
                record("2. Walk Approach", f"walk.onnx | x={float(m['pos'][0,0])*1000:.0f}mm")

            # Optional Phase 1b: Closed-loop AprilTag vy lateral fine alignment (while facing dock!)
            if fine_align:
                aligned = connected.clone()
                for _ in range(350):  # up to 7.0 s so retry envs genuinely converge to +-5 mm
                    m = _trunk_metrics(env)
                    x_est = m["pos"][:, 0] + nx_t
                    y_est = m["pos"][:, 1] + ny_t
                    yaw_est = wrap_to_pi(m["yaw_rad"] + nyaw_t)
                    ex = x_est - xturn
                    ey = y_est - yaim
                    eyaw = wrap_to_pi(math.pi - yaw_est)
                    aligned |= (ey.abs() <= 0.005) & (ex.abs() <= 0.015) & (eyaw.abs() <= math.radians(3.0))
                    if bool(aligned.all()):
                        break
                    # Facing -X (yaw ~ pi): body +X is -X_world, body +Y is -Y_world
                    vx_f = torch.where(aligned, zeros, (1.4 * ex).clamp(-0.10, 0.10))
                    vy_f = torch.where(aligned, zeros, (2.2 * ey).clamp(-0.14, 0.14))
                    wz_f = torch.where(aligned, zeros, (2.2 * eyaw).clamp(-0.55, 0.55))
                    step_mixed(walk_actor, vx_f, vy_f, wz_f)
                    record("2b. Fine Align (vy)", f"walk.onnx | ey={float(ey[0])*1000:+.1f}mm")

            for _ in range(20):
                step_mixed(walk_actor, zeros, zeros, zeros)
                record("2. Walk Approach", "walk.onnx | stop")

            # Phase 2: Turn 180 deg in place to face +X (yaw = +sit_yaw_comp, back toward dock at x=0)
            turned = connected.clone()
            for _ in range(400):
                m = _trunk_metrics(env)
                yaw_est = wrap_to_pi(m["yaw_rad"] + nyaw_t)
                err = wrap_to_pi(sit_yaw_comp - yaw_est)
                turned |= err.abs() < math.radians(3.0)
                if bool(turned.all()):
                    break
                wz = torch.where(
                    turned,
                    zeros,
                    torch.where(err.abs() > math.radians(15.0), err.sign() * 0.85, (2.2 * err).clamp(-0.55, 0.55)),
                )
                step_mixed(walk_actor, zeros, zeros, wz)
                record("3. Turn 180 deg", f"walk.onnx | yaw={math.degrees(float(m['yaw_rad'][0])):+.1f}deg")

            for _ in range(25):
                step_mixed(walk_actor, zeros, zeros, zeros)
                record("3. Turn 180 deg", "walk.onnx | settle")

            # Phase 3: Sit down with official xgoduck_sitstand.onnx
            for k in range(175):
                step_mixed(sit_actor, ones, zeros, zeros)
                if k % 2 == 0 or record_video:
                    m = _trunk_metrics(env)
                    record("4. Sit Down", f"sitstand.onnx | z={float(m['pos'][0,2])*1000:.1f}mm")

            m_after_sit = _trunk_metrics(env)
            if attempt == 1:
                sat_z_mm = (m_after_sit["pos"][:, 2] * 1000.0).cpu().numpy()
                sat_x_mm = (m_after_sit["pos"][:, 0] * 1000.0).cpu().numpy()
                sat_y_mm = (m_after_sit["pos"][:, 1] * 1000.0).cpu().numpy()
                sat_yaw_deg = torch.rad2deg(m_after_sit["yaw_rad"]).cpu().numpy()

            # Phase 4a: Handover settle on dock_onnx (0.5 s) so trunk settles into its scooting pitch
            act_filt.copy_(env.action_manager._prev_action if hasattr(env.action_manager, "_prev_action") else 0.0)
            for _ in range(25):
                step_mixed(dock_actor, zeros, zeros, zeros, use_scoot_for_active=True)
                record("5. Scoot Back-In", "scoot_dock.onnx | handover")

            if attempt == 1:
                m_handover = get_metrics()
                port_z_std_mm = float(m_handover["port"][:, 2].std().item() * 1000.0) if num_trials > 1 else 0.0
                z0_hood_val = float(m_handover["pos"][:, 2].median().item())
                if rigid_dock:
                    # STRICT: fixed physical CAD dock height (NO dynamic re-centering cheat!)
                    dock_port_z = float(dock_z_bed)
                else:
                    dock_port_z = float(m_handover["port"][:, 2].median().item())
                dock_anchor[:, 2] = dock_port_z
                z0_hood.fill_(z0_hood_val)

            # Reset crossed_x tracking for unlatched envs on this attempt
            for idx in range(num_trials):
                if not bool(connected[idx]):
                    crossed_x[idx] = False

            back_steps = 250 if (max_attempts > 1 and attempt < max_attempts) else 500
            for k in range(back_steps):
                m = get_metrics()
                if rigid_dock:
                    gap_t, dy_t, dz_t = rigid_port_err_mm(m["port"], dock_z_bed)
                    rel_mm = torch.stack([gap_t, dy_t, dz_t], dim=-1)
                    in_latch = (gap_t <= ELEC_DX_MM) & (gap_t >= -3.0) & (dy_t.abs() <= ELEC_DY_MM) & (dz_t.abs() <= ELEC_DZ_MM)
                    dx_thr = ELEC_DX_MM
                else:
                    rel_mm = (m["port"] - dock_anchor) * 1000.0
                    in_latch = (rel_mm[:, 0] <= LATCH_DX_MM) & (rel_mm[:, 0] >= -10.0) & (rel_mm[:, 1].abs() <= LATCH_DY_MM) & (rel_mm[:, 2].abs() <= LATCH_DZ_MM)
                    dx_thr = LATCH_DX_MM
                rel_np = rel_mm.cpu().numpy()
                for idx in range(num_trials):
                    if (not bool(connected[idx])) and (not crossed_x[idx]) and rel_np[idx, 0] <= dx_thr:
                        crossed_x[idx] = True
                        cross_dy_mm[idx] = rel_np[idx, 1]
                        cross_dz_mm[idx] = rel_np[idx, 2]
                newly = in_latch & ~connected
                if bool(newly.any()):
                    for idx in torch.where(newly)[0].tolist():
                        con_step[idx] = k
                        dock_attempt[idx] = attempt
                connected |= in_latch
                if bool(connected.all()):
                    break

                # HONEST SENSOR MODEL (no ground-truth y_est!): heading-hold ONLY from IMU yaw + tag yaw error.
                yaw_est = wrap_to_pi(m["yaw_rad"] + nyaw_t)
                err_yaw = wrap_to_pi(-yaw_est)
                vx = torch.where(connected, zeros, torch.full_like(zeros, -0.05))
                wz = torch.where(connected, zeros, (1.8 * err_yaw).clamp(-0.30, 0.30))
                apply_dock_forces(ones.bool(), dock_anchor, z0_hood, yaw0_dock, fmax_N=mag_N, k_yaw=0.0)
                _set_cmd(env, vx, zeros, wz)
                scoot_step(dock_actor)
                dock_max_tilt = np.maximum(dock_max_tilt, m["tilt_deg"].cpu().numpy())
                if k % 5 == 0:
                    dock_hip_margin = np.minimum(dock_hip_margin, _hip_margin_deg(env))
                record("5. Scoot Back-In", f"scoot_dock.onnx | a={attempt} gap={float(rel_mm[0,0]):+.1f}mm y={float(rel_mm[0,1]):+.1f}mm")

        # Phase 5a: Powered Docked Rest (1.0 s at all-zero command) + measure hip torque & margin
        rest_drops = np.zeros(num_trials, dtype=np.int32)
        rest_hip_margin = np.full(num_trials, 999.0, dtype=np.float32)
        rest_hip_torque = np.zeros(num_trials, dtype=np.float32)
        for k in range(50):
            apply_dock_forces(connected, dock_anchor, z0_hood, yaw0_dock, fmax_N=mag_N, k_yaw=2.0, latched_mode=True)
            _set_cmd(env, zeros, zeros, zeros)
            scoot_step(dock_actor)
            m2 = get_metrics()
            if rigid_dock:
                gap_t, dy_t, dz_t = rigid_port_err_mm(m2["port"], dock_z_bed)
                still_con = (gap_t <= ELEC_DX_MM + 0.5) & (dy_t.abs() <= ELEC_DY_MM) & (dz_t.abs() <= ELEC_DZ_MM)
                rel_mm = torch.stack([gap_t, dy_t, dz_t], dim=-1)
            else:
                rel_mm = (m2["port"] - dock_anchor) * 1000.0
                still_con = (rel_mm[:, 0] <= LATCH_DX_MM + 2.0)
            dropped = connected & ~still_con
            rest_drops += dropped.cpu().numpy().astype(np.int32)
            if k % 5 == 0:
                rest_hip_margin = np.minimum(rest_hip_margin, _hip_margin_deg(env))
                rest_hip_torque = np.maximum(rest_hip_torque, hip_max_torque_nm())
            record("6. Charging Rest", f"scoot_dock.onnx | cmd=(0,0,0) gap={float(rel_mm[0,0]):+.1f}mm")

        m_pre_disarm = get_metrics()
        # Phase 5b: Real Servo Torque-Off (DISARM) Charging Sleep (disarm_s seconds)
        disarm_drops = np.zeros(num_trials, dtype=np.int32)
        disarm_steps = int(round(disarm_s * 50))
        for k in range(disarm_steps):
            apply_dock_forces(connected, dock_anchor, z0_hood, yaw0_dock, fmax_N=mag_N, k_yaw=2.0, latched_mode=True)
            _set_cmd(env, zeros, zeros, zeros)
            disarm_step()
            m2 = get_metrics()
            if rigid_dock:
                gap_t, dy_t, dz_t = rigid_port_err_mm(m2["port"], dock_z_bed)
                still_con = (gap_t <= ELEC_DX_MM + 0.5) & (dy_t.abs() <= ELEC_DY_MM) & (dz_t.abs() <= ELEC_DZ_MM)
                rel_mm = torch.stack([gap_t, dy_t, dz_t], dim=-1)
            else:
                rel_mm = (m2["port"] - dock_anchor) * 1000.0
                still_con = (rel_mm[:, 0] <= LATCH_DX_MM + 2.0)
            disarm_drops += (connected & ~still_con).cpu().numpy().astype(np.int32)
            record("6b. DISARM Sleep", f"servos OFF | gap={float(rel_mm[0,0]):+.1f}mm")

        m_docked = get_metrics()
        disarm_dz_mm = ((m_docked["port"][:, 2] - m_pre_disarm["port"][:, 2]) * 1000.0).cpu().numpy()
        disarm_dpitch_deg = (m_docked["pitch_deg"] - m_pre_disarm["pitch_deg"]).cpu().numpy()
        if rigid_dock:
            gap_t, dy_t, dz_t = rigid_port_err_mm(m_docked["port"], dock_z_bed)
            rel_docked_mm = torch.stack([gap_t, dy_t, dz_t], dim=-1).cpu().numpy()
            docked_ok = (
                connected.cpu().numpy()
                & (rel_docked_mm[:, 0] <= ELEC_DX_MM + 0.5)
                & (np.abs(rel_docked_mm[:, 1]) <= ELEC_DY_MM)
                & (np.abs(rel_docked_mm[:, 2]) <= ELEC_DZ_MM)
            )
        else:
            rel_docked_mm = ((m_docked["port"] - dock_anchor) * 1000.0).cpu().numpy()
            docked_ok = connected.cpu().numpy() & (rel_docked_mm[:, 0] <= LATCH_DX_MM + 2.0) & (np.abs(rel_docked_mm[:, 1]) <= LATCH_DY_MM + 2.0)

        # Phase 5c: Wake-up sit posture before undocking (matches real servo-off charging wake -> sitstand pose)
        wake_steps = int(round(wake_sit_s * 50))
        if wake_steps > 0:
            for _ in range(wake_steps):
                apply_dock_forces(connected, dock_anchor, z0_hood, yaw0_dock, fmax_N=mag_N, k_yaw=2.0, latched_mode=True)
                _set_cmd(env, ones, zeros, zeros)
                env.step(sit_actor(env.observation_manager.compute_group("actor")))
                record("6c. Wake Pose", f"sitstand.onnx | wake={wake_sit_s:.1f}s")

        # Phase 6: Undock forward against mag_N magnet + hood ceiling & yaw stop (undock_onnx)
        m_pre_undock = _trunk_metrics(env)
        x_start_undock = m_pre_undock["pos"][:, 0].clone()
        z0_hood_actual = m_pre_undock["pos"][:, 2].clone()
        yaw0_actual = m_pre_undock["yaw_rad"].clone()
        # Keep the true physical dock_anchor at x=0 (not shifted backward into the -2mm stop!)
        anchor_undock = dock_anchor.clone()
        anchor_undock[:, 1] = m_pre_undock["port"][:, 1]
        anchor_undock[:, 2] = m_pre_undock["port"][:, 2]
        released = torch.zeros(num_trials, dtype=torch.bool, device=dev)
        out_done = torch.zeros(num_trials, dtype=torch.bool, device=dev)
        release_step = np.full(num_trials, -1, dtype=np.int32)
        out_step = np.full(num_trials, -1, dtype=np.int32)
        undock_max_yaw = np.zeros(num_trials, dtype=np.float32)
        undock_max_tilt = np.zeros(num_trials, dtype=np.float32)
        out_target_mm = 70.0
        act_filt.copy_(env.action_manager._prev_action if hasattr(env.action_manager, "_prev_action") else 0.0)

        for k in range(500):  # up to 10 s
            m = _trunk_metrics(env)
            gap_mm = apply_dock_forces(connected, anchor_undock, z0_hood_actual, yaw0_actual, fmax_N=mag_N, k_yaw=2.0, latched_mode=True)
            out_mm = (m["pos"][:, 0] - x_start_undock) * 1000.0

            newly_rel = (gap_mm > 4.0) & ~released & connected
            if bool(newly_rel.any()):
                for idx in torch.where(newly_rel)[0].tolist():
                    release_step[idx] = k
            released |= (gap_mm > 4.0)

            newly_out = (out_mm >= out_target_mm) & ~out_done & connected
            if bool(newly_out.any()):
                for idx in torch.where(newly_out)[0].tolist():
                    out_step[idx] = k
            out_done |= (out_mm >= out_target_mm)
            if bool((out_done | ~connected).all()):
                break

            err_yaw = wrap_to_pi(yaw0_actual - m["yaw_rad"])
            vx = torch.where(out_done, zeros, torch.full_like(zeros, 0.05))
            wz = torch.where(out_done, zeros, (1.5 * err_yaw).clamp(-0.30, 0.30))
            # Realistic undock-pop fallback: if still magnetically stuck after 2.0 s, add gentle yaw wiggle to peel magnet
            if k >= 100 and k < 220:
                stuck_mag = connected & ~released
                if bool(stuck_mag.any()):
                    wiggle = 0.25 if ((k // 25) % 2 == 0) else -0.25
                    wz = torch.where(stuck_mag, torch.full_like(wz, wiggle), wz)
            _set_cmd(env, vx, zeros, wz)
            scoot_step(undock_actor)
            dyaw_deg = torch.rad2deg(wrap_to_pi(m["yaw_rad"] - yaw0_actual).abs()).cpu().numpy()
            undock_max_yaw = np.maximum(undock_max_yaw, dyaw_deg)
            undock_max_tilt = np.maximum(undock_max_tilt, m["tilt_deg"].cpu().numpy())
            record("7. Undock (Pull Free)", f"scoot_undock.onnx | F={mag_N:.0f}N out={float(out_mm[0]):.0f}mm")

        m_after_undock = _trunk_metrics(env)
        final_out_mm = ((m_after_undock["pos"][:, 0] - x_start_undock) * 1000.0).cpu().numpy()
        clear_wrench()

        # Brief zero-cmd halt (0.3 s)
        for _ in range(15):
            _set_cmd(env, zeros, zeros, zeros)
            scoot_step(undock_actor)
            record("7. Undock (Pull Free)", "scoot_undock.onnx | halt")

        # Phase 7: Stand up with official xgoduck_sitstand.onnx (3.5 s, twist=[0,0,0])
        for _ in range(175):
            _set_cmd(env, zeros, zeros, zeros)
            env.step(sit_actor(env.observation_manager.compute_group("actor")))
            m = _trunk_metrics(env)
            record("8. Stand Up", f"sitstand.onnx | z={float(m['pos'][0,2])*1000:.1f}mm")

        m_stood = _trunk_metrics(env)
        stood_z_mm = (m_stood["pos"][:, 2] * 1000.0).cpu().numpy()
        stood_tilt_deg = m_stood["tilt_deg"].cpu().numpy()
        stood_ok = (stood_z_mm > 120.0) & (stood_tilt_deg < 20.0)

        # Phase 8: Walk away with official xgoduck_walk.onnx (3.0 s, vx=+0.25 m/s)
        xy_walk0 = m_stood["pos"][:, :2].clone()
        walk_max_tilt = np.zeros(num_trials, dtype=np.float32)
        for _ in range(150):
            m = _trunk_metrics(env)
            err_yaw = wrap_to_pi(-m["yaw_rad"])
            _set_cmd(env, torch.full_like(zeros, 0.25), zeros, (1.2 * err_yaw).clamp(-0.5, 0.5))
            env.step(walk_actor(env.observation_manager.compute_group("actor")))
            walk_max_tilt = np.maximum(walk_max_tilt, m["tilt_deg"].cpu().numpy())
            record("9. Walk Away", f"walk.onnx | x={float(m['pos'][0,0])*1000:.0f}mm")

        m_walk_end = _trunk_metrics(env)
        walk_mm = (torch.linalg.norm(m_walk_end["pos"][:, :2] - xy_walk0, dim=-1) * 1000.0).cpu().numpy()
        walk_end_z_mm = (m_walk_end["pos"][:, 2] * 1000.0).cpu().numpy()
        walked_ok = (walk_end_z_mm > 115.0) & (walk_max_tilt < 45.0) & (walk_mm > 150.0)

        rows = []
        for i in range(num_trials):
            rows.append(dict(
                trial=i,
                start=[round(float(x0[i]) * 1000, 1), round(float(y0[i]) * 1000, 1), round(float(yaw0_deg[i]), 1)],
                sat=[round(float(sat_x_mm[i]), 1), round(float(sat_y_mm[i]), 1), round(float(sat_yaw_deg[i]), 1), round(float(sat_z_mm[i]), 1)],
                docked=bool(docked_ok[i]),
                con_s=None if con_step[i] < 0 else round(float(con_step[i]) / 50.0, 2),
                dock_err_mm=[round(float(v), 1) for v in rel_docked_mm[i]],
                cross_dy_mm=None if np.isnan(cross_dy_mm[i]) else round(float(cross_dy_mm[i]), 1),
                cross_dz_mm=None if np.isnan(cross_dz_mm[i]) else round(float(cross_dz_mm[i]), 1),
                rest_drops=int(rest_drops[i]),
                disarm_drops=int(disarm_drops[i]),
                disarm_dz_mm=round(float(disarm_dz_mm[i]), 2),
                disarm_dpitch_deg=round(float(disarm_dpitch_deg[i]), 2),
                dock_hip_margin_deg=round(float(dock_hip_margin[i]), 1),
                rest_hip_margin_deg=round(float(rest_hip_margin[i]), 1),
                rest_hip_torque_Nm=round(float(rest_hip_torque[i]), 3),
                released=bool(release_step[i] >= 0),
                release_s=None if release_step[i] < 0 else round(float(release_step[i]) / 50.0, 2),
                out_mm=round(float(final_out_mm[i]), 1),
                out_ok=bool(final_out_mm[i] >= out_target_mm - 1.0),
                out_s=None if out_step[i] < 0 else round(float(out_step[i]) / 50.0, 2),
                undock_max_yaw_deg=round(float(undock_max_yaw[i]), 1),
                undock_max_tilt_deg=round(float(undock_max_tilt[i]), 1),
                stood_z_mm=round(float(stood_z_mm[i]), 1),
                stood=bool(stood_ok[i]),
                walk_mm=round(float(walk_mm[i]), 1),
                walked=bool(walked_ok[i]),
                full_cycle_ok=bool(docked_ok[i] and (rest_drops[i] == 0) and (release_step[i] >= 0) and (final_out_mm[i] >= out_target_mm - 1.0) and stood_ok[i] and walked_ok[i]),
            ))

        docked_rows = [r for r in rows if r["docked"]]
        valid_dy = [abs(r["cross_dy_mm"]) for r in rows if r["cross_dy_mm"] is not None]
        valid_dz = [abs(r["cross_dz_mm"]) for r in rows if r["cross_dz_mm"] is not None]
        summary = dict(
            dock_policy=dock_path.name,
            undock_policy=undock_path.name,
            dock_sha256=dock_meta["sha256"][:12],
            undock_sha256=undock_meta["sha256"][:12],
            trials=num_trials,
            seat_mu=seat_mu,
            mag_N=mag_N,
            vin=vin,
            realistic_dr=realistic_dr,
            rigid_dock=rigid_dock,
            fine_align=fine_align,
            funnel_walls=funnel_walls,
            max_attempts=max_attempts,
            scoot_alphas=[scoot_alpha_leg, scoot_alpha_head],
            disarm_s=disarm_s,
            wake_sit_s=wake_sit_s,
            dock_port_z_mm=round(dock_port_z * 1000.0, 1),
            port_z_std_mm=round(port_z_std_mm, 2),
            dock_hood_z0_mm=round(z0_hood_val * 1000.0, 1),
            docked_attempt_1=int(np.sum((dock_attempt == 1) & docked_ok)),
            docked_attempt_2=int(np.sum((dock_attempt >= 1) & (dock_attempt <= 2) & docked_ok)),
            docked_attempt_3=int(np.sum((dock_attempt >= 1) & (dock_attempt <= 3) & docked_ok)),
            elec_contact_12mm=sum(r["docked"] and abs(r["dock_err_mm"][1]) <= ELEC_DY_MM and abs(r["dock_err_mm"][2]) <= ELEC_DZ_MM for r in rows),
            elec_contact_5mm=sum(r["docked"] and abs(r["dock_err_mm"][1]) <= 5.0 and abs(r["dock_err_mm"][2]) <= ELEC_DZ_MM for r in rows),
            final_abs_dy_p50_p90_max_mm=[
                round(float(np.percentile([abs(r["dock_err_mm"][1]) for r in docked_rows], 50)), 1),
                round(float(np.percentile([abs(r["dock_err_mm"][1]) for r in docked_rows], 90)), 1),
                round(float(max(abs(r["dock_err_mm"][1]) for r in docked_rows)), 1),
            ] if docked_rows else None,
            final_abs_dz_p50_p90_max_mm=[
                round(float(np.percentile([abs(r["dock_err_mm"][2]) for r in docked_rows], 50)), 1),
                round(float(np.percentile([abs(r["dock_err_mm"][2]) for r in docked_rows], 90)), 1),
                round(float(max(abs(r["dock_err_mm"][2]) for r in docked_rows)), 1),
            ] if docked_rows else None,
            docked_22mm=sum(r["docked"] for r in rows),
            docked_15mm=sum(r["docked"] and r["cross_dy_mm"] is not None and abs(r["cross_dy_mm"]) <= 15.0 for r in rows),
            docked_10mm=sum(r["docked"] and r["cross_dy_mm"] is not None and abs(r["cross_dy_mm"]) <= 10.0 for r in rows),
            docked_5mm=sum(r["docked"] and r["cross_dy_mm"] is not None and abs(r["cross_dy_mm"]) <= 5.0 for r in rows),
            cross_abs_dy_p50_p90_mm=[round(float(np.percentile(valid_dy, 50)), 1), round(float(np.percentile(valid_dy, 90)), 1)] if valid_dy else None,
            cross_abs_dz_p50_p90_mm=[round(float(np.percentile(valid_dz, 50)), 1), round(float(np.percentile(valid_dz, 90)), 1)] if valid_dz else None,
            rest_clean=sum(r["docked"] and r["rest_drops"] == 0 for r in rows),
            disarm_clean=sum(r["docked"] and r["disarm_drops"] == 0 for r in rows),
            disarm_max_abs_dz_mm=round(max((abs(r["disarm_dz_mm"]) for r in docked_rows), default=0.0), 2),
            disarm_max_abs_dpitch_deg=round(max((abs(r["disarm_dpitch_deg"]) for r in docked_rows), default=0.0), 2),
            released=sum(r["docked"] and r["released"] for r in rows),
            out_ok=sum(r["docked"] and r["out_ok"] for r in rows),
            stood=sum(r["docked"] and r["stood"] for r in rows),
            walked=sum(r["docked"] and r["walked"] for r in rows),
            full_cycle_ok=sum(r["full_cycle_ok"] and r["disarm_drops"] == 0 for r in rows),
            median_con_s=round(float(np.median([r["con_s"] for r in docked_rows if r["con_s"] is not None])), 2) if docked_rows else None,
            median_release_s=round(float(np.median([r["release_s"] for r in docked_rows if r["release_s"] is not None])), 2) if any(r["release_s"] is not None for r in docked_rows) else None,
            max_release_s=max((r["release_s"] for r in docked_rows if r["release_s"] is not None), default=None),
            median_out_s=round(float(np.median([r["out_s"] for r in docked_rows if r["out_s"] is not None])), 2) if any(r["out_s"] is not None for r in docked_rows) else None,
            max_undock_yaw_deg=max((r["undock_max_yaw_deg"] for r in docked_rows), default=None),
            min_rest_hip_margin_deg=min((r["rest_hip_margin_deg"] for r in docked_rows), default=None),
            max_rest_hip_torque_Nm=round(max((r["rest_hip_torque_Nm"] for r in docked_rows), default=0.0), 3),
        )
        print("CLOSED_LOOP_SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)

        if record_video and frames_qpos:
            _render_cycle_video(
                env=env,
                frames_qpos=frames_qpos,
                frames_phase=frames_phase,
                frames_meta=frames_meta,
                video_path=save_video,
                montage_path=save_montage,
                mag_N=mag_N,
                seat_mu=seat_mu,
                dock_port_z=dock_port_z,
            )

        return dict(summary=summary, results=rows)
    finally:
        env.close()


def _render_cycle_video(
    env: ManagerBasedRlEnv,
    frames_qpos: list[np.ndarray],
    frames_phase: list[str],
    frames_meta: list[str],
    video_path: Path,
    montage_path: Path | None,
    mag_N: float,
    seat_mu: float,
    dock_port_z: float = DOCK_PORT_WORLD_Z,
):
    """Render recorded 50 Hz trajectory (25 fps every 2nd step) with virtual dock marker."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    mj_model = env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)
    origin0 = env.scene.terrain.env_origins[0].cpu().numpy()

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.68
    cam.elevation = -18.0
    cam.azimuth = 128.0

    video_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(mj_model, height=480, width=720)
    rendered_keyframes = {}
    phase_order = [
        "2. Walk Approach",
        "3. Turn 180 deg",
        "4. Sit Down",
        "5. Scoot Back-In",
        "6. Charging Rest",
        "7. Undock (Pull Free)",
        "8. Stand Up",
        "9. Walk Away",
    ]
    # Pick representative midpoint frame index for each phase
    phase_indices = {}
    for ph in phase_order:
        idxs = [i for i, p in enumerate(frames_phase) if p == ph]
        if idxs:
            pick = idxs[int(len(idxs) * (0.75 if "Sit" in ph or "Stand" in ph else 0.5))]
            phase_indices[pick] = ph

    try:
        with imageio.get_writer(video_path, fps=25, codec="libx264", quality=7, macro_block_size=16) as writer:
            for k in range(0, len(frames_qpos), 2):
                q = frames_qpos[k]
                mj_data.qpos[:] = q
                mj_data.qvel[:] = 0.0
                mujoco.mj_forward(mj_model, mj_data)
                cam.lookat[:] = [origin0[0] + 0.16, origin0[1], origin0[2] + 0.10]
                renderer.update_scene(mj_data, camera=cam)

                # Overlay a simple visual dock housing at x = origin0[0] - 0.035, y = origin0[1], z = 0.055
                scn = renderer.scene
                if scn.ngeom + 2 < scn.maxgeom:
                    # Dock base pedestal (blue-grey)
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(
                        g,
                        mujoco.mjtGeom.mjGEOM_BOX,
                        np.array([0.030, 0.055, 0.052], dtype=np.float64),
                        np.array([origin0[0] - 0.032, origin0[1], origin0[2] + 0.052], dtype=np.float64),
                        np.eye(3, dtype=np.float64).ravel(),
                        np.array([0.16, 0.42, 0.72, 0.90], dtype=np.float32),
                    )
                    scn.ngeom += 1
                    # Magnetic charging puck at exact port contact point (gold/amber)
                    g2 = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(
                        g2,
                        mujoco.mjtGeom.mjGEOM_CYLINDER,
                        np.array([0.012, 0.008, 0.0], dtype=np.float64),
                        np.array([origin0[0] - 0.004, origin0[1], origin0[2] + dock_port_z], dtype=np.float64),
                        np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64).ravel(),
                        np.array([0.95, 0.72, 0.12, 1.0], dtype=np.float32),
                    )
                    scn.ngeom += 1

                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle((0, 0, 720, 48), fill=(24, 28, 36))
                draw.text(
                    (12, 6),
                    f"XGO Duck + V5 Shell Auto-Charging | {frames_phase[k]} | t={k/50.0:.2f}s",
                    fill=(255, 255, 255),
                )
                draw.text(
                    (12, 26),
                    f"{frames_meta[k]}  |  seat_mu={seat_mu:.2f}  magnet={mag_N:.0f}N",
                    fill=(170, 220, 255),
                )
                writer.append_data(np.asarray(img))
                for cand in (k, k + 1):
                    if cand in phase_indices and phase_indices[cand] not in rendered_keyframes:
                        rendered_keyframes[phase_indices[cand]] = img.copy()

        print("VIDEO_WRITTEN:", video_path, flush=True)

        if montage_path is not None and rendered_keyframes:
            montage_path.parent.mkdir(parents=True, exist_ok=True)
            cols, rows = 4, 2
            tw, th = 360, 240
            sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 24))
            for idx, ph in enumerate(phase_order):
                im = rendered_keyframes.get(ph)
                if im is None:
                    continue
                im_s = im.resize((tw, th), Image.Resampling.LANCZOS)
                r_i, c_i = divmod(idx, cols)
                sheet.paste(im_s, (c_i * tw, r_i * th))
            sheet.save(montage_path)
            print("MONTAGE_WRITTEN:", montage_path, flush=True)
    finally:
        renderer.close()


def main():
    ap = argparse.ArgumentParser(description="XGO Duck Auto-Charging Closed-Loop Evaluator")
    ap.add_argument("--mode", choices=["battery", "closed_loop", "render"], required=True)
    ap.add_argument("--dock", type=Path, required=True, help="Docking ONNX policy")
    ap.add_argument("--undock", type=Path, default=None, help="Undocking ONNX policy (defaults to --dock)")
    ap.add_argument("--walk", type=Path, default=ROOT / "models" / "official" / "xgoduck_walk.onnx")
    ap.add_argument("--sitstand", type=Path, default=ROOT / "models" / "official" / "xgoduck_sitstand.onnx")
    ap.add_argument("--seat-mus", default="0.25,0.45,0.70")
    ap.add_argument("--seat-mu", type=float, default=0.45)
    ap.add_argument("--mag", type=float, default=4.0)
    ap.add_argument("--vin", type=float, default=7.6)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--wake-sit-s", type=float, default=0.5)
    ap.add_argument("--disarm-s", type=float, default=2.0)
    ap.add_argument("--no-dr", action="store_true", help="Disable realistic DR and obs noise")
    ap.add_argument("--scoot-alpha-leg", type=float, default=0.0)
    ap.add_argument("--scoot-alpha-head", type=float, default=0.0)
    ap.add_argument("--fine-align", action="store_true", help="Pre-turn AprilTag vy fine alignment to +-5 mm")
    ap.add_argument("--funnel-walls", action="store_true", help="Enable legacy analytical funnel wall contact")
    ap.add_argument("--rigid-dock", action="store_true", help="Enable 1:1 v1.2 MuJoCo rigid-body dock (NO virtual hood, real clip box, electrical contact criteria)")
    ap.add_argument("--dock-z-bed", type=float, default=DOCK_CAD_Z_BED, help="Fixed CAD dock strip center Z above floor (m)")
    ap.add_argument("--max-attempts", type=int, default=1, help="Max docking attempts with automatic stand-up retry")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--montage", type=Path, default=None)
    a = ap.parse_args()

    undock_path = a.undock or a.dock
    t0 = time.time()
    if a.mode == "battery":
        mus = [float(x) for x in a.seat_mus.split(",")]
        res = run_command_battery(a.dock, a.sitstand, mus, vin=a.vin)
    elif a.mode == "closed_loop":
        res = run_closed_loop(
            a.dock, undock_path, a.walk, a.sitstand,
            num_trials=a.trials, seat_mu=a.seat_mu, mag_N=a.mag, vin=a.vin, seed=a.seed,
            wake_sit_s=a.wake_sit_s, disarm_s=a.disarm_s, realistic_dr=not a.no_dr,
            scoot_alpha_leg=a.scoot_alpha_leg, scoot_alpha_head=a.scoot_alpha_head,
            fine_align=a.fine_align, funnel_walls=a.funnel_walls, rigid_dock=a.rigid_dock,
            dock_z_bed=a.dock_z_bed, max_attempts=a.max_attempts,
        )
    else:
        res = run_closed_loop(
            a.dock, undock_path, a.walk, a.sitstand,
            num_trials=1, seat_mu=a.seat_mu, mag_N=a.mag, vin=a.vin, seed=a.seed,
            noise_scale=0.0, wake_sit_s=a.wake_sit_s, disarm_s=a.disarm_s,
            realistic_dr=not a.no_dr, scoot_alpha_leg=a.scoot_alpha_leg,
            scoot_alpha_head=a.scoot_alpha_head, save_video=a.video, save_montage=a.montage,
        )
    res["elapsed_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("JSON_WRITTEN:", a.out, flush=True)


if __name__ == "__main__":
    main()
