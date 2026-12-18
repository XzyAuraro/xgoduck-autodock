"""Exact CAD-registered official V5 rear protective enclosure for XGO Duck MuJoCo specs.

Geometry source: LuwuDynamics/xgoduck_hardware@082243a2
  structure/V5_AUDIO_VIDEO_/V5_AUDIO_VIDEO_ENCLOSURE_FOR_V1P1.stl
Registration into official xgoduck_rl trunk_base frame (sub-0.012 mm residual across all 5 screws):
  - 3 rear M3 Arduino UNO Q standoff holes:
      (-24.136, -11.403), (-8.884, -62.203), (+19.056, -62.203) mm at X = -36.000 mm
  - 2 upper side M2 ear mounting holes on V5_AUDIO_VIDEO_BATTERY.stl:
      X = -27.842 mm, Z = +0.202 mm (0.000 mm Z residual, 0.24 mm per-side ear clearance)
  - Translation applied to raw STL (mm): (-225.254, -107.474, -37.465) mm, scaled to meters.
  - Resulting aligned bounds in trunk_base frame:
      X in [-60.52, -24.40] mm (+13.52 mm behind bare PCB X=-47.00 mm; 6.00 mm step at Z=-25.5 mm)
      Y in [-29.90, +29.89] mm (centered at Y=0 to 0.009 mm)
      Z in [-67.90, +7.08] mm (bottom flush with trunk_base Z=-68.00 mm)
Collision decomposition:
  - 2 exact convex hull meshes split at the true 6.00 mm rear step (Z = -25.8 mm),
    preserving upper (-60.52 mm) & lower (-54.52 mm) faces and rounded corners while eliminating
    the forward-ear phantom chord (ears sit >=1.12 mm inside ConvHull(trunk_base U upper)).
"""
from copy import deepcopy
from pathlib import Path
import numpy as np

# Exact tetrahedral mesh properties of v5_enclosure_v1p1_aligned_m.stl (trunk_base frame, meters)
ENCLOSURE_VOLUME_CM3 = 17.3262
ENCLOSURE_DEFAULT_MASS_KG = 0.022  # ~18g PLA/ABS (17.33 cm^3) + ~4g (3xM3x16 + 2xM2x6 screws)
ENCLOSURE_COM_M = np.array([-0.0499429436187073, -0.0016413216285352074, -0.03102985000244733], dtype=np.float64)
ENCLOSURE_FULLINERTIA_PER_KG = np.array([
    0.001036746857235463,
    0.0006147863965520869,
    0.0005319068417165007,
    -6.716983523653673e-06,
    3.239691529145262e-05,
    4.243321336906979e-06,
], dtype=np.float64)

# Original official trunk_base inertial (robot_allcollisions_backlash.xml, SolidWorks 2026-10-12)
TRUNK_M0 = 0.25
TRUNK_C0 = np.array([-0.012276, -1.265565997738796e-05, -0.01955284245744959], dtype=np.float64)
TRUNK_FULLI0 = np.array([
    0.0001577011579702192,
    0.0002228335849227176,
    0.0001870961143758062,
    5.082512236504458e-08,
    -4.243724208376558e-05,
    5.940001813752121e-08,
], dtype=np.float64)

ENCLOSURE_GEOM_NAMES = ('trunk_v5_upper_collision', 'trunk_v5_lower_collision')


def _fi_to_mat(fi):
    ixx, iyy, izz, ixy, ixz, iyz = fi
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)


def combined_trunk_inertial_v5(shell_mass_kg: float = ENCLOSURE_DEFAULT_MASS_KG, extra_rear_mass_kg: float = 0.0):
    """Exact parallel-axis combination of trunk_base + V5 enclosure mesh (+ optional extra rear hardware)."""
    m1 = float(shell_mass_kg) + float(extra_rear_mass_kg)
    if m1 <= 0.0:
        return TRUNK_M0, TRUNK_C0.copy(), TRUNK_FULLI0.copy()
    i0 = _fi_to_mat(TRUNK_FULLI0)
    i1 = _fi_to_mat(ENCLOSURE_FULLINERTIA_PER_KG * m1)
    c1 = ENCLOSURE_COM_M
    m_tot = TRUNK_M0 + m1
    c_tot = (TRUNK_M0 * TRUNK_C0 + m1 * c1) / m_tot
    d0 = TRUNK_C0 - c_tot
    d1 = c1 - c_tot
    i_tot = (
        i0 + TRUNK_M0 * (np.dot(d0, d0) * np.eye(3) - np.outer(d0, d0))
        + i1 + m1 * (np.dot(d1, d1) * np.eye(3) - np.outer(d1, d1))
    )
    fulli = np.array([i_tot[0, 0], i_tot[1, 1], i_tot[2, 2], i_tot[0, 1], i_tot[0, 2], i_tot[1, 2]], dtype=np.float64)
    return float(m_tot), c_tot, fulli


def patch_robot_cfg_with_v5_enclosure(
    robot_cfg,
    root_dir: Path,
    *,
    shell_mass_kg: float = ENCLOSURE_DEFAULT_MASS_KG,
    extra_rear_mass_kg: float = 0.0,
    add_visual: bool = False,
    maxhullvert: int = 64,
    foot_condim: int | None = None,
    foot_friction: tuple | None = None,
):
    """Attach exact CAD-aligned V5 rear protective enclosure to an mjlab EntityCfg."""
    import mujoco

    assets_dir = Path(root_dir) / 'assets' / 'official_v5_hardware'
    up_stl = assets_dir / 'v5_enclosure_v1p1_col_upper.stl'
    lo_stl = assets_dir / 'v5_enclosure_v1p1_col_lower.stl'
    vis_stl = assets_dir / 'v5_enclosure_v1p1_aligned_m.stl'
    assert up_stl.exists() and lo_stl.exists(), f'Missing V5 enclosure collision STLs in {assets_dir}'

    orig_spec_fn = robot_cfg.spec_fn
    m_new, c_new, fulli_new = combined_trunk_inertial_v5(shell_mass_kg, extra_rear_mass_kg)

    def patched_spec_fn():
        spec = orig_spec_fn()
        trunk = spec.body('trunk_base')
        trunk.mass = m_new
        trunk.ipos = c_new.tolist()
        trunk.fullinertia = fulli_new.tolist()

        for mesh_name, stl_path, geom_name in (
            ('v5_enclosure_upper', up_stl, 'trunk_v5_upper_collision'),
            ('v5_enclosure_lower', lo_stl, 'trunk_v5_lower_collision'),
        ):
            mesh = spec.add_mesh()
            mesh.name = mesh_name
            mesh.file = str(stl_path)
            mesh.maxhullvert = int(maxhullvert)
            g = trunk.add_geom()
            g.name = geom_name
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = mesh_name
            g.group = 3
            g.contype = 3
            g.conaffinity = 2
            g.condim = 1
            g.rgba = [0.28, 0.30, 0.33, 0.9]

        if add_visual and vis_stl.exists():
            mesh = spec.add_mesh()
            mesh.name = 'v5_enclosure_visual'
            mesh.file = str(vis_stl)
            g = trunk.add_geom()
            g.name = 'trunk_v5_visual'
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = 'v5_enclosure_visual'
            g.group = 2
            g.contype = 0
            g.conaffinity = 0
            g.rgba = [0.25, 0.27, 0.30, 1.0]
        return spec

    robot_cfg.spec_fn = patched_spec_fn

    # Match both V5 collision geoms BEFORE the '.*_collision' wildcard so they inherit exact trunk_collision masks
    v5_pat = r'^trunk_v5_(upper|lower)_collision$'
    new_colls = []
    for col in robot_cfg.collisions:
        c2 = deepcopy(col)
        if isinstance(c2.contype, dict):
            # Support both XGODUCK_COLLISION ('^(trunk_collision|head_collision)$') and XGODUCK_GETUP_COLLISION ('^trunk_collision$')
            trunk_ct = c2.contype.get(r'^trunk_collision$', c2.contype.get(r'^(trunk_collision|head_collision)$', 3))
            c2.contype = {v5_pat: trunk_ct, **c2.contype}
        if isinstance(c2.conaffinity, dict):
            trunk_ca = c2.conaffinity.get(r'^trunk_collision$', c2.conaffinity.get(r'^(trunk_collision|head_collision)$', 2))
            c2.conaffinity = {v5_pat: trunk_ca, **c2.conaffinity}
        if foot_condim is not None and isinstance(c2.condim, dict):
            c2.condim[r'^(left|right)_foot_collision$'] = int(foot_condim)
        if foot_friction is not None and isinstance(c2.friction, dict):
            c2.friction[r'^(left|right)_foot_collision$'] = tuple(foot_friction)
        new_colls.append(c2)
    robot_cfg.collisions = tuple(new_colls)
    return dict(
        shell_mass_kg=float(shell_mass_kg),
        extra_rear_mass_kg=float(extra_rear_mass_kg),
        trunk_mass_kg=m_new,
        trunk_ipos_m=c_new.tolist(),
        maxhullvert=int(maxhullvert),
    )
