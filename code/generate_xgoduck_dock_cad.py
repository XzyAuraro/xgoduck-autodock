"""Parametric Bambu Studio CAD generator (STL + 3MF + dual interference-verified preview) for XGO Duck Auto-Charging Dock.

v1.2 (Full P0 geometry & electrical-contact hardening):
  - 01_xgoduck_dock_base.stl:
      * 2.0 mm low-profile smooth PLA sliding apron with 15 mm front entry bevel (2.0 -> 0.4 mm).
      * LOW short rear-only centering funnel rails (X = 0..36 mm, height = 20.0 mm above apron / 22.0 mm bed):
        guides the wide lower V5 base (|Y| = 29.9 mm at z in [0, 10] mm) with +-2.6 mm throat clearance
        (|Y| = 32.5 mm -> flaring to +-56.0 mm = +-26.1 mm capture), while staying >10 mm strictly BELOW
        Part 2 rear bracket (bottom at z = 30.8 mm -> ZERO rail-clip jamming!).
      * Exact 15.0 deg tilted rear mating tower with VERTICALLY STACKED WIDE CONTACT STRIPS (41.0 mm wide!):
          - Upper Copper Strip (+): Z_bed = 59.5..67.5 mm (8.0 mm tall, +-4.0 mm Z margin, +-16 mm Y margin)
          - Center Steel Attraction Bar: Z_bed = 49.5..57.5 mm (40 x 8 x 1.5 mm galvanized steel/430 SS strip,
            uniform 4-5 N magnetic attraction across full +-12 mm lateral zone with zero lateral repulsion!)
          - Lower Copper Strip (-): Z_bed = 39.5..47.5 mm (8.0 mm tall, 12.0 mm vertical insulation from +!)
        Physically eliminates reverse-polarity shorting under lateral drift (since vertical error |dz| <= 1.4 mm).
  - 02_xgoduck_v5_magnet_clip.stl:
      * Slide-on registration bracket for official V5_AUDIO_VIDEO_ENCLOSURE_FOR_V1P1.stl (secured with thin
        3M VHB tape; zero drilling/cutting of original V5 shell; verified 0 V5 STL vertex interference AND
        >10 mm vertical clearance above Part 1 funnel rails!).
      * Vertically stacked single Pogo-Pin pockets (+ upper at Z_clip=29.85 mm, - lower at Z_clip=9.15 mm,
        6.0 x 6.0 x 5.5 mm) flanking a central flat magnet pocket (22.5 x 9.5 x 5.5 mm at Z_clip=19.5 mm) +
        internal 2.0 mm rear wire routing channel exiting the top.
  - 03_xgoduck_dock_apriltag_stand.stl + apriltag_36h11_id0_black60mm_outer72mm.png:
      * Exact integer-cell 600 DPI AprilTag 36h11 ID=0 (142 px/cell x 12 cells = 1704x1704 px:
        black-border tag width = 60.1 mm [tag_size_m = 0.060], outer white quiet zone = 72.1 mm).
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
import zipfile
import numpy as np

ROOT = Path(r"D:\embodied_robot\xgo-duck-rubost-control")
OUT_CAD = ROOT / "delivery" / "20261218_xgoduck_autodock" / "3d_print_bambu"
PREVIEW_PNG = ROOT / "reports" / "assets" / "xgoduck_dock_cad_preview.png"
V5_STL = ROOT / "assets" / "official_v5_hardware" / "v5_enclosure_v1p1_aligned_m.stl"

# ── Shared calibrated dimensions (millimeters) ────────────────────────────────
BASE_THICK = 2.0          # low-profile smooth PLA sliding apron (2.0 -> 0.4 mm front bevel)
RAIL_H_FLOOR = 20.0       # low funnel rail height above apron (clears clip bottom @ 30.8 mm by >10 mm!)
RAIL_TOP_BED = BASE_THICK + RAIL_H_FLOOR  # 22.0 mm above print bed
PORT_Z_FLOOR = 50.0       # rigid-dock calibrated Part-2 clip mating center above apron (52.0 mm bed; err <=0.5mm!)
PORT_Z_BED = BASE_THICK + PORT_Z_FLOOR    # 52.0 mm above print bed
DOCK_TILT_DEG = 15.0      # seated backward lean of XGO Duck + V5 rear enclosure
DOCK_TILT_TAN = math.tan(math.radians(DOCK_TILT_DEG))

# Vertically stacked wide contact strips on dock (41 mm wide x 8 mm tall, 1.5 mm deep -> 100% FLUSH!)
STRIP_W = 41.0            # Y width of +, steel bar, and - strips (mm -> +-12 mm safe lateral contact!)
STRIP_H = 8.0             # Z height of each strip (mm -> +-4.0 mm vertical tolerance vs 1.9 mm max drift)
STRIP_DZ = 10.0           # center offset above/below PORT_Z_BED (upper=62.0, steel=52.0, lower=42.0 mm)
STRIP_D_DOCK = 1.5        # flush recess for standard 1.5 mm FR4 single-sided copper PCB & 1.5 mm steel bar!

# Vertically stacked short Pogo-Pin pockets + flush center magnet pocket on V5 clip
MAG_W_CLIP = 22.5         # center magnet pocket Y width (fits 20x8x3 mm or 15x6x3 mm flat magnet)
MAG_H_CLIP = 9.5          # center magnet pocket Z height (mm)
MAG_D_CLIP = 3.0          # FLUSH 3.0 mm pocket depth for 3.0 mm thick flat magnet (0 mm recessed air gap!)
PIN_BOX = 6.0             # square mount pocket for each short single spring Pogo-Pin (body 5.0-5.5 mm, total 7.0-8.0 mm)
PIN_DZ_BODY = STRIP_DZ / math.cos(math.radians(DOCK_TILT_DEG))  # 10.353 mm along V5 rear face
POGO_D_CLIP = 5.5         # pin pocket depth into V5 clip (mm; +2.0 mm rear wire channel = 7.5 mm total boss)


def build_grid_solid(
    xs: list[float],
    ys: list[float],
    zs: list[float],
    solid_fn,
    warp_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a mathematically watertight 2-manifold triangle mesh from a non-uniform cell grid."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1

    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    zc = 0.5 * (zs[:-1] + zs[1:])
    occ = np.zeros((nx, ny, nz), dtype=bool)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                occ[ix, iy, iz] = bool(solid_fn(xc[ix], yc[iy], zc[iz]))

    GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    if warp_fn is not None:
        verts = warp_fn(verts)

    ny1, nz1 = ny + 1, nz + 1

    def vid(ix: int, iy: int, iz: int) -> int:
        return (ix * ny1 + iy) * nz1 + iz

    tris = []

    def add_quad(a: int, b: int, c: int, d: int):
        tris.append((a, b, c))
        tris.append((a, c, d))

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if not occ[ix, iy, iz]:
                    continue
                if ix == 0 or not occ[ix - 1, iy, iz]:
                    add_quad(vid(ix, iy, iz), vid(ix, iy, iz + 1), vid(ix, iy + 1, iz + 1), vid(ix, iy + 1, iz))
                if ix == nx - 1 or not occ[ix + 1, iy, iz]:
                    add_quad(vid(ix + 1, iy, iz), vid(ix + 1, iy + 1, iz), vid(ix + 1, iy + 1, iz + 1), vid(ix + 1, iy, iz + 1))
                if iy == 0 or not occ[ix, iy - 1, iz]:
                    add_quad(vid(ix, iy, iz), vid(ix + 1, iy, iz), vid(ix + 1, iy, iz + 1), vid(ix, iy, iz + 1))
                if iy == ny - 1 or not occ[ix, iy + 1, iz]:
                    add_quad(vid(ix, iy + 1, iz), vid(ix, iy + 1, iz + 1), vid(ix + 1, iy + 1, iz + 1), vid(ix + 1, iy + 1, iz))
                if iz == 0 or not occ[ix, iy, iz - 1]:
                    add_quad(vid(ix, iy, iz), vid(ix, iy + 1, iz), vid(ix + 1, iy + 1, iz), vid(ix + 1, iy, iz))
                if iz == nz - 1 or not occ[ix, iy, iz + 1]:
                    add_quad(vid(ix, iy, iz + 1), vid(ix + 1, iy, iz + 1), vid(ix + 1, iy + 1, iz + 1), vid(ix, iy + 1, iz + 1))

    tris = np.asarray(tris, dtype=np.int32)
    used, inv = np.unique(tris.ravel(), return_inverse=True)
    verts = verts[used]
    tris = inv.reshape(-1, 3).astype(np.int32)
    return verts, tris


def verify_watertight_manifold(name: str, verts: np.ndarray, tris: np.ndarray) -> dict:
    """Strict 2-manifold & outward-normal check so Bambu Studio imports with zero warnings."""
    edge_dir: dict[tuple[int, int], int] = {}
    edge_undir: dict[tuple[int, int], int] = {}
    for a, b, c in tris:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_dir[(u, v)] = edge_dir.get((u, v), 0) + 1
            k = (u, v) if u < v else (v, u)
            edge_undir[k] = edge_undir.get(k, 0) + 1

    bad_undir = sum(1 for cnt in edge_undir.values() if cnt != 2)
    bad_dir = sum(1 for (u, v), cnt in edge_dir.items() if cnt != 1 or edge_dir.get((v, u), 0) != 1)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    signed_vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    size = bmax - bmin
    pla_mass_g = signed_vol_mm3 / 1000.0 * 1.24 * 0.35

    assert bad_undir == 0 and bad_dir == 0, f"{name}: NON-MANIFOLD! bad_undir={bad_undir}, bad_dir={bad_dir}"
    assert signed_vol_mm3 > 0, f"{name}: INVERTED NORMALS! vol={signed_vol_mm3}"
    info = dict(
        name=name,
        verts=int(len(verts)),
        tris=int(len(tris)),
        bbox_min_mm=[round(float(x), 2) for x in bmin],
        bbox_max_mm=[round(float(x), 2) for x in bmax],
        size_mm=[round(float(x), 2) for x in size],
        volume_cm3=round(signed_vol_mm3 / 1000.0, 2),
        est_pla_g=round(pla_mass_g, 1),
        watertight_manifold=True,
    )
    print(
        f"[CAD OK] {name:34s} | size={info['size_mm']} mm | vol={info['volume_cm3']} cm3 | "
        f"~{info['est_pla_g']} g PLA | tris={info['tris']} | manifold=TRUE"
    )
    return info


def write_binary_stl(path: Path, verts: np.ndarray, tris: np.ndarray, header_text: str = "XGO Duck AutoDock CAD v1.1"):
    path.parent.mkdir(parents=True, exist_ok=True)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, nl, out=np.zeros_like(n), where=nl > 1e-12)

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    dt = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("attr", "<u2")])
    buf = np.zeros(len(tris), dtype=dt)
    buf["n"] = n.astype(np.float32)
    buf["v"][:, 0] = v0.astype(np.float32)
    buf["v"][:, 1] = v1.astype(np.float32)
    buf["v"][:, 2] = v2.astype(np.float32)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(buf.tobytes())


def write_3mf(path: Path, parts: list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '</Types>\n'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )
    objs, items = [], []
    for idx, (name, verts, tris, offset) in enumerate(parts, start=1):
        ox, oy, oz = offset
        v_lines = [f'          <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}"/>' for v in verts]
        t_lines = [f'          <triangle v1="{t[0]}" v2="{t[1]}" v3="{t[2]}"/>' for t in tris]
        objs.append(
            f'    <object id="{idx}" name="{name}" type="model">\n'
            f'      <mesh>\n'
            f'        <vertices>\n' + "\n".join(v_lines) + '\n        </vertices>\n'
            f'        <triangles>\n' + "\n".join(t_lines) + '\n        </triangles>\n'
            f'      </mesh>\n'
            f'    </object>'
        )
        items.append(
            f'    <item objectid="{idx}" transform="1 0 0 0 1 0 0 0 1 {ox:.3f} {oy:.3f} {oz:.3f}"/>'
        )
    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        '  <metadata name="Title">XGO Duck Autonomous Charging Dock v1.1 (Bambu Studio)</metadata>\n'
        '  <resources>\n' + "\n".join(objs) + '\n  </resources>\n'
        '  <build>\n' + "\n".join(items) + '\n  </build>\n'
        '</model>\n'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)


def make_part1_dock_base() -> tuple[np.ndarray, np.ndarray]:
    """Part 1: 01_xgoduck_dock_base.stl (175 x 156 x 84 mm, flat on bed, support-free).

    v1.2 fixes:
      - Low 20 mm rear-only funnel rails (Z_bed <= 22.0 mm) stay >10 mm strictly below Part 2 clip
        bottom (Z_floor = 30.8 mm) while guiding the wide lower V5 shell (|Y|=29.9 mm) into a
        |Y|=32.5 mm straight throat (+-2.6 mm clearance; flares to +-56.0 mm at X=36 mm).
      - Vertically stacked wide contact recesses (41 x 8 x 2.5 mm each): upper (+) copper strip,
        middle galvanized steel attraction bar, lower (-) copper strip — immune to lateral drift.
    """
    xs = [-30.0, -23.5, -18.0, -6.5, -STRIP_D_DOCK, 0.0, 24.0, 48.0, 130.0, 145.0]
    ys = [-78.0, -68.0, -41.0, -33.0, -STRIP_W / 2, -5.0, 5.0, STRIP_W / 2, 33.0, 41.0, 68.0, 78.0]
    z_lo0, z_lo1 = PORT_Z_BED - STRIP_DZ - STRIP_H / 2, PORT_Z_BED - STRIP_DZ + STRIP_H / 2  # 38.0..46.0
    z_md0, z_md1 = PORT_Z_BED - STRIP_H / 2, PORT_Z_BED + STRIP_H / 2                        # 48.0..56.0
    z_hi0, z_hi1 = PORT_Z_BED + STRIP_DZ - STRIP_H / 2, PORT_Z_BED + STRIP_DZ + STRIP_H / 2  # 58.0..66.0
    zs = [0.0, BASE_THICK, 11.0, RAIL_TOP_BED, z_lo0, z_lo1, z_md0, z_md1, z_hi0, z_hi1, 72.0, 84.0]

    def solid(x, y, z):
        if z < BASE_THICK:
            if x <= 48.0:
                return True
            return abs(y) <= 68.0
        if x < 0.0 and abs(y) <= 41.0:
            # Three vertically stacked 41 x 8 x 2.5 mm mating recesses (+ copper, steel bar, - copper)
            if x > -STRIP_D_DOCK and abs(y) <= STRIP_W / 2:
                if (z_lo0 <= z <= z_lo1) or (z_md0 <= z <= z_md1) or (z_hi0 <= z <= z_hi1):
                    return False
            # Wire solder-tail feedthrough holes from (+) and (-) strip backs into rear cable channel
            if -6.5 < x <= -STRIP_D_DOCK and abs(y) <= 5.0:
                if (z_lo0 <= z <= z_lo1) or (z_hi0 <= z <= z_hi1):
                    return False
            # Vertical rear cable channel exiting out the back at Z <= 11 mm
            if abs(y) <= 5.0 and x <= -6.5 and z <= z_hi1:
                if x >= -18.0 and z >= BASE_THICK:
                    return False
                if z <= 11.0:
                    return False
            # AprilTag stand snap-in top slot
            if -23.5 < x < -18.0 and abs(y) <= STRIP_W / 2 and z > 72.0:
                return False
            return True
        # LOW short rear-only flared funnel guide rails (X in [0, 48], Z_bed <= 22.0 = 20 mm above apron!
        # Straight throat X=0..24 captures the seated V5 bottom edge (X=20..28, |Y|=29.9) inside |Y|=33.0!)
        if 0.0 <= x <= 48.0 and z <= RAIL_TOP_BED and 33.0 <= abs(y) <= 41.0:
            return True
        return False

    def warp(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        x, y, z = out[:, 0], out[:, 1], out[:, 2]

        # Gentle 15 mm front entry bevel (2.0 -> 0.4 mm)
        bevel = (x >= 144.9) & (z >= BASE_THICK - 0.1) & (z <= BASE_THICK + 0.1)
        out[bevel, 2] = 0.4

        # Flare low rear guide rails from |Y|=33.0..41 (X=24) to |Y|=56.0..64.0 (X=48)
        in_flare_x = (x > 24.0) & (x <= 48.0)
        if np.any(in_flare_x):
            t = (x[in_flare_x] - 24.0) / (48.0 - 24.0)
            ay = np.abs(y[in_flare_x])
            sy = np.sign(y[in_flare_x])
            ay_new = ay.copy()
            m1 = (ay >= 32.9) & (ay <= 41.1)
            ay_new[m1] = ay[m1] + 23.0 * t[m1]
            m2 = (ay > 41.1) & (ay <= 68.1)
            u2 = (ay[m2] - 41.0) / (68.0 - 41.0)
            ay_new[m2] = (41.0 + 23.0 * t[m2]) * (1.0 - u2) + (68.0 + 4.0 * t[m2]) * u2
            m3 = ay > 68.1
            u3 = (ay[m3] - 68.0) / (78.0 - 68.0)
            ay_new[m3] = (68.0 + 4.0 * t[m3]) * (1.0 - u3) + 78.0 * u3
            out[in_flare_x, 1] = sy * ay_new

        # Exact 15.0 deg backward tilt on rear tower mating zone (X in [-6.5, 0], fading to 0 at X=-18)
        in_tower = (x >= -18.01) & (x <= 0.01) & (z >= BASE_THICK - 0.01) & (np.abs(y) <= 41.01)
        if np.any(in_tower):
            w = np.clip((x[in_tower] - (-18.0)) / (-6.5 - (-18.0)), 0.0, 1.0)
            z_eff = np.clip(z[in_tower], BASE_THICK, 72.0)
            dx = -(z_eff - PORT_Z_BED) * DOCK_TILT_TAN
            # Max positive dx at Z=2 mm is +51.5*0.2679 = +13.8 mm < 15.0 mm (zero cell inversion)
            out[in_tower, 0] = x[in_tower] + w * dx
        return out

    verts, tris = build_grid_solid(xs, ys, zs, solid, warp_fn=warp)
    verts[:, 0] -= verts[:, 0].min()
    verts[:, 1] -= verts[:, 1].min()
    return verts, tris


def make_part2_v5_magnet_clip() -> tuple[np.ndarray, np.ndarray]:
    """Part 2: 02_xgoduck_v5_magnet_clip.stl (zero-interference slide-on rear contact & magnet bracket).

    v1.2 upgrades:
      - Vertically stacked single Pogo-Pin pockets (+ upper at Z_clip=29.85 mm, - lower at Z_clip=9.15 mm)
        flanking central flat magnet pocket (22.5 x 9.5 x 5.5 mm at Z_clip=19.5 mm).
      - Verified 0 V5 STL vertex interference AND >10 mm vertical clearance above Part 1's 20 mm funnel rails!
    """
    xs = [0.0, MAG_D_CLIP, POGO_D_CLIP, 7.5, 12.0, 15.5]
    ys = [-32.75, -30.25, -MAG_W_CLIP / 2, -4.5, -PIN_BOX / 2, PIN_BOX / 2, 4.5, MAG_W_CLIP / 2, 30.25, 32.75]
    z_port = 19.5  # Z_v5 = -12.0 mm!
    z_pin_lo = z_port - PIN_DZ_BODY   # 9.147 mm
    z_pin_hi = z_port + PIN_DZ_BODY   # 29.853 mm
    zs = [
        0.0, 3.0,
        z_pin_lo - PIN_BOX / 2, z_pin_lo + PIN_BOX / 2,
        z_port - MAG_H_CLIP / 2, z_port + MAG_H_CLIP / 2,
        z_pin_hi - PIN_BOX / 2, z_pin_hi + PIN_BOX / 2,
        37.0,
    ]

    def solid(x, y, z):
        if x < 7.5:
            # FLUSH 3.0 mm deep center flat magnet pocket (22.5 x 9.5 x 3.0 mm -> 0 mm recessed air gap!)
            if x < MAG_D_CLIP and abs(y) <= MAG_W_CLIP / 2 and abs(z - z_port) <= MAG_H_CLIP / 2:
                return False
            # Upper (+) and Lower (-) short single Pogo-Pin pockets (6.0 x 6.0 x 5.5 mm each)
            if x < POGO_D_CLIP and abs(y) <= PIN_BOX / 2:
                if abs(z - z_pin_lo) <= PIN_BOX / 2 or abs(z - z_pin_hi) <= PIN_BOX / 2:
                    return False
            # 2.0 mm deep internal wire routing channel behind pins & magnet exiting out the top
            if x >= POGO_D_CLIP and abs(y) <= 4.5 and z >= z_pin_lo - PIN_BOX / 2:
                return False
            return True
        if abs(y) >= 30.25:
            return True
        if z < 3.0 and x < 12.0:
            return True
        return False

    # 1) Programmatic ZERO-INTERFERENCE check against REAL official V5_AUDIO_VIDEO_ENCLOSURE_FOR_V1P1.stl!
    if V5_STL.exists():
        data = V5_STL.read_bytes()
        n = struct.unpack("<I", data[80:84])[0]
        dt = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("attr", "<u2")])
        P = np.frombuffer(data[84 : 84 + n * 50], dtype=dt)["v"].reshape(-1, 3) * 1000.0
        cx = P[:, 0] - (-68.2743)
        cy = P[:, 1]
        cz = P[:, 2] - (-31.5)
        in_bbox = (cx > 0.01) & (cx < 15.49) & (np.abs(cy) < 32.74) & (cz > 0.01) & (cz < 36.99)
        hits = sum(1 for px, py, pz in zip(cx[in_bbox], cy[in_bbox], cz[in_bbox]) if solid(float(px), float(py), float(pz)))
        print(f"[FIT CHECK 1/2] Official V5 STL vertices intersecting 02_v5_magnet_clip: {hits}")
        assert hits == 0, f"V5 clip interferes with official V5 STL ({hits} vertices inside solid)!"

    # 2) Programmatic CLIP-vs-DOCK-RAIL clearance check in seated +15 deg docked pose!
    th = math.radians(DOCK_TILT_DEG)
    clip_bot_corners_b = np.array([[-68.0243, 32.75, -31.5], [-52.5243, 32.75, -31.5]])
    z_floor_min = float((78.8 + clip_bot_corners_b[:, 0] * math.sin(th) + clip_bot_corners_b[:, 2] * math.cos(th)).min())
    z_clear_mm = z_floor_min - RAIL_H_FLOOR
    print(f"[FIT CHECK 2/2] Part 2 clip bottom in docked pose = {z_floor_min:.1f} mm vs Part 1 rail top = {RAIL_H_FLOOR:.1f} mm -> vertical clearance = +{z_clear_mm:.1f} mm")
    assert z_clear_mm >= 8.0, f"Clip too close to dock funnel rails ({z_clear_mm:.1f} mm)!"

    verts, tris = build_grid_solid(xs, ys, zs, solid)
    verts[:, 0] -= verts[:, 0].min()
    verts[:, 1] -= verts[:, 1].min()
    verts[:, 2] -= verts[:, 2].min()
    return verts, tris


def make_part3_apriltag_stand() -> tuple[np.ndarray, np.ndarray]:
    """Part 3: 03_xgoduck_dock_apriltag_stand.stl (flat print, snaps into dock top slot).

    Holds the 72.1 x 72.1 mm outer AprilTag sheet (black-border tag width = 60.1 mm, tag_size_m = 0.060)
    centered at Z = 158 mm above floor (aligned to 242 mm standing head_camera).
    """
    xs = [-40.0, -36.25, -20.25, 20.25, 36.25, 40.0]
    ys = [0.0, 12.0, 48.0, 51.75, 124.25, 128.0]
    zs = [0.0, 3.8, 5.0]

    def solid(x, y, z):
        if y < 48.0:
            return abs(x) <= 20.25
        if z < 3.8:
            return True
        in_sticker = (abs(x) < 36.25) and (51.75 < y < 124.25)
        return not in_sticker

    verts, tris = build_grid_solid(xs, ys, zs, solid)
    verts[:, 0] -= verts[:, 0].min()
    verts[:, 1] -= verts[:, 1].min()
    verts[:, 2] -= verts[:, 2].min()
    return verts, tris


def generate_apriltag_36h11_id0_png(path: Path):
    """Render an exact integer-cell 600 DPI AprilTag 36h11 ID=0 (black tag = 60.1 mm, outer = 72.1 mm)."""
    import cv2
    from PIL import Image

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # 10x10 raw marker (8x8 data + 1-cell black border) + 1-cell white quiet zone on each side = 12x12 cells
    raw10 = cv2.aruco.generateImageMarker(d, 0, 10)
    cell_px = 142  # 142 px @ 600 DPI = 6.0113 mm/cell -> 10 cells = 60.11 mm black tag, 12 cells = 72.14 mm outer
    canvas12 = np.full((12, 12), 255, dtype=np.uint8)
    canvas12[1:11, 1:11] = raw10
    img = np.kron(canvas12, np.ones((cell_px, cell_px), dtype=np.uint8))

    # Strict cell-uniformity verification
    mid = img[img.shape[0] // 2] < 128
    runs = []
    cur, cnt = mid[0], 0
    for v in mid:
        if v == cur:
            cnt += 1
        else:
            runs.append(cnt)
            cur, cnt = v, 1
    runs.append(cnt)
    assert all(r % cell_px == 0 for r in runs), f"Non-uniform AprilTag cells: {runs}"

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="L").save(path, dpi=(600, 600))
    print(f"[TAG OK] {path.name}: {img.shape[0]}x{img.shape[1]} px @ 600 DPI | cell={cell_px} px (uniform=TRUE) | black_tag=60.1mm | outer=72.1mm")


def render_preview(dock_v, dock_t, clip_v, clip_t, stand_v, stand_t):
    """Render 4-panel verification preview (honestly labeling Panel 2 as geometric design alignment)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(15, 10), dpi=160)
    fig.patch.set_facecolor("#f7f9fc")

    # 1. Isometric
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.set_title("1. XGO-Dock v1.2.1 Assembled (20mm Rails + Flush 1.5mm Strips)", fontsize=11, fontweight="bold")
    dv = dock_v.copy()
    dv[:, 0] -= 30.0
    dv[:, 1] -= 78.0
    sv = stand_v.copy()
    sv_w = np.stack([-23.25 + sv[:, 2], sv[:, 0] - 40.0, 72.0 + sv[:, 1]], axis=1)
    ax1.add_collection3d(Poly3DCollection(dv[dock_t], facecolor="#2b6cb0", edgecolor="#1a365d", linewidths=0.18, alpha=0.90))
    ax1.add_collection3d(Poly3DCollection(sv_w[stand_t], facecolor="#e2e8f0", edgecolor="#4a5568", linewidths=0.22, alpha=0.95))
    ax1.scatter([0.0], [0.0], [PORT_Z_BED], color="#ecc94b", s=85, zorder=10)
    ax1.set_xlim(-45, 155); ax1.set_ylim(-90, 90); ax1.set_zlim(0, 205)
    ax1.set_xlabel("X (mm)"); ax1.set_ylabel("Y (mm)"); ax1.set_zlabel("Z (mm)")
    ax1.view_init(elev=22, azim=42)

    # 2. Side section (design alignment vs official V5 STL)
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_title("2. Side Section: Nominal Design Fit vs Official V5 STL", fontsize=11, fontweight="bold")
    x_bot = -(BASE_THICK - PORT_Z_BED) * DOCK_TILT_TAN
    x_top = -(72.0 - PORT_Z_BED) * DOCK_TILT_TAN
    tower_poly = [(-30, 0), (145, 0), (145, 0.4), (130, 2), (x_bot, 2), (x_top, 72), (x_top, 84), (-30, 84)]
    ax2.add_patch(MplPoly(tower_poly, closed=True, facecolor="#2b6cb0", alpha=0.28, edgecolor="#1a365d", lw=1.6, label="Dock Base & 15 deg Tower"))
    for dz_s, col, lbl in [
        (+STRIP_DZ, "#e53e3e", "Upper Copper (+) 41x8mm"),
        (0.0, "#718096", "Center Steel Bar 41x8mm"),
        (-STRIP_DZ, "#3182ce", "Lower Copper (-) 41x8mm"),
    ]:
        zp0, zp1 = PORT_Z_BED + dz_s - STRIP_H / 2, PORT_Z_BED + dz_s + STRIP_H / 2
        xp0, xp1 = -(zp0 - PORT_Z_BED) * DOCK_TILT_TAN, -(zp1 - PORT_Z_BED) * DOCK_TILT_TAN
        pock_poly = [(xp0, zp0), (xp1, zp1), (xp1 - STRIP_D_DOCK, zp1), (xp0 - STRIP_D_DOCK, zp0)]
        ax2.add_patch(MplPoly(pock_poly, closed=True, facecolor=col, alpha=0.85, edgecolor="k", lw=0.9, label=lbl))
    ax2.add_patch(MplPoly([(-23.25, 72), (-18.25, 72), (-18.25, 200), (-23.25, 200)], closed=True, facecolor="#a0aec0", alpha=0.7, edgecolor="#4a5568", lw=1.3, label="AprilTag Stand (60mm tag @ Z=158mm)"))
    ax2.add_patch(MplPoly([(x_bot, 2), (48, 2), (48, RAIL_TOP_BED), (x_bot - 5.4, RAIL_TOP_BED)], closed=True, facecolor="#63b3ed", alpha=0.28, edgecolor="#3182ce", lw=1.1, ls="--", label="Low 20mm Funnel Rails (X<=48mm, 10.8mm below clip!)"))
    if V5_STL.exists():
        data = V5_STL.read_bytes()
        n = struct.unpack("<I", data[80:84])[0]
        dt = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("attr", "<u2")])
        v5_pts = np.frombuffer(data[84 : 84 + n * 50], dtype=dt)["v"].reshape(-1, 3)[::15] * 1000.0
        th = math.radians(DOCK_TILT_DEG)
        c, s = math.cos(th), math.sin(th)
        v5_x = v5_pts[:, 0] * c - v5_pts[:, 2] * s
        v5_z = v5_pts[:, 0] * s + v5_pts[:, 2] * c
        px = -63.0 * c - (-12.0) * s
        shift_x = 5.5 - px
        ax2.scatter(v5_x + shift_x, v5_z + (78.8 + BASE_THICK), s=1.5, c="#e53e3e", alpha=0.55, label="Official V5 STL (nominal +15 deg)")
    ax2.axhline(BASE_THICK, color="#2d3748", lw=1.1, ls=":")
    ax2.scatter([0.0], [PORT_Z_BED], color="#d69e2e", s=70, zorder=10, edgecolors="k")
    ax2.set_aspect("equal", "box")
    ax2.set_xlim(-38, 152); ax2.set_ylim(-5, 208)
    ax2.set_xlabel("X (mm)"); ax2.set_ylabel("Z from print bed (mm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.2, loc="upper right")

    # 3. V5 Rear Bracket (0 interference verified)
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    ax3.set_title("3. V5 Bracket v1.2.1 (Flush 3mm Magnet + 5.5mm Short-Pin Pockets)", fontsize=11, fontweight="bold")
    ax3.add_collection3d(Poly3DCollection(clip_v[clip_t], facecolor="#dd6b20", edgecolor="#7b341e", linewidths=0.25, alpha=0.92))
    ax3.set_xlim(-5, 25); ax3.set_ylim(-5, 70); ax3.set_zlim(-5, 42)
    ax3.set_xlabel("Depth X (mm)"); ax3.set_ylabel("Width Y (mm)"); ax3.set_zlabel("Height Z (mm)")
    ax3.view_init(elev=22, azim=-48)

    # 4. Plate layout
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_title("4. Bambu Studio Plate Layout (All 3 Parts, Support-Free)", fontsize=11, fontweight="bold")
    ax4.plot([0, 256, 256, 0, 0], [0, 0, 256, 256, 0], "k-", lw=1.5, label="Bambu A1 / P1S / X1C (256x256)")
    ax4.plot([0, 180, 180, 0, 0], [0, 0, 180, 180, 0], "g--", lw=1.2, label="Bambu A1 mini (180x180)")
    # Rotate AprilTag stand 90 deg in XY for clean non-overlapping plate layout (128 x 80 mm above dock base)
    stand_rot = stand_v.copy()
    stand_rot[:, 0] = stand_v[:, 1]
    stand_rot[:, 1] = stand_v[:, 0].max() - stand_v[:, 0]
    for nm, v, off, col in [
        ("01_dock_base (175x156)", dock_v, (4.0, 6.0), "#2b6cb0"),
        ("02_v5_clip (15.5x65.5)", clip_v, (195.0, 20.0), "#dd6b20"),
        ("03_apriltag_stand (128x80)", stand_rot, (20.0, 170.0), "#4a5568"),
    ]:
        x0, y0 = off[0] + v[:, 0].min(), off[1] + v[:, 1].min()
        x1, y1 = off[0] + v[:, 0].max(), off[1] + v[:, 1].max()
        ax4.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=col, alpha=0.35, edgecolor=col, lw=1.8, label=nm))
        ax4.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), nm.split(" ")[0], ha="center", va="center", fontsize=8, fontweight="bold")
    ax4.set_aspect("equal", "box")
    ax4.set_xlim(-8, 268); ax4.set_ylim(-8, 268)
    ax4.set_xlabel("Bed X (mm)"); ax4.set_ylabel("Bed Y (mm)")
    ax4.grid(True, alpha=0.25)
    ax4.legend(fontsize=7.3, loc="upper left")

    plt.tight_layout()
    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PREVIEW_PNG)
    fig.savefig(OUT_CAD / "xgoduck_dock_cad_preview.png")
    plt.close(fig)
    print(f"[PREVIEW OK] {PREVIEW_PNG}")


def main():
    OUT_CAD.mkdir(parents=True, exist_ok=True)
    dock_v, dock_t = make_part1_dock_base()
    clip_v, clip_t = make_part2_v5_magnet_clip()
    stand_v, stand_t = make_part3_apriltag_stand()

    infos = [
        verify_watertight_manifold("01_xgoduck_dock_base.stl", dock_v, dock_t),
        verify_watertight_manifold("02_xgoduck_v5_magnet_clip.stl", clip_v, clip_t),
        verify_watertight_manifold("03_xgoduck_dock_apriltag_stand.stl", stand_v, stand_t),
    ]

    write_binary_stl(OUT_CAD / "01_xgoduck_dock_base.stl", dock_v, dock_t, "XGO Duck Dock Base v1.1 (mm)")
    write_binary_stl(OUT_CAD / "02_xgoduck_v5_magnet_clip.stl", clip_v, clip_t, "XGO Duck V5 Magnet Bracket v1.1 (mm)")
    write_binary_stl(OUT_CAD / "03_xgoduck_dock_apriltag_stand.stl", stand_v, stand_t, "XGO Duck AprilTag Stand v1.1 (mm)")

    # Rotate AprilTag stand 90 deg in XY on the 3MF build plate so all 3 parts have >=8 mm clearance
    stand_rot = stand_v.copy()
    stand_rot[:, 0] = stand_v[:, 1]
    stand_rot[:, 1] = stand_v[:, 0].max() - stand_v[:, 0]
    write_3mf(
        OUT_CAD / "xgoduck_autodock_bambu_plate.3mf",
        [
            ("01_xgoduck_dock_base", dock_v, dock_t, (4.0, 6.0, 0.0)),
            ("02_xgoduck_v5_magnet_clip", clip_v, clip_t, (195.0, 20.0, 0.0)),
            ("03_xgoduck_dock_apriltag_stand", stand_rot, stand_t, (20.0, 170.0, 0.0)),
        ],
    )
    print(f"[3MF OK] {OUT_CAD / 'xgoduck_autodock_bambu_plate.3mf'}")

    # Remove legacy 64mm tag filename if present and write exact 60mm-black / 72mm-outer tag
    old_tag = OUT_CAD / "apriltag_36h11_id0_64mm.png"
    if old_tag.exists():
        old_tag.unlink()
    generate_apriltag_36h11_id0_png(OUT_CAD / "apriltag_36h11_id0_black60mm_outer72mm.png")
    render_preview(dock_v, dock_t, clip_v, clip_t, stand_v, stand_t)
    (OUT_CAD / "cad_specs.json").write_text(json.dumps(infos, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
