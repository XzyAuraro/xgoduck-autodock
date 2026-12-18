"""Verify ONNX auto-charging policies directly against official v0.3.10 UNO Q runtime Policy class."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

RUNTIME_PY = Path(
    r"D:\embodied_robot\xgo_duck\code\runtime_snapshot\xgoduck_runtime_arduino-6186a14d53d3c4631651c33c76942721df454c82\python"
)


def verify_onnx(path: Path) -> dict:
    sys.path.insert(0, str(RUNTIME_PY))
    from policy import Policy
    from rl_core import DEFAULT_DEG

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    res = dict(file=path.name, path=str(path), sha256=sha256, bytes=path.stat().st_size, checks={})

    for use_model_home in (False, True):
        pol = Policy()
        ok, msg = pol.load(path, use_model_home=use_model_home)
        assert ok, f"Policy.load(use_model_home={use_model_home}) failed: {msg}"

        # Simulate seated pose angles (MOTOR_IDS order: L0..4, R0..4, head 0..3, mouth)
        angles_deg = list(DEFAULT_DEG)
        angles_deg[1] = 0.0; angles_deg[2] = -23.4; angles_deg[3] = 77.3; angles_deg[4] = 0.0
        angles_deg[6] = 0.0; angles_deg[7] = 23.4; angles_deg[8] = -77.3; angles_deg[9] = 0.0
        vels_deg = [0.0] * 15
        grav = [0.08, 0.0, -0.9968]
        gyro = [0.0, 0.0, 0.0]

        cmds = [
            ("back_-0.05", [-0.05, 0.0, 0.0]),
            ("zero_rest", [0.0, 0.0, 0.0]),
            ("fwd_+0.05", [0.05, 0.0, 0.0]),
            ("turn_wz+0.2", [-0.05, 0.0, 0.2]),
        ]
        cmd_outputs = {}
        for name, twist in cmds:
            pol.reset_action_filter()
            act = pol.infer(grav, gyro, angles_deg, vels_deg, cmd=twist)
            deg = np.asarray(pol.action_to_deg(act), dtype=np.float32)
            assert np.all(np.isfinite(act)) and np.all(np.isfinite(deg))
            cmd_outputs[name] = dict(
                act_min=round(float(act.min()), 3),
                act_max=round(float(act.max()), 3),
                deg_min=round(float(deg.min()), 1),
                deg_max=round(float(deg.max()), 1),
            )

        # Single-threaded CPU latency benchmark (500 steps)
        t0 = time.perf_counter()
        for _ in range(500):
            pol.infer(grav, gyro, angles_deg, vels_deg, cmd=[-0.05, 0.0, 0.0])
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / 500.0

        meta = pol.session.get_modelmeta().custom_metadata_map
        res["checks"][f"use_model_home_{use_model_home}"] = dict(
            load_msg=msg,
            cpu_ms_per_step=round(ms_per_step, 4),
            home_deg=[round(float(x), 2) for x in pol.home_deg],
            cmd_outputs=cmd_outputs,
            meta_joint_names=meta.get("joint_names", ""),
            meta_obs_names=meta.get("observation_names", ""),
            meta_action_scale=meta.get("action_scale", ""),
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    results = [verify_onnx(p) for p in a.onnx_files]
    txt = json.dumps(results, indent=2, ensure_ascii=False)
    print(txt)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
