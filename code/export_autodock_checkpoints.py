"""Batch-export XGO Duck ButtWalk RSL-RL checkpoints to 61D->14D ONNX models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort

if "MUJOCO_EGL_DEVICE_ID" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"]

ROOT = Path(os.environ.get("XGO_ROOT", Path(__file__).resolve().parents[1]))
EXPORT_SCRIPT = ROOT / "code" / "official_rl" / "scripts" / "export.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--iters", required=True, help="Comma-separated iteration numbers, e.g. 1200,1400,1600,1799")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", required=True, help="Output filename prefix, e.g. xgoduck_scoot_dock")
    ap.add_argument("--undock", default="0")
    ap.add_argument("--undock-critic", default="0")
    ap.add_argument("--head-term", default="0.8")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["XGODUCK_BW_UNDOCK"] = str(a.undock)
    env["XGODUCK_BW_UNDOCK_CRITIC"] = str(a.undock_critic)
    env["XGODUCK_BW_HEAD_TERM"] = str(a.head_term)

    manifest = []
    for it_s in a.iters.split(","):
        it = it_s.strip()
        ckpt = a.ckpt_dir / f"model_{it}.pt"
        if not ckpt.exists():
            print(f"SKIP missing {ckpt}", flush=True)
            continue
        out_onnx = a.out_dir / f"{a.prefix}_iter{it}.onnx"
        cmd = [
            sys.executable,
            str(EXPORT_SCRIPT),
            "Mjlab-ButtWalk-Flat-XgoDuck",
            "--checkpoint-file",
            str(ckpt),
            "--onnx-file",
            str(out_onnx),
        ]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL iter {it}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}", flush=True)
            raise SystemExit(r.returncode)
        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        y = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 61), dtype=np.float32)})[0]
        assert y.shape == (1, 14) and np.all(np.isfinite(y)), (y.shape, y)
        sha = hashlib.sha256(out_onnx.read_bytes()).hexdigest()
        item = dict(iter=int(it), ckpt=str(ckpt), onnx=str(out_onnx), sha256=sha, bytes=out_onnx.stat().st_size)
        manifest.append(item)
        print(f"EXPORTED iter={it} -> {out_onnx.name} sha256={sha[:12]}", flush=True)

    (a.out_dir / f"{a.prefix}_export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
