"""`lcrl check_gpu`: environment and device check (M0 check items, DEC-22)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib.metadata import version


def _nvidia_smi() -> str:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "nvidia-smi not found"
    out = subprocess.run([exe], check=False, capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "NVIDIA-SMI" in line or "Driver Version" in line or "CUDA" in line:
            return " ".join(line.strip("| ").split())
    return out.strip()[:200]


def _cpu_fallback() -> str:
    """Run torch with GPUs hidden: does the CUDA build still work on CPU?"""
    code = (
        "import torch; a=torch.ones(64,64); "
        "print(torch.cuda.is_available(), float((a@a).sum()))"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}  # "" is dropped on Windows
    r = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, env=env)
    return r.stdout.strip() if r.returncode == 0 else f"FAILED: {r.stderr.strip()[-300:]}"


def check_environment() -> dict:
    import numpy as np
    import torch
    import xgboost as xgb

    info: dict = {
        "python": sys.version.split()[0],
        "nvidia_smi": _nvidia_smi(),
        "CUDA_PATH_env": os.environ.get("CUDA_PATH", "(not set)"),
        "versions": {
            p: version(p)
            for p in ["torch", "xgboost", "numpy", "scipy", "pandas", "polars", "pyarrow",
                      "scikit-learn", "stable-baselines3", "gymnasium", "pydantic", "typer"]
        },
        "torch_cuda_build": torch.version.cuda,
        "torch_cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["torch_device"] = torch.cuda.get_device_name(0)
        x = torch.ones(512, 512, device="cuda")
        info["torch_gpu_matmul_ok"] = float((x @ x).sum().item()) == 512.0 ** 3
        info["torch_cudnn"] = torch.backends.cudnn.version()

    build = xgb.build_info()
    info["xgboost_use_cuda"] = build.get("USE_CUDA")
    info["xgboost_cuda_version"] = build.get("CUDA_VERSION")
    try:
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(2000, 10)), rng.integers(0, 2, 2000)
        # Native API (no scikit-learn dependency).
        xgb.train({"device": "cuda", "tree_method": "hist", "objective": "binary:logistic"},
                  xgb.DMatrix(X, label=y), num_boost_round=5)
        info["xgboost_gpu_train_ok"] = True
    except Exception as e:  # noqa: BLE001
        info["xgboost_gpu_train_ok"] = f"FAILED: {e}"[:300]

    info["torch_cpu_fallback (cuda_available, sum)"] = _cpu_fallback()
    info["imports"] = _import_check()
    return info


def _import_check() -> dict:
    """Each core module imported in a fresh process (Windows app control may block DLLs)."""
    mods = ["numpy", "scipy.linalg", "pandas", "polars", "pyarrow.parquet", "sklearn.linear_model",
            "xgboost", "torch", "gymnasium", "stable_baselines3", "matplotlib.pyplot"]
    out = {}
    for m in mods:
        r = subprocess.run([sys.executable, "-c", f"import {m}"], check=False, capture_output=True, text=True)
        out[m] = "OK" if r.returncode == 0 else r.stderr.strip().splitlines()[-1][:200]
    return out
