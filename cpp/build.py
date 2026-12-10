"""Build script to compile the C++17 _capture_gomoku_cpp pybind11 extension."""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path


def build() -> Path:
    root = Path(__file__).resolve().parent.parent
    cpp_dir = root / "cpp"
    pkg_dir = root / "capture_gomoku"

    try:
        import pybind11
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pybind11"])
        import pybind11

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_path = pkg_dir / f"_capture_gomoku_cpp{ext_suffix}"

    py_include = sysconfig.get_path("include")
    pb_include = pybind11.get_include()

    if os.name == "nt":
        raise RuntimeError("Windows native build is optional; pure-Python fallback runs locally and Colab compiles on Linux.")

    cmd = [
        "g++",
        "-O3",
        "-march=native",
        "-fopenmp",
        "-std=c++17",
        "-shared",
        "-fPIC",
        f"-I{py_include}",
        f"-I{pb_include}",
        str(cpp_dir / "bindings.cpp"),
        "-o",
        str(out_path),
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.check_call(cmd)
    print(f"Built {out_path}")
    return out_path


if __name__ == "__main__":
    build()
