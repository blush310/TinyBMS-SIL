"""Cross-platform C99 shared library builder for TinyBMS-SIL.

Builds both float64 (SIL golden reference) and float32 (MCU FPU benchmark)
shared libraries using GCC/Clang (or Dev-Cpp/MinGW64 on Windows) without
requiring manual PATH setup.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCLUDE_DIR = ROOT / "include"
BUILD_DIR = ROOT / "build"
SOURCES = [
    ROOT / "src" / "bms_ecm.c",
    ROOT / "src" / "bms_ekf.c",
    ROOT / "src" / "bms_aekf.c",
]


def _find_compiler() -> tuple[list[str], dict[str, str]]:
    """Locate gcc/clang or `python -m ziglang cc` and construct a clean build env."""
    env = os.environ.copy()

    # 1. Check standard PATH compilers
    for name in ("gcc", "clang", "cc"):
        exe = shutil.which(name)
        if exe:
            return [exe], env

    # 2. Check ziglang Python wheel (`python -m ziglang cc`) for zero-setup Windows/Linux C99 builds
    try:
        import importlib.util

        if importlib.util.find_spec("ziglang") is not None:
            return [sys.executable, "-m", "ziglang", "cc"], env
    except Exception:
        pass

    # 3. Check common Windows MinGW/MSYS2 locations (only if ld.exe is present)
    if platform.system() == "Windows":
        candidates = [
            Path(r"C:\msys64\mingw64\bin\gcc.exe"),
            Path(r"D:\msys64\mingw64\bin\gcc.exe"),
            Path(r"C:\mingw64\bin\gcc.exe"),
            Path(r"D:\mingw64\bin\gcc.exe"),
            Path(r"D:\Dev-Cpp\MinGW64\bin\gcc.exe"),
        ]
        for cand in candidates:
            if cand.exists():
                bin_dir = cand.parent
                root_dir = bin_dir.parent
                has_ld = (bin_dir / "ld.exe").exists() or (
                    root_dir / "x86_64-w64-mingw32" / "bin" / "ld.exe"
                ).exists()
                if not has_ld:
                    continue
                extra_paths = [str(bin_dir), str(root_dir / "x86_64-w64-mingw32" / "bin")]
                env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
                return [str(cand)], env

    raise RuntimeError(
        "No working C99 compiler found. Install GCC/Clang/MinGW-w64 or `pip install ziglang`."
    )


def _shared_ext() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return ".dll"
    if sys_name == "Darwin":
        return ".dylib"
    return ".so"


def build_all() -> dict[str, Path]:
    """Compile both float64 and float32 shared libraries and return their paths."""
    compiler_cmd, env = _find_compiler()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ext = _shared_ext()
    outputs: dict[str, Path] = {}
    is_zig = "ziglang" in " ".join(compiler_cmd)

    # Keep zig cache inside build dir on workspace drive (avoid polluting C: drive)
    if is_zig:
        zig_cache = BUILD_DIR / ".zig-cache"
        zig_cache.mkdir(parents=True, exist_ok=True)
        env["ZIG_LOCAL_CACHE_DIR"] = str(zig_cache)
        env["ZIG_GLOBAL_CACHE_DIR"] = str(zig_cache)

    for label, extra_defs in (("f64", []), ("f32", ["-DBMS_USE_FLOAT32=1"])):
        out_path = BUILD_DIR / f"tinybms_{label}{ext}"
        cmd = [
            *compiler_cmd,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-DBMS_BUILD_DLL",
            *extra_defs,
            "-shared",
        ]
        if platform.system() != "Windows":
            cmd.append("-fPIC")
        cmd.extend([f"-I{INCLUDE_DIR}", *(str(s) for s in SOURCES), "-o", str(out_path)])
        if platform.system() != "Windows" or ("gcc" in Path(compiler_cmd[0]).name.lower()):
            cmd.append("-lm")

        print(f"[build_c] Compiling {out_path.name} with {' '.join(compiler_cmd)} ...")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Compilation of {out_path.name} failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        if res.stderr.strip():
            print(res.stderr.strip())
        outputs[label] = out_path
        print(f"[build_c] Built {out_path} ({out_path.stat().st_size:,} bytes)")

    # Remove zig temporary cache after successful build to keep workspace clean
    if is_zig:
        zig_cache = BUILD_DIR / ".zig-cache"
        if zig_cache.exists():
            shutil.rmtree(zig_cache, ignore_errors=True)

    return outputs


if __name__ == "__main__":
    try:
        build_all()
    except Exception as exc:
        print(f"[build_c] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
