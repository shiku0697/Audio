import os
import sys
from pathlib import Path


def setup_cuda_dlls():
    """
    Make NVIDIA CUDA/cuDNN DLLs available to Windows processes.
    Required for faster-whisper / CTranslate2.
    """

    if sys.platform != "win32":
        return

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    nvidia_dir = site_packages / "nvidia"

    if not nvidia_dir.exists():
        print("NVIDIA Python packages directory not found:")
        print(nvidia_dir)
        return

    dll_dirs = []

    # Find all NVIDIA DLL directories
    for bin_dir in nvidia_dir.glob("*/bin"):
        if bin_dir.is_dir():
            dll_dirs.append(bin_dir)

    # Add CUDA DLL directories
    for dll_dir in dll_dirs:
        try:
            os.add_dll_directory(str(dll_dir))
        except Exception:
            pass

        # Also add to PATH for libraries that use normal DLL lookup
        os.environ["PATH"] = (
            str(dll_dir)
            + os.pathsep
            + os.environ.get("PATH", "")
        )

    print("CUDA DLL directories loaded:")

    for dll_dir in dll_dirs:
        print("  ", dll_dir)