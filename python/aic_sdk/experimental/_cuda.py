"""Finds the CUDA libraries that Backend.Cuda needs."""

import sys


def preload_libraries() -> None:
    """Loads cuBLAS and cuDNN from NVIDIA's pip wheels, if they are installed.

    The native library loads cuBLAS and cuDNN by name, so the dynamic loader
    only finds them on its search path or among the libraries already loaded.
    NVIDIA's wheels, which the `cuda` extra and PyTorch install, put them under
    site-packages, which is not on that path. Loading them here by their full
    path makes the native library pick up these copies, whether or not torch
    has been imported.

    cuda.pathfinder searches the wheels first, then a conda environment, then
    the loader's search path, the same order PyTorch uses, so the process
    loads a single copy of each library.

    Missing libraries are not an error here: creating the enhancer then raises
    DeviceUnavailableError.
    """
    # NOTE: The CUDA backend and the `cuda` extra are Linux only, and importing
    # cuda.pathfinder fails on macOS.
    if sys.platform != "linux":
        return

    try:
        from cuda.pathfinder import DynamicLibNotFoundError, load_nvidia_dynamic_lib
    except ImportError:
        return

    # NOTE: Never close these handles: cuda.pathfinder caches them for the
    # whole process, and the native library relies on them staying loaded.
    # Loading cuBLAS also loads cuBLASLt, which it depends on.
    for name in ("cublas", "cudnn"):
        try:
            load_nvidia_dynamic_lib(name)
        except DynamicLibNotFoundError:
            pass
