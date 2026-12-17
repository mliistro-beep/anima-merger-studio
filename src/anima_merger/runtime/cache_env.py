"""Where the tools the app runs keep their caches: `cache` in the data folder (M5r9b).

pip (the installation), HuggingFace, torch, triton and CUDA (the previews) and the libraries that
follow the XDG layout (Qt, fonts) would otherwise write in hidden folders of the home folder
(~/.cache, ~/.triton, ~/.nv), which stay behind when the app is deleted. The launcher gives
these variables to the app and so to every process it starts; an installation gives them to its
steps. Standard library only: the launcher runs it with the system Python.
"""

from types import MappingProxyType
from typing import Final

from anima_merger.runtime.paths import RuntimePaths

# The variable and its folder inside `cache`; "." is the cache folder itself.
CACHE_FOLDERS: Final = MappingProxyType(
    {
        "XDG_CACHE_HOME": ".",
        "PIP_CACHE_DIR": "pip",
        "HF_HOME": "huggingface",
        "TORCH_HOME": "torch",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "TORCH_EXTENSIONS_DIR": "torch_extensions",
        "TRITON_CACHE_DIR": "triton",
        # Newer triton keeps its other state in TRITON_HOME/.triton, not only the cache.
        "TRITON_HOME": "triton-home",
        "CUDA_CACHE_PATH": "nv",
        # The shader cache of the NVIDIA driver, for the window (Mesa follows XDG_CACHE_HOME).
        "__GL_SHADER_DISK_CACHE_PATH": "gl",
    }
)


def cache_environment(paths: RuntimePaths) -> dict[str, str]:
    """The cache variables, each pointing inside the cache folder of `paths`."""
    root = paths.cache_dir
    return {
        name: str(root if folder == "." else root / folder)
        for name, folder in CACHE_FOLDERS.items()
    }
