"""The caches of the tools the app runs stay in its data folder (M5r9b)."""

import subprocess
import sys
from pathlib import Path

from anima_merger.runtime.cache_env import CACHE_FOLDERS, cache_environment
from anima_merger.runtime.paths import RuntimePaths


def test_every_cache_variable_points_inside_the_cache_folder_of_the_data_folder() -> None:
    paths = RuntimePaths(Path("/app/data"))

    found = cache_environment(paths)

    assert paths.cache_dir == Path("/app/data/cache")
    assert found == {
        "XDG_CACHE_HOME": "/app/data/cache",
        "PIP_CACHE_DIR": "/app/data/cache/pip",
        "HF_HOME": "/app/data/cache/huggingface",
        "TORCH_HOME": "/app/data/cache/torch",
        "TORCHINDUCTOR_CACHE_DIR": "/app/data/cache/torchinductor",
        "TORCH_EXTENSIONS_DIR": "/app/data/cache/torch_extensions",
        "TRITON_CACHE_DIR": "/app/data/cache/triton",
        "TRITON_HOME": "/app/data/cache/triton-home",
        "CUDA_CACHE_PATH": "/app/data/cache/nv",
        "__GL_SHADER_DISK_CACHE_PATH": "/app/data/cache/gl",
    }
    assert set(found) == set(CACHE_FOLDERS)


def test_the_cache_module_needs_only_the_standard_library() -> None:
    code = (
        "import sys; import anima_merger.runtime.cache_env; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('pydantic', 'PySide6')))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
