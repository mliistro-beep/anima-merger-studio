"""The runner with a real step: the venv is created by a Python found on this system.

No network: only the first step of the plan runs (pip is not updated, nothing is downloaded).
"""

import subprocess
from pathlib import Path

import pytest

from anima_merger.bootstrap.plan import InstallPlan, InstallRequest, plan_install
from anima_merger.bootstrap.runner import OutputLine, StepStarted, run_plan
from anima_merger.bootstrap.tools import find_python
from anima_merger.runtime.data_dir_access import prepare_data_dir
from anima_merger.runtime.paths import RuntimePaths

pytestmark = pytest.mark.integration


def test_the_venv_step_creates_a_working_python(tmp_path: Path) -> None:
    python = find_python()
    if python is None:
        pytest.skip("no system Python 3.12+ with venv support")
    paths = RuntimePaths(tmp_path / "data")
    request = InstallRequest(python, None, Path(__file__).parents[2], "0.0.0")
    venv_step = plan_install(paths, request).steps[0]
    assert venv_step.key == "venv"
    events: list[StepStarted | OutputLine] = []
    prepare_data_dir(paths)

    run_plan(InstallPlan((venv_step,), ()), report=events.append)

    assert paths.venv_python.exists()
    done = subprocess.run(
        [str(paths.venv_python), "-c", "import sys; print(sys.prefix)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(done.stdout.strip()) == paths.venv_dir
    assert isinstance(events[0], StepStarted)
    # The venv step has no marker: it is the pip step that marks the venv as ready.
    assert list(paths.markers_dir.iterdir()) == []
