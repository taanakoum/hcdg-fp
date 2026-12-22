"""After the last test, fail the run if anything was written into the read-only submodule."""

import subprocess
from pathlib import Path

import pytest

SUB = Path(__file__).resolve().parents[1] / "external/HMM-model"


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    if hasattr(session.config, "workerinput"):
        return  # a pytest-xdist worker; the main process checks once all workers are done
    status = subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=SUB, check=True, capture_output=True,
                            text=True).stdout
    if status:
        print(f"\nsubmodule was written to during the tests:\n{status}")
        session.exitstatus = 1
