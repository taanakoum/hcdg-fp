"""Tests of this folder share fixtures by importing each other. With --import-mode=importlib a folder of tests is no package, so its files are found here by
name, and the import path of the process stays as it is."""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).parent


class Siblings:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if path is None and name.startswith(("test_a_", "v4_", "plan_")):
            for folder in (HERE, HERE / "v4", HERE / "plan"):
                if (folder / f"{name}.py").exists():
                    return importlib.util.spec_from_file_location(name, folder / f"{name}.py")


if not any(getattr(f, "__name__", "") == "Siblings" for f in sys.meta_path):
    sys.meta_path.append(Siblings)
