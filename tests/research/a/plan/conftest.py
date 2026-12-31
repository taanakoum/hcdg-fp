"""Lends the small trained upstream of tests/research/a/v4 (made-up tools, a few updates) to the tests of the plan that watch a real trainer at work."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("p14a_v4_conftest", Path(__file__).parents[1] / "v4/conftest.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
small, fitted = module.small, module.fitted
