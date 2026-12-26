import importlib.util
import sys
from pathlib import Path

import pytest
import torch

# the test doubles are loaded by name, so that no import path changes
spec = importlib.util.spec_from_file_location("b_small", Path(__file__).parent / "fixtures" / "b_small.py")
sys.modules["b_small"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["b_small"])
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def world():
    from b_small import World
    return World("task")


@pytest.fixture(scope="session")
def fitted_plain(world):
    """A small plain model after two short epochs: enough to have weights that depend on the data"""
    return world.plain(epochs=2)
