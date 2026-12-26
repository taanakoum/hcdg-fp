import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [p for p in (str(ROOT), str(Path(__file__).parent / "fixtures")) if p not in sys.path]
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def world():
    from b_small import World
    return World("task")


@pytest.fixture(scope="session")
def fitted_plain(world):
    """A small plain model after two short epochs: enough to have weights that depend on the data"""
    return world.plain(epochs=2)
