"""Tests of this folder share fixtures by importing each other; with --import-mode=importlib their folder has to be named."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
