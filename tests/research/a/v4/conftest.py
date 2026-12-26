"""The tests of V4 share small models; with --import-mode=importlib their folder has to be named."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
