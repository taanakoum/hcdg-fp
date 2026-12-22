"""The only way to import HMM-model code."""

import importlib
import sys

from . import source


def module(name):
    """Import e.g. 'wp09.maintenance_log' without writing into the submodule, whose compiled files are tracked."""
    sys.dont_write_bytecode = True  # pytest workers do not inherit python -B
    if str(source.HMM) not in sys.path:
        sys.path.append(str(source.HMM))
    return importlib.import_module(name)
