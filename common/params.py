"""Loads parameters from params/<part>.yaml.

Each file has a `source` block (how the values were obtained) and a `values` block.
"""
import os

import yaml

from common.paths import PARAMS_DIR


def _read(part: str) -> dict:
    path = os.path.join(PARAMS_DIR, f"{part}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no parameter file for '{part}': expected {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def load_params(part: str) -> dict:
    """Parameter values of one part, e.g. load_params("mpc")."""
    return _read(part)["values"]


def load_source(part: str) -> dict:
    """How the values of one part were obtained."""
    return _read(part)["source"]
