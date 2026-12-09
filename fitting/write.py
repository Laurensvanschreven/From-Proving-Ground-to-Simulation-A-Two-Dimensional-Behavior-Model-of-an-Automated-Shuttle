"""Write fitted values into params/<part>.yaml, keeping the other values."""
import os

import yaml

from common.paths import PARAMS_DIR


def write_params(part: str, values: dict, source: dict) -> None:
    path = os.path.join(PARAMS_DIR, f"{part}.yaml")
    with open(path) as f:
        current = yaml.safe_load(f)
    current["values"].update(values)
    current["source"].update(source)
    with open(path, "w") as f:
        yaml.safe_dump(current, f, sort_keys=False, width=100)
    print(f"written: {path}")
