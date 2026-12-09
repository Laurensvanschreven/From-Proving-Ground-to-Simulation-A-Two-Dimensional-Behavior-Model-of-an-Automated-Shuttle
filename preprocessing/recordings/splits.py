"""Fixed split of the recordings into calibration and validation (splits.json)."""
import json
import os

from common.paths import RECORDINGS_DIR

SPLITS = ("calibration", "validation")
HELD_OUT = ("validation",)      # never informs a calibration scenario
SPLITS_PATH = os.path.join(os.path.dirname(__file__), "splits.json")


def recordings_in(split: str) -> list[str]:
    with open(SPLITS_PATH) as f:
        return json.load(f)[split]


def split_of(name: str) -> str | None:
    return next((s for s in SPLITS if name in recordings_in(s)), None)


def recording_path(name: str) -> str:
    return os.path.join(RECORDINGS_DIR, name + ".csv")
