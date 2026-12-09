"""Evaluate the model on every run: python -m evaluation [--split S]

Writes results/evaluation/<split>.pkl, one row per run."""
import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

from common.paths import RESULTS_DIR
from evaluation.run import evaluate
from shuttle_sim.world.scenario import PARTS, in_split, usable

SPLITS = ("calibration", "validation")
OUT_DIR = os.path.join(RESULTS_DIR, "evaluation")
WORKERS = max(1, (os.cpu_count() or 2) - 2)


def rows(split: str) -> list[dict]:
    """The evaluated runs of a split, or of a part of the validation split."""
    with open(os.path.join(OUT_DIR, f"{PARTS.get(split, (split,))[0]}.pkl"), "rb") as f:
        return [r for r in pickle.load(f) if in_split(r["scenario"], split)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    splits = [parser.parse_args().split] if parser.parse_args().split else SPLITS
    os.makedirs(OUT_DIR, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for split in splits:
            out = list(pool.map(evaluate, usable(split)))
            with open(os.path.join(OUT_DIR, f"{split}.pkl"), "wb") as f:
                pickle.dump(out, f)
            print(f"{split}: {len(out)} runs")


if __name__ == "__main__":
    main()
