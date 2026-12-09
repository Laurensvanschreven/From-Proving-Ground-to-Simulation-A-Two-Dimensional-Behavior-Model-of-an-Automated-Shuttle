"""End-of-run figure from a Result: driven path vs reference, speed, acceleration, steering,
compared with the recorded drive.
"""
from common.scenario import Scenario
from shuttle_sim.messages import Path, Result


def plot_summary(result: Result, path: Path, scenario: Scenario, out_path: str) -> None:
    ...
