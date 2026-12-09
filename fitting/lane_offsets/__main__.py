"""Fit the lane offsets: python -m fitting.lane_offsets"""
from fitting.lane_offsets.fit import fit
from fitting.write import write_params


def main() -> None:
    lanes = fit()
    for k, (off, spread, runs) in sorted(lanes.items(), key=lambda x: x[1][0]):
        print(f"{k:40s} {off:+.3f} m  spread {spread:.3f}  {runs} runs")
    write_params("lane_offsets", {"offsets_m": {k: round(v[0], 3) for k, v in sorted(lanes.items())}},
                 {"offsets_m": f"median sideways offset of the recorded drives on {len(lanes)} lanes"})


if __name__ == "__main__":
    main()
