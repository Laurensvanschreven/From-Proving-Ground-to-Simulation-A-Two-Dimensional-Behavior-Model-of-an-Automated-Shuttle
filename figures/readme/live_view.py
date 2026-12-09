"""Animated GIF of the live view for the README (written to assets/): python -m figures.readme.live_view [recording] [--every 0.2] [--fps 10]"""
import argparse
import dataclasses
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

from common.paths import REPO_ROOT
from shuttle_sim.__main__ import by_number
from shuttle_sim.config import SimConfig
from shuttle_sim.simulation import simulate
from shuttle_sim.viz import live


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=int, default=73, help="recording number (default 73)")
    parser.add_argument("--every", type=float, default=0.3, help="simulation time between frames [s]")
    parser.add_argument("--fps", type=float, default=10.0, help="GIF frames per second")
    parser.add_argument("--width", type=int, default=960, help="GIF width [px]")
    args = parser.parse_args()

    found = by_number(args.recording)
    if found is None:
        raise SystemExit(f"no recording numbered {args.recording}")
    name, split = found

    frames, last = [], [-np.inf]
    draw = live.LiveView.draw

    def draw_and_keep(self, t, *rest):
        draw(self, t, *rest)
        if t - last[0] >= args.every - 1e-9:
            last[0] = t
            rgb = np.asarray(self._fig.canvas.buffer_rgba())[..., :3]
            img = Image.fromarray(rgb)
            frames.append(img.resize((args.width, round(img.height * args.width / img.width)),
                                     Image.LANCZOS))

    live.LiveView.draw = draw_and_keep
    cfg = dataclasses.replace(SimConfig(), live_view=True)
    simulate(name, cfg, live_speed=0, split=split)
    live.LiveView.draw = draw

    out_dir = os.path.join(REPO_ROOT, "assets")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"live_view_{args.recording:03d}.gif")
    gif = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=round(1000 / args.fps), loop=0,
                optimize=True)
    print(f"{out}: {len(gif)} frames, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
