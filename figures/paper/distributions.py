"""Paper figure: distributions of speed, acceleration and jerk while driving, recorded against
simulated, per set.

    python -m figures.paper.distributions
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from scipy.stats import ks_2samp, wasserstein_distance

from evaluation.__main__ import rows
from evaluation.run import MOVING_MPS, smooth
from figures.style import COLUMN_W, GRID, INK, MUTED, WIDTH, save as save_figure

SETS = {"calibration": ("calibration",), "validation": ("validation",)}
RECORDED, SIMULATED = "#b9b8b2", "#0072b2"
GRID_EDGE = "#b9b8b2"
DIST_HEIGHT_IN = 4.0
COMPACT_H_IN = 3.0
COMPACT_LABEL_IN = 0.18
GRID_S = 0.1                # samples on this grid, each weighted equally
MAX_SAMPLE_GAP_S = 0.3      # no sample where the series has none this close
OVERLAP_BINS = 40


def save(fig, name: str) -> None:
    save_figure(fig, name)
    plt.close(fig)


def rows_of(split: str, _test: str = "") -> list[dict]:
    return rows(split)


def _on_grid(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """x at grid, NaN where t has no sample within MAX_SAMPLE_GAP_S."""
    if len(t) < 2:
        return np.full(len(grid), np.nan)
    out = np.interp(grid, t, x)
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    near = np.minimum(np.abs(grid - t[i - 1]), np.abs(t[i] - grid))
    out[near > MAX_SAMPLE_GAP_S] = np.nan
    return out


def _features(r: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per feature (recorded, simulated) samples of one run while driving."""
    t_rec, sim = r["_t"], r["_sim"]
    grid = np.arange(t_rec[0], t_rec[-1], GRID_S)
    run = grid[grid <= sim[-1, 0]]
    v_rec = _on_grid(t_rec, r["_rec_v"], grid)
    v_sim = _on_grid(sim[:, 0], sim[:, 3], run)
    a_rec = (_on_grid(*r["_a_rec"], grid) if r["_a_rec"] is not None
             else np.full(len(grid), np.nan))
    a_sim = _on_grid(sim[:, 0], smooth(sim[:, 0], r["_a_sim"]), run)
    out = {"speed": (v_rec, v_sim), "accel": (a_rec, a_sim),
           "jerk": (np.gradient(a_rec, grid), np.gradient(a_sim, run) if len(run) > 1
                    else np.array([]))}
    moving = (v_rec > MOVING_MPS, v_sim > MOVING_MPS)
    out = {k: (a[moving[0]], b[moving[1]]) for k, (a, b) in out.items()}
    return {k: tuple(x[np.isfinite(x)] for x in pair) for k, pair in out.items()}


def similarity(rec: list[np.ndarray], sim: list[np.ndarray]) -> dict:
    """Overlap of the two histograms, spread ratio (simulated over recorded IQR), W1, KS."""
    rv, sv = np.concatenate([p for p in rec if len(p)]), np.concatenate([p for p in sim if len(p)])
    q_rec, q_sim = np.percentile(rv, [25, 75]), np.percentile(sv, [25, 75])
    iqr = q_rec[1] - q_rec[0]
    bins = np.linspace(min(rv.min(), sv.min()), max(rv.max(), sv.max()), OVERLAP_BINS + 1)
    p_rec, p_sim = np.histogram(rv, bins)[0] / len(rv), np.histogram(sv, bins)[0] / len(sv)
    return dict(overlap=float(np.minimum(p_rec, p_sim).sum()),
                spread=(q_sim[1] - q_sim[0]) / iqr if iqr > 0 else np.nan,
                w1=wasserstein_distance(rv, sv), ks=ks_2samp(rv, sv).statistic)


DISTRIBUTIONS = {"speed": ("speed while driving (m/s)", False),       # feature: label, log
                 "accel": ("longitudinal acceleration (m/s²)", True),
                 "jerk": ("longitudinal jerk (m/s³)", False)}
JERK_RANGE = (-1.0, 1.0)   # the emergency brakes' few samples beyond would hide the peak
BINS = 40


def speed_jerk(r: dict) -> tuple[np.ndarray, np.ndarray]:
    """Recorded and simulated jerk while driving, both from the speed (averaged over 1 s, as
    the accelerations of the figure), not from the logged and the commanded acceleration."""
    t, sim = r["_t"], r["_sim"]
    grid = np.arange(t[0], t[-1], GRID_S)
    out = []
    for g, tt, v in ((grid, t, r["_rec_v"]), (grid[grid <= sim[-1, 0]], sim[:, 0], sim[:, 3])):
        if len(g) < 3:
            out.append(np.array([]))
            continue
        v = _on_grid(tt, v, g)
        j = np.gradient(smooth(g, np.gradient(v, g)), g)
        out.append(j[(v > MOVING_MPS) & np.isfinite(j)])
    return out[0], out[1]


# the distributions fit one column: a row per feature, calibration left, validation right
DISTRIBUTION_FONTS = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                      "xtick.labelsize": 7, "ytick.labelsize": 7}
SHORT_LABEL = {"speed": "speed while driving (m/s)", "accel": "acceleration (m/s²)",
               "jerk": "jerk (m/s³)"}           # a label under each of the two narrow panels


ACCEL_WINDOW_S = 0.5   # the acceleration panels: averaged over this, the logged acceleration's own


def _fine_accel(r: dict, split: str, window_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(recorded, simulated) acceleration while driving, averaged over `window_s` instead of the
    closed loop's SMOOTH_S: the recorded one from the logged acceleration (preprocessing's own
    moving window, 0.5 s), the simulated one the applied acceleration, both on the figure's grid."""
    from shuttle_sim.world.scenario import load_scenario
    t_rec, sim = r["_t"], r["_sim"]
    grid = np.arange(t_rec[0], t_rec[-1], GRID_S)
    run = grid[grid <= sim[-1, 0]]
    ego = load_scenario(r["scenario"], split).recorded_ego
    ok = np.isfinite(ego.accel) & (ego.t <= t_rec[-1]) if ego.accel is not None else None
    a_rec = (_on_grid(ego.t[ok], smooth(ego.t[ok], ego.accel[ok], window_s), grid)
             if ok is not None and ok.sum() > 1 else np.full(len(grid), np.nan))
    a_sim = _on_grid(sim[:, 0], smooth(sim[:, 0], r["_a_sim"], window_s), run)
    v_rec, v_sim = _on_grid(t_rec, r["_rec_v"], grid), _on_grid(sim[:, 0], sim[:, 3], run)
    pair = (a_rec[v_rec > MOVING_MPS], a_sim[v_sim > MOVING_MPS])
    return tuple(x[np.isfinite(x)] for x in pair)


@plt.rc_context(DISTRIBUTION_FONTS)
def distributions_figure(accel_window_s: float | None = ACCEL_WINDOW_S,
                         name: str = "distributions", horizontal: bool = False,
                         compact: bool = False, compact_h: float = COMPACT_H_IN,
                         log_accel: bool = True) -> list[str]:
    """`horizontal`: each set as a row (speed, acceleration, jerk across), page wide, instead of
    each set as a column, one column wide."""
    feats = {}
    for s, splits in SETS.items():
        feats[s] = []
        for split in splits:
            for r in rows_of(split, "closed_loop"):
                f = _features(r)
                if accel_window_s is not None:
                    f["accel"] = _fine_accel(r, split, accel_window_s)
                feats[s].append(f)
    # one subfigure per set
    n_set, n_feat = len(SETS), len(DISTRIBUTIONS)
    # compact: one column wide and about square, short labels and one shared y title
    fig = plt.figure(figsize=((COLUMN_W, compact_h) if compact else (WIDTH, 3.6)) if horizontal
                     else (COLUMN_W, DIST_HEIGHT_IN), layout="constrained")
    # compact: equal panel heights
    subs = (fig.subfigures(n_set, 1, hspace=0.0,
                           height_ratios=(1.0, 1.0 + COMPACT_LABEL_IN / (compact_h / 2)) if compact
                           else None) if horizontal
            else fig.subfigures(1, n_set, wspace=0.0))
    grid = np.empty((n_feat, n_set), dtype=object)       # grid[feature, set]
    for i, sub in enumerate(np.atleast_1d(subs)):
        for j in range(n_feat):
            ax = sub.add_subplot(1, n_feat, j + 1) if horizontal else sub.add_subplot(n_feat, 1, j + 1)
            if i:                                         # the same axes per feature
                ax.sharex(grid[j, 0])
                ax.sharey(grid[j, 0])
            grid[j, i] = ax
        sub.suptitle(list(SETS)[i].capitalize(), color=INK, fontweight="bold",
                     fontsize=8.5 if compact else 9.5)
    axes = grid.T if horizontal else grid                 # as laid out: (row, column)
    if not horizontal or compact:         # one shared title on the left, not one per panel
        fig.supylabel("share of time (%)", color=INK, fontsize=8)
    lines = ["## Distributions: the full stack against the recorded drives", "",
             "| set | feature | overlap | W1 | W1 per run | KS | spread | median rec / sim "
             "| p5 rec / sim | p95 rec / sim | min rec / sim |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for j, (key, (label, log)) in enumerate(DISTRIBUTIONS.items()):
        pooled = np.concatenate([x for f in feats.values() for r in f for x in r[key]])
        lo, hi = (JERK_RANGE if key == "jerk"
                  else np.percentile(pooled, [0.1, 99.9] if log else [1, 99]))
        log = log and log_accel          # with log_accel False: the same range, linear axis
        bins = np.linspace(lo, hi, BINS + 1)
        for i, (s, f) in enumerate(feats.items()):
            ax = grid[j, i]
            rec, sim = [r[key][0] for r in f], [r[key][1] for r in f]
            st = similarity(rec, sim)
            for parts, kw in ((rec, dict(color=RECORDED, label="recorded")),
                              (sim, dict(histtype="step", linewidth=0.9 if compact else 1.3,
                                         color=SIMULATED, label="simulated"))):
                v = np.concatenate(parts)
                inside = v[(v >= lo) & (v <= hi)]
                ax.hist(inside, bins, weights=np.full(len(inside), 1 / len(v)), **kw)
            if log:
                ax.set_yscale("log")
                # a number at every decade, unlabelled ticks between: the scale reads as log
                from matplotlib.ticker import LogLocator, NullFormatter
                ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
                ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10),
                                                      numticks=12))
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}"))  # %
            ax.grid(which="major", color=GRID, linewidth=0.4)    # very light, under the bars
            if key in ("accel", "jerk"):  # zero marked: which side the mass lies on
                ax.axvline(0.0, color="#4a4a48", linewidth=0.7, zorder=3)
            ax.set_axisbelow(True)
            # overlap and spread, and the panel letter
            right = key == "jerk" and horizontal and not compact
            x_text = (0.97 if right else 0.03 if key == "jerk" else 0.30 if key == "speed"
                      else 0.22)                # acceleration: over the rare hard braking
            if compact:                  # small panels: the numbers above, right of the letter
                ax.set_title(f"{st['overlap']:.0%}, ×{st['spread']:.2f}",   # overlap, spread:
                             loc="right", fontsize=6, color=INK, pad=2)      # in the caption
            else:
                ax.text(x_text, 0.97,
                        f"overlap {st['overlap']:.0%}\nspread ×{st['spread']:.2f}",
                        transform=ax.transAxes, va="top", ha="right" if right else "left",
                        fontsize=6.5 if horizontal else 6, color=INK)
            ax.set_title(f"({'abcdef'[3 * i + j]})", loc="left", fontsize=7, color=INK,
                         fontweight="bold", pad=2)
            ax.tick_params(which="both", top=False, right=False)

            if horizontal and not compact and j == 0:   # else one title for all, above
                ax.set_ylabel("share of time (%)", color=INK)
            if compact and not log:       # few numbers on the small linear axes
                ax.yaxis.set_major_locator(MaxNLocator(3))
            if compact:                   # enough numbers on the x axes
                ax.xaxis.set_major_locator(MultipleLocator(
                    {"speed": 1.0, "accel": 1.0, "jerk": 0.5}[key]))
                if key != "speed":        # a tick at each step, a number at every other
                    step = {"accel": 2.0, "jerk": 1.0}[key]
                    ax.xaxis.set_major_formatter(FuncFormatter(
                        lambda x, _, step=step: f"{x:g}".replace("-", "−")
                        if abs(x / step - round(x / step)) < 1e-6 else ""))
            narrow = not horizontal or compact                  # one column: short labels
            if not (compact and i == 0):  # compact: the label below only
                ax.set_xlabel({"speed": "speed (m/s)", "accel": "accel. (m/s²)"}.get(
                    key, SHORT_LABEL[key]) if narrow and (key == "speed" or compact)
                    else SHORT_LABEL[key])
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            lines.append(f"{s} {key}: overlap {st['overlap']:.0%}, spread {st['spread']:.2f}, "
                         f"W1 {st['w1']:.3f}, KS {st['ks']:.2f}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if compact:                           # in panel (a)'s empty top left, not below
        axes[0, 0].legend(handles, labels, loc="upper left", frameon=False, fontsize=6,
                          handlelength=1.2, borderaxespad=0.3, labelspacing=0.3)
    else:
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False,
                   fontsize=8)
    fig.align_ylabels(axes[:, 0])          # the left titles in one line, whatever the ticks
    # frames around each set and panel, on the final layout
    from matplotlib.patches import FancyBboxPatch
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.04, wspace=0.05, hspace=0.03)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig.set_layout_engine("none")
    to_fig = fig.transFigure.inverted()

    def frame(x0, y0, x1, y1, color, width):
        x0, y0, x1, y1 = max(x0, 0.003), max(y0, 0.003), min(x1, 0.997), min(y1, 0.997)
        fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="square,pad=0",
                                      transform=fig.transFigure, facecolor="none",
                                      edgecolor=color, linewidth=width, clip_on=False))

    # even tiles per set: equal panels, gaps and margins
    m, g, p_in = (0.005, 0.004, 0.002) if compact else (0.010, 0.012, 0.004)
    n_rows, n_cols = axes.shape
    pos = {}
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            t = ax.get_tightbbox(renderer)
            (tx0, ty0), (tx1, ty1) = to_fig.transform([(t.x0, t.y0), (t.x1, t.y1)])
            a = ax.get_position()
            pos[r, c] = (a.x0 - tx0, tx1 - a.x1, a.y0 - ty0, ty1 - a.y1)   # labels: l, r, b, t
    # the same decoration per column (left, right) and per row (bottom, top): aligned axes
    dec_l = [max(pos[r, c][0] for r in range(n_rows)) for c in range(n_cols)]
    dec_r = [max(pos[r, c][1] for r in range(n_rows)) for c in range(n_cols)]
    dec_b = [max(pos[r, c][2] for c in range(n_cols)) for r in range(n_rows)]
    dec_t = [max(pos[r, c][3] for c in range(n_cols)) for r in range(n_rows)]
    tiles = {}
    for k, sub in enumerate(np.atleast_1d(subs)):
        (sx0, sy0), (sx1, sy1) = to_fig.transform([(sub.bbox.x0, sub.bbox.y0),
                                                   (sub.bbox.x1, sub.bbox.y1)])
        if sub._suptitle is not None:
            title = sub._suptitle.get_window_extent(renderer)
            top = to_fig.transform([(0, title.y0)])[0][1] - g  # below the set's name
        else:
            top = sy1 - m
        cells = ([(k, c) for c in range(n_cols)] if horizontal
                 else [(r, k) for r in range(n_rows)])
        n = len(cells)
        left = sx0 + m
        if sub._supylabel is not None:      # right of the set's name on the left
            set_name = sub._supylabel.get_window_extent(renderer)
            left = max(left, to_fig.transform([(set_name.x1, 0)])[0][0] + g / 2)
        if horizontal:                      # side by side
            w = (sx1 - left - m - (n - 1) * g) / n
            for idx, cell in enumerate(cells):
                x0 = left + idx * (w + g)
                tiles[cell] = (x0, sy0 + m, x0 + w, top)
        else:                               # stacked
            h = (top - sy0 - m - (n - 1) * g) / n
            for idx, cell in enumerate(cells):
                y1 = top - idx * (h + g)
                tiles[cell] = (sx0 + m, y1 - h, sx1 - m, y1)
        frame(sx0, sy0, sx1, sy1, MUTED, 0.6)          # the set's frame: its subfigure
    for (r, c), (x0, y0, x1, y1) in ({} if compact else tiles).items():
        axes[r, c].set_position([x0 + p_in + dec_l[c], y0 + p_in + dec_b[r],
                                 x1 - x0 - 2 * p_in - dec_l[c] - dec_r[c],
                                 y1 - y0 - 2 * p_in - dec_b[r] - dec_t[r]])
        if not compact:                   # small panels: the set frames and grids suffice
            frame(x0, y0, x1, y1, GRID_EDGE, 0.4)
    # the left titles in one line again, on the axes as now placed: at the widest tick labels
    from matplotlib.transforms import blended_transform_factory
    fig.canvas.draw()                                   # the labels where the new axes put them
    labeled = [ax for ax in axes[:, 0] if ax.get_ylabel()]
    center = min((to_fig.transform([((b.x0 + b.x1) / 2, 0)])[0][0]
                  for b in (ax.yaxis.label.get_window_extent(renderer) for ax in labeled)),
                 default=0.0)
    for ax in labeled:
        ax.yaxis.label.set_va("center")
        ax.yaxis.label.set_ha("center")
        ax.yaxis.set_label_coords(center, 0.5,                 # x in the figure, y in the axes
                                  transform=blended_transform_factory(fig.transFigure,
                                                                      ax.transAxes))
    save(fig, name)
    lines += ["", "Jerk from the speed instead (both): spread, the simulated interquartile "
              "range over the recorded one", ""]
    for s, splits in SETS.items():
        pairs = [speed_jerk(r) for split in splits for r in rows_of(split, "closed_loop")]
        rec, sim = [p[0] for p in pairs], [p[1] for p in pairs]
        lines.append(f"- {s}: spread ×{similarity(rec, sim)['spread']:.2f}")
    return lines


def main() -> None:
    for line in distributions_figure(horizontal=True, compact=True):
        print(line)


if __name__ == "__main__":
    main()
