"""Table of the model's parameters, read from params/, with how each is obtained: D from the
data, R open-loop replay, C closed loop, G given, S setting.

    python -m figures.appendix.parameters
"""
import os

from common.params import load_params
from figures.style import OUT_DIR


def main() -> None:
    v, sp, mpc = load_params("vehicle"), load_params("speed_profile"), load_params("mpc")
    o, j, c = load_params("outer_area"), load_params("junction_check"), load_params("safety_corridor")
    f, lo = load_params("following"), load_params("lane_offsets")
    off = list(lo["offsets_m"].values())
    rows = [
        ("Vehicle", None),
        ("length $\\times$ width", f"{v['length_m']:.2f} $\\times$ {v['width_m']:.2f}", "m", "G"),
        ("wheelbase $L$", f"{v['wheelbase_m']:.2f}", "m", "G"),
        ("point without side slip, behind $G$, $e$", f"{v['no_slip_behind_gps_m']:.3f}", "m", "D"),
        ("maximum steering angle", f"{v['max_steer_deg']:.1f}", "$^\\circ$", "D"),
        ("Other road users", None),
        ("perception delay $\\tau$", f"{load_params('perception')['delay_s']:.1f}", "s", "G"),
        ("Global planner", None),
        (f"lateral offsets of {len(off)} lanes", f"{min(off):.2f} to {max(off):.2f}", "m", "D"),
        ("cruise speed", f"{sp['cruise_kmh'] / 3.6:.2f}", "m/s", "D"),
        ("turn speed (junction turn)", f"{sp['plateau_kmh'] / 3.6:.2f}", "m/s", "D"),
        ("turn speed per curvature", f"{sp['turn_line']['slope_kmh'] / 3.6:.2f}", "m$^2$/s", "D"),
        ("launch, braking into a turn, stopping rate",
         f"{sp['launch_mps2']:.2f}, {sp['brake_mps2']:.2f}, {sp['stop_decel_mps2']:.2f}", "m/s$^2$", "D"),
        ("jerk (every transition)", f"{sp['jerk_mps3']:.2f}", "m/s$^3$", "D"),
        ("onset, release in a turn (share of its length)",
         f"{sp['start_lead']:.3f}, {sp['end_lead']:.3f}", "--", "D"),
        ("turn: curvature, over, heading change",
         f"{sp['turn_kappa']:.3f}, {sp['turn_sustain_m']:.0f}, {sp['turn_heading_deg']:.0f}",
         "1/m, m, $^\\circ$", "S"),
        ("Car following", None),
        ("minimum gap at standstill $d$", f"{f['min_gap_m']:.2f}", "m", "D"),
        ("braking rate of the gap edge $b$", f"{f['decel_mps2']:.2f}", "m/s$^2$", "D"),
        ("spring gain $\\alpha$, leader share $\\beta$",
         f"{f['hold_gain_per_s']:.3f}, {f['hold_lead_share']:.2f}", "1/s, --", "R"),
        ("spring standstill gap $s_0$", f"{f['hold_gap_m']:.2f}", "m", "R"),
        ("Outer area", None),
        ("slowdown deceleration", f"{o['decel_mps2']:.2f}", "m/s$^2$", "D"),
        ("slowdown onset, release jerk", f"{o['onset_jerk_mps3']:.2f}, {o['release_jerk_mps3']:.2f}",
         "m/s$^3$", "D"),
        ("area: beside, behind front bumper", f"{o['beside_m']:.2f}, {o['behind_m']:.2f}", "m", "R"),
        ("area: reach, headway", f"{o['reach_m']:.1f}, {o['headway_s']:.1f}", "m, s", "S"),
        ("Junction check", None),
        ("stopping position before the line", f"{j['stop_gap_m']:.1f}", "m", "D"),
        ("conflict zone up, down", f"{j['up_m']:.1f}, {j['down_m']:.1f}", "m", "R"),
        ("check from", f"{j['check_from_m']:.1f}", "m", "S"),
        ("commit point", f"{j['commit_m']:.1f}", "m", "R"),
        ("decision delay, waiting time", f"{j['delay_s']:.2f}, {j['wait_s']:.2f}", "s", "R"),
        ("Safety corridor", None),
        ("emergency deceleration, jerk", f"{c['decel_mps2']:.1f}, {c['jerk_mps3']:.0f}",
         "m/s$^2$, m/s$^3$", "D"),
        ("corridor: beside, reach, headway",
         f"{c['beside_m']:.2f}, {c['reach_m']:.1f}, {c['headway_s']:.1f}",
         "m, m, s", "R"),
        ("Model predictive controller", None),
        ("acceleration limits", f"{mpc['min_accel_mps2']:.2f}, {mpc['max_accel_mps2']:.2f}", "m/s$^2$", "D"),
        ("steering-rate limit", f"{mpc['max_steer_rate_dps']:.1f}", "$^\\circ$/s", "D"),
        ("jerk limit", f"{mpc['max_jerk_mps3']:.1f}", "m/s$^3$", "S"),
        ("cost scales: lateral, heading, speed",
         f"{mpc['lateral_scale_m']:.3f}, {mpc['heading_scale_rad']:.2f}, {mpc['speed_scale_mps']:.3f}",
         "m, rad, m/s", "C"),
        ("cost scales: acceleration, steering",
         f"{mpc['accel_scale_mps2']:.2f}, {mpc['steer_scale_rad']:.3f}", "m/s$^2$, rad", "C"),
        ("cost scales: change of acceleration, steering",
         f"{mpc['accel_change_scale_mps2']:.3f}, {mpc['steer_change_scale_rad']:.3f}", "m/s$^2$, rad", "C"),
    ]
    lines = ["\\begin{table}[!t]", "\\centering", "\\footnotesize",
             "\\caption{Model parameters and how each is obtained: D~from the data, R~open-loop replay, "
             "C~closed loop, G~given (spec sheet, literature), S~setting.}",
             "\\label{tab:parameters}", "\\begin{tabular}{@{}llll@{}}", "\\toprule",
             "Parameter & Value & Unit & Fit \\\\"]
    for r in rows:
        if r[1] is None:
            lines += ["\\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{r[0]}}}}} \\\\"]
        else:
            value = " ".join(("$-$" + w[1:]) if w.startswith("-") else w for w in r[1].split(" "))
            lines.append(f"\\quad {r[0]} & {value} & {r[2]} & {r[3]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out = OUT_DIR
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "parameters.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
