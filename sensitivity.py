"""
sensitivity.py  (Member 4)
Sensitivity of the EDRR (acceptable region in the (T, D0) plane) to the
elimination rate ke, the absorption rate ka and the bioavailability F.

For every changed parameter the petal is recomputed (closed form for M2,
grid method for Mt) and three numbers are reported:
  T_close : longest dosing interval that still has acceptable doses
  area    : area of the acceptable region (h * mg)
  D range : acceptable doses at T = 12 h

Run:  python sensitivity.py        (figures are saved in results/)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from params import GENERIC, make_params
from edrr import oral_bounds, grid_bounds, petal_close, region_area

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

T_GRID = np.linspace(1.0, 40.0, 391)

CASES = {
    "ke": [0.75, 1.0, 1.25],          # multipliers of the nominal value
    "ka": [0.5, 1.0, 2.0],
    "F":  [0.6, 0.8, 1.0],            # absolute values (nominal F = 1)
}


def bounds(model, p):
    if model == "M2":
        return oral_bounds(T_GRID, p)
    return grid_bounds(model, p, T_GRID, npts=801)


def case_params(p, name, v):
    if name == "F":
        return make_params(p, F=v), f"F = {v:.2f}"
    q = make_params(p, **{name: p[name] * v})
    return q, f"{name} = {q[name]:.3g}"


def run(p, model="Mt"):
    """Returns {param: [(label, lo, hi, T_close, area, lo12, hi12), ...]}."""
    i12 = int(np.argmin(np.abs(T_GRID - 12.0)))
    out = {}
    for name, vals in CASES.items():
        rows = []
        for v in vals:
            q, label = case_params(p, name, v)
            lo, hi = bounds(model, q)
            rows.append((label, lo, hi, petal_close(T_GRID, lo, hi),
                         region_area(T_GRID, lo, hi), lo[i12], hi[i12]))
        out[name] = rows
    return out


def plot_sensitivity(p, res, model, fname):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    colors = ("tab:blue", "k", "tab:red")
    for ax, (name, rows) in zip(axes, res.items()):
        for c, (label, lo, hi, Tc, area, *_ ) in zip(colors, rows):
            ok = lo <= hi
            ax.fill_between(T_GRID[ok], lo[ok], hi[ok], color=c, alpha=0.12)
            ax.plot(T_GRID[ok], lo[ok], color=c, lw=2, label=f"{label} (area {area:.0f})")
            ax.plot(T_GRID[ok], hi[ok], color=c, lw=2)
        ax.set_title(f"Effect of {name}")
        ax.set_xlabel("dosing interval T (h)")
        ax.set_ylim(0, 2200)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("dose $D_0$ (mg)")
    title = "M2 (oral)" if model == "M2" else f"Mt (n = {p['n']} transit)"
    fig.suptitle(f"EDRR sensitivity, {title}, window [{p['Dme']:.0f}, {p['DMS']:.0f}] mg")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


def print_table(res, model):
    print(f"\n{model}: {'case':<14}{'T_close (h)':>12}{'area (h*mg)':>13}{'D at T=12 (mg)':>20}")
    for name, rows in res.items():
        for label, lo, hi, Tc, area, lo12, hi12 in rows:
            print(f"    {label:<14}{Tc:>12.1f}{area:>13.0f}{lo12:>11.0f} - {hi12:<6.0f}")


def main():
    p = make_params(GENERIC, n=10)
    for model, fname in (("M2", "m4_sensitivity_oral.png"), ("Mt", "m4_sensitivity_transit.png")):
        res = run(p, model)
        print_table(res, model)
        plot_sensitivity(p, res, model, fname)
    print(f"\nFigures saved in: {RESULTS}")


if __name__ == "__main__":
    main()
