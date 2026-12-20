"""
refinement.py  (Member 3)
Levels of refinement: M1 (IV)  ->  M2 (oral)  ->  Mt (oral + transit chain).

All three models get the same regimen (GENERIC drug, D0 = 500 mg every 12 h)
and are solved with the RK2 solver of Member 1. The exact solutions of
Member 2 are used to check the numbers.

Run:  python refinement.py        (figures are saved in results/)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from params import GENERIC, make_params
from dosing import single_dose, equi_bolus
from solvers import simulate
from analytical import analytical, steady_state_extrema

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

MODELS = ("M1", "M2", "Mt")
LABELS = {"M1": "M1: IV bolus", "M2": "M2: oral", "Mt": "Mt: oral + 10 transit"}
COLORS = {"M1": "tab:blue", "M2": "tab:orange", "Mt": "tab:green"}


def run_models(p, dosing, t_end, h=0.01):
    """Run M1, M2 and Mt with the same dose. Returns {model: (t, ac)}."""
    out = {}
    for m in MODELS:
        t, _, ac = simulate(m, t_end, h, p, dosing, method="rk2")
        out[m] = (t, ac)
    return out


def summary(t, ac):
    """Peak level, time of peak and level at the end of the run."""
    i = int(np.argmax(ac))
    return ac[i], t[i], ac[-1]


def single_dose_table(p, t_end=48.0, h=0.01):
    """Cmax, tmax for one dose of every model (RK2 vs exact)."""
    dose = single_dose(p)
    res = run_models(p, dose, t_end, h)
    rows = []
    for m, (t, ac) in res.items():
        cmax, tmax, _ = summary(t, ac)
        exact = analytical(m, t, p, dose)
        rows.append((m, cmax, tmax, float(np.abs(ac - exact).max())))
    return res, rows


def steady_table(p):
    """Steady-state trough/peak of each model (exact, Member 2)."""
    rows = []
    for m in MODELS:
        lo, hi = steady_state_extrema(m, p)
        rows.append((m, lo, hi, hi - lo))
    return rows


def plot_refinement(p, M=8, h=0.01, fname="m3_refinement_levels.png"):
    """Single dose and multi-dose time courses of the three levels."""
    single, _ = single_dose_table(p, 48.0, h)
    multi = run_models(p, equi_bolus(p, M), M * p["T"], h)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for m in MODELS:
        axes[0].plot(*single[m], color=COLORS[m], lw=2, label=LABELS[m])
        axes[1].plot(*multi[m], color=COLORS[m], lw=1.6, label=LABELS[m])
    for ax in axes:
        ax.axhline(p["Dme"], color="k", ls="--", lw=1)
        ax.axhline(p["DMS"], color="r", ls="--", lw=1)
        ax.set_xlabel("t (h)")
        ax.set_ylabel("$a_c$ (mg)")
        ax.grid(alpha=0.3)
    axes[0].set_title(f"Single dose, $D_0$ = {p['D0']:.0f} mg")
    axes[1].set_title(f"{M} doses every T = {p['T']:.0f} h")
    axes[1].text(0.5, p["DMS"] + 15, "$D_{MS}$", color="r")
    axes[1].text(0.5, p["Dme"] + 15, "$D_{me}$", color="k")
    axes[0].legend()
    fig.suptitle("Levels of refinement: IV  ->  oral  ->  oral with transit compartments")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


def main():
    p = make_params(GENERIC, n=10)          # k = n / MTT = 3.33 1/h
    _, rows = single_dose_table(p)
    print("\nSingle dose (RK2, h = 0.01)")
    print(f"{'model':<6}{'Cmax (mg)':>12}{'tmax (h)':>10}{'max|RK2-exact|':>17}")
    for m, cmax, tmax, err in rows:
        print(f"{m:<6}{cmax:>12.1f}{tmax:>10.2f}{err:>17.2e}")

    print("\nPeriodic steady state (exact)")
    print(f"{'model':<6}{'trough':>10}{'peak':>10}{'swing':>10}")
    for m, lo, hi, sw in steady_table(p):
        print(f"{m:<6}{lo:>10.1f}{hi:>10.1f}{sw:>10.1f}")

    plot_refinement(p)
    print(f"\nFigure saved in: {RESULTS}")


if __name__ == "__main__":
    main()
