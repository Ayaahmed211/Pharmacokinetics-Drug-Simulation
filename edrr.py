"""
edrr.py  (Member 4)
Equi-Dosing Regimen Regions (EDRRs), Hof & Bridge (2021), Section 5.

A regimen (T, D0) is *acceptable* when the periodic steady state stays inside
the therapeutic window   Dme <= a_c(t) <= DMS   for all t.

Because every model is linear, the steady state is proportional to D0:
    a_c^inf(t; T, D0) = D0 * u(t; T),   u = steady state for D0 = 1.
So, for each T, the acceptable doses form an interval
    D_lo(T) = Dme / min_t u(t; T)   <=  D0  <=   D_hi(T) = DMS / max_t u(t; T)
and the region is the "petal" between the two curves, closing at the T where
D_lo = D_hi.

  M1 (IV)    : closed form (paper Eqs. 5.3, 5.4)
               D_lo = Dme (e^{ke T} - 1) / F,   D_hi = DMS (1 - e^{-ke T}) / F
  M2 (oral)  : f_lo(T), f_hi(T) (paper Eq. 5.6), from the steady state Eq. 3.11:
               trough at t = 0, peak at
               t* = ln[ ka (1 - e^{-ke T}) / (ke (1 - e^{-ka T})) ] / (ka - ke)
  Mt (transit): numerical grid method (paper Table 3): on a (T, D0) grid the
               steady-state profile of Member 2 (Eqs. 3.19-3.30) is evaluated,
               its min and max are compared with the window, and each grid
               point is classified.

Classes: 0 acceptable, 1 toxic (max > DMS only), 2 sub-therapeutic
(min < Dme only), 3 both.

Run:  python edrr.py        (figures are saved in results/)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from params import GENERIC, make_params
from dosing import equi_bolus
from solvers import simulate
from analytical import steady_state, m2_steady

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

CLASS_NAMES = ["acceptable", "toxic", "sub-therapeutic", "toxic and sub-therapeutic"]
CLASS_COLORS = ["#7fc97f", "#f0027f", "#80b1d3", "#fdc086"]
MODEL_TITLES = {"M1": "M1 (IV bolus)", "M2": "M2 (oral)", "Mt": "Mt (oral, n transit)"}


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------
def iv_bounds(T, p):
    """Eqs. 5.3 and 5.4: lower and upper dose bounds for M1."""
    T = np.asarray(T, float)
    ke, F = p["ke"], p["F"]
    lo = p["Dme"] * (np.exp(ke * T) - 1.0) / F
    hi = p["DMS"] * (1.0 - np.exp(-ke * T)) / F
    return lo, hi


def iv_T_max(p):
    """Longest interval with a non-empty IV region: D_lo = D_hi."""
    return np.log(p["DMS"] / p["Dme"]) / p["ke"]


def oral_peak_time(T, p):
    """Time of the steady-state peak of M2 within one interval."""
    ka, ke = p["ka"], p["ke"]
    T = np.asarray(T, float)
    return np.log(ka * (1 - np.exp(-ke * T)) / (ke * (1 - np.exp(-ka * T)))) / (ka - ke)


def oral_bounds(T, p):
    """Eq. 5.6: f_lo(T) and f_hi(T) for M2 (exact trough and peak of Eq. 3.11)."""
    T = np.atleast_1d(np.asarray(T, float))
    lo = np.zeros_like(T)
    hi = np.zeros_like(T)
    for i, Ti in enumerate(T):
        q = make_params(p, T=Ti, D0=1.0)
        u_min = m2_steady(0.0, q)
        u_max = m2_steady(oral_peak_time(Ti, q), q)
        lo[i] = p["Dme"] / u_min
        hi[i] = p["DMS"] / u_max
    return lo, hi


# ---------------------------------------------------------------------------
# Numerical (grid) method, works for every model
# ---------------------------------------------------------------------------
def unit_extrema(model, p, T, npts=1201):
    """min and max of the steady state over one interval for D0 = 1."""
    q = make_params(p, T=T, D0=1.0)
    t = np.linspace(0.0, T, npts)
    u = steady_state(model, t, q)
    return float(u.min()), float(u.max())


def grid_bounds(model, p, T_grid, npts=1201):
    """D_lo(T), D_hi(T) from the numerical steady-state profile."""
    lo = np.zeros(len(T_grid))
    hi = np.zeros(len(T_grid))
    for i, T in enumerate(T_grid):
        umin, umax = unit_extrema(model, p, T, npts)
        lo[i] = p["Dme"] / umin
        hi[i] = p["DMS"] / umax
    return lo, hi


def classify_value(cmin, cmax, p):
    tox = cmax > p["DMS"]
    sub = cmin < p["Dme"]
    return np.where(tox & sub, 3, np.where(tox, 1, np.where(sub, 2, 0)))


def classify_grid(model, p, T_grid, D_grid, npts=1201):
    """
    Table 3 grid method: for every (T, D0) on the grid compute the steady-state
    min and max (D0 times the unit profile) and classify the regimen.
    Returns an int array of shape (len(D_grid), len(T_grid)).
    """
    C = np.zeros((len(D_grid), len(T_grid)), dtype=int)
    D = np.asarray(D_grid, float)
    for j, T in enumerate(T_grid):
        umin, umax = unit_extrema(model, p, T, npts)
        C[:, j] = classify_value(D * umin, D * umax, p)
    return C


def classify_regimen(model, p, T, D0):
    umin, umax = unit_extrema(model, p, T)
    return int(classify_value(D0 * umin, D0 * umax, p)), D0 * umin, D0 * umax


def petal_close(T_grid, lo, hi):
    """Largest T on the grid where the acceptable interval is not empty."""
    ok = lo <= hi
    return float(T_grid[ok].max()) if np.any(ok) else np.nan


def region_area(T_grid, lo, hi):
    """Area of the acceptable region in the (T, D0) plane (h * mg)."""
    w = np.clip(hi - lo, 0.0, None)
    return float(np.trapezoid(w, T_grid))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_closed_forms(p, T_grid):
    """Closed-form bounds vs the grid method (relative difference)."""
    lo1, hi1 = iv_bounds(T_grid, p)
    glo1, ghi1 = grid_bounds("M1", p, T_grid, npts=4001)
    lo2, hi2 = oral_bounds(T_grid, p)
    glo2, ghi2 = grid_bounds("M2", p, T_grid, npts=4001)
    rel = lambda a, b: float(np.max(np.abs(a - b) / b))
    return {"M1 lo": rel(glo1, lo1), "M1 hi": rel(ghi1, hi1),
            "M2 lo": rel(glo2, lo2), "M2 hi": rel(ghi2, hi2)}


def check_by_simulation(p, T, D0, n_doses=None, h=0.01):
    """Run many doses with RK2 and read trough/peak of the last interval."""
    q = make_params(p, T=T, D0=D0)
    n_doses = n_doses or int(np.ceil(200.0 / T))
    t, _, ac = simulate("Mt", n_doses * T, h, q, equi_bolus(q, n_doses))
    last = ac[-int(round(T / h)) - 1:]
    return float(last.min()), float(last.max())


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_edrr(p, T_grid, D_grid, fname="m4_edrr_regions.png"):
    cmap = ListedColormap(CLASS_COLORS)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    out = {}
    for ax, model in zip(axes, ("M1", "M2", "Mt")):
        C = classify_grid(model, p, T_grid, D_grid)
        ax.pcolormesh(T_grid, D_grid, C, cmap=cmap, vmin=-0.5, vmax=3.5, shading="nearest")
        if model == "M1":
            lo, hi = iv_bounds(T_grid, p)
            label = "closed form (5.3, 5.4)"
        elif model == "M2":
            lo, hi = oral_bounds(T_grid, p)
            label = "$f_{lo}, f_{hi}$ (5.6)"
        else:
            lo, hi = grid_bounds(model, p, T_grid)
            label = "grid method"
        ok = lo <= hi
        ax.plot(T_grid[ok], lo[ok], "k-", lw=2, label=label)
        ax.plot(T_grid[ok], hi[ok], "k-", lw=2)
        ax.plot(p["T"], p["D0"], "w*", ms=14, mec="k", label=f"T={p['T']:.0f} h, D0={p['D0']:.0f} mg")
        ax.set_title(MODEL_TITLES[model])
        ax.set_xlabel("dosing interval T (h)")
        ax.set_ylim(D_grid[0], D_grid[-1])
        ax.legend(loc="upper left", fontsize=8)
        out[model] = dict(lo=lo, hi=hi, C=C, Tclose=petal_close(T_grid, lo, hi),
                          area=region_area(T_grid, lo, hi))
    axes[0].set_ylabel("dose $D_0$ (mg)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS]
    fig.legend(handles, CLASS_NAMES, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Equi-dosing regimen regions, window [{p['Dme']:.0f}, {p['DMS']:.0f}] mg")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return out


def example_regimens(p):
    """One regimen of each class for the transit model (like Figs. 9 and 10)."""
    return [(12.0, 500.0), (12.0, 950.0), (12.0, 300.0), (30.0, 1400.0)]


def plot_time_courses(p, model="Mt", h=0.01, t_end=144.0, fname="m4_edrr_time_courses.png"):
    regs = example_regimens(p)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    info = []
    for ax, (T, D0) in zip(axes.ravel(), regs):
        q = make_params(p, T=T, D0=D0)
        M = int(np.ceil(t_end / T))
        t, _, ac = simulate(model, M * T, h, q, equi_bolus(q, M))
        c, cmin, cmax = classify_regimen(model, p, T, D0)
        ax.plot(t, ac, color=CLASS_COLORS[c] if c != 0 else "tab:green", lw=1.5)
        ax.axhspan(p["Dme"], p["DMS"], color="0.9", zorder=0)
        ax.axhline(p["Dme"], color="k", ls="--", lw=1)
        ax.axhline(p["DMS"], color="r", ls="--", lw=1)
        ax.set_title(f"T = {T:.0f} h, D0 = {D0:.0f} mg: {CLASS_NAMES[c]}")
        ax.set_ylabel("$a_c$ (mg)")
        ax.grid(alpha=0.3)
        info.append((T, D0, CLASS_NAMES[c], cmin, cmax))
    for ax in axes[1]:
        ax.set_xlabel("t (h)")
    fig.suptitle(f"Example regimens for {MODEL_TITLES[model]} (grey band = therapeutic window)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return info


# ---------------------------------------------------------------------------
def main():
    p = make_params(GENERIC, n=10)                  # k = 10/3 1/h
    T_grid = np.linspace(1.0, 30.0, 291)
    D_grid = np.linspace(0.0, 1600.0, 321)

    print("\nClosed-form bounds vs grid method (max relative difference):")
    for k_, v in check_closed_forms(p, T_grid).items():
        print(f"   {k_}: {v:.1e}")

    out = plot_edrr(p, T_grid, D_grid)
    print(f"\nIV petal closes at T = ln(DMS/Dme)/ke = {iv_T_max(p):.2f} h")
    print(f"{'model':<6}{'T_close (h)':>12}{'area (h*mg)':>13}{'D range at T=12 (mg)':>24}")
    i12 = int(np.argmin(np.abs(T_grid - 12.0)))
    for m, r in out.items():
        print(f"{m:<6}{r['Tclose']:>12.2f}{r['area']:>13.0f}"
              f"{r['lo'][i12]:>12.1f} - {r['hi'][i12]:<9.1f}")

    print("\nExample regimens (Mt), steady state from Member 2 vs RK2 with many doses:")
    for T, D0, name, cmin, cmax in plot_time_courses(p):
        smin, smax = check_by_simulation(p, T, D0)
        print(f"   T={T:>4.0f} D0={D0:>6.0f}: {name:<26} min {cmin:7.1f} (RK2 {smin:7.1f})"
              f"  max {cmax:7.1f} (RK2 {smax:7.1f})")
    print(f"\nFigures saved in: {RESULTS}")


if __name__ == "__main__":
    main()
