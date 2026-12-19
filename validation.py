"""
validation.py  (Member 2)
Compares the numerical solutions of Member 1 (Euler, RK2) with
  (a) the exact solutions of the paper (analytical.py), and
  (b) scipy.integrate.solve_ivp (third reference),
using absolute error and RMSE, and checks the convergence order.

Run:  python validation.py       (figures are saved in results/)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from params import GENERIC, GLIBEN, make_params
from models import build_system
from dosing import equi_bolus
from solvers import simulate
from analytical import analytical, steady_state, analytical_states

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

MODEL_NAMES = {"M1": "M1 (IV)", "M2": "M2 (oral)", "Mt": "Mt (n=10 transit)"}


# ---------------------------------------------------------------------------
# Error measures
# ---------------------------------------------------------------------------
def abs_error(y, y_ref):
    """Pointwise absolute error |y - y_ref|."""
    return np.abs(np.asarray(y) - np.asarray(y_ref))


def rmse(y, y_ref):
    """Root mean squared error."""
    d = np.asarray(y) - np.asarray(y_ref)
    return float(np.sqrt(np.mean(d ** 2)))


def max_error(y, y_ref):
    return float(abs_error(y, y_ref).max())


# ---------------------------------------------------------------------------
# solve_ivp reference (third reference solution)
# ---------------------------------------------------------------------------
def solve_ivp_reference(model, t, p, dosing, rtol=1e-10, atol=1e-12):
    """
    Integrate dx/dt = Bx with scipy.integrate.solve_ivp, restarting at each dose
    (x[0] += F*D0). Returns ac(t) on the grid t (value right after a dose).
    """
    B, out_idx = build_system(model, p)
    t = np.asarray(t, float)
    times = np.asarray(dosing[0], float)
    amounts = np.asarray(dosing[1], float)
    order = np.argsort(times)
    times, amounts = times[order], amounts[order]

    ac = np.zeros(t.size)
    x = np.zeros(B.shape[0])
    edges = list(times) + [t[-1] + 1e-9]

    for j, (t0, a) in enumerate(zip(times, amounts)):
        t1 = edges[j + 1]
        x = x.copy()
        x[0] += a
        last = j == len(times) - 1
        if last:
            sel = (t >= t0 - 1e-9)
        else:
            sel = (t >= t0 - 1e-9) & (t < t1 - 1e-9)
        t_eval = t[sel]
        # always integrate up to t1 so we know the state at the next dose
        grid = np.concatenate([t_eval, [t1]]) if not last else t_eval
        grid = np.clip(grid, t0, None)
        if grid.size == 0:
            continue
        sol = solve_ivp(lambda _, y: B @ y, (t0, grid[-1]), x, method="DOP853",
                        t_eval=grid, rtol=rtol, atol=atol)
        Y = sol.y
        if last:
            ac[sel] = Y[out_idx]
        else:
            ac[sel] = Y[out_idx, :-1]
            x = Y[:, -1]
    return ac


# ---------------------------------------------------------------------------
# 1. Numerical vs analytical vs solve_ivp
# ---------------------------------------------------------------------------
def compare_all(p, M=6, h=0.01, models=("M1", "M2", "Mt")):
    """Run every model and return a dict of results and error numbers."""
    dose = equi_bolus(p, M)
    t_end = M * p["T"]
    out = {}
    for m in models:
        t, _, ac_eu = simulate(m, t_end, h, p, dose, method="euler")
        _, _, ac_rk = simulate(m, t_end, h, p, dose, method="rk2")
        ac_ex = analytical(m, t, p, dose)
        ac_iv = solve_ivp_reference(m, t, p, dose)
        out[m] = dict(t=t, euler=ac_eu, rk2=ac_rk, exact=ac_ex, ivp=ac_iv)
    return out


def print_error_table(res, h):
    print(f"\nError vs exact solution (h = {h})")
    print(f"{'model':<20}{'method':<10}{'max |err| (mg)':>16}{'RMSE (mg)':>14}")
    for m, r in res.items():
        for name in ("euler", "rk2", "ivp"):
            print(f"{MODEL_NAMES[m]:<20}{name:<10}"
                  f"{max_error(r[name], r['exact']):>16.3e}{rmse(r[name], r['exact']):>14.3e}")


def plot_comparison(res, p, fname="val_numerical_vs_analytical.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (m, r) in zip(axes, res.items()):
        ax.plot(r["t"], r["exact"], "k-", lw=2, label="exact (paper)")
        ax.plot(r["t"], r["rk2"], "r--", lw=1.2, label="RK2")
        ax.plot(r["t"], r["euler"], "b:", lw=1.2, label="Euler")
        ax.plot(r["t"][::60], r["ivp"][::60], "go", ms=4, label="solve_ivp")
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("t (h)")
        ax.set_ylabel("$a_c$ (mg)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Numerical vs analytical solution (6 equi-bolus doses, h = 0.01)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


def plot_error_in_time(res, fname="val_abs_error_time.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (m, r) in zip(axes, res.items()):
        ax.semilogy(r["t"], abs_error(r["euler"], r["exact"]) + 1e-18, "b", label="Euler")
        ax.semilogy(r["t"], abs_error(r["rk2"], r["exact"]) + 1e-18, "r", label="RK2")
        ax.semilogy(r["t"], abs_error(r["ivp"], r["exact"]) + 1e-18, "g", label="solve_ivp")
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("t (h)")
        ax.set_ylabel("|error| (mg)")
        ax.set_ylim(1e-14, None)
        ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    fig.suptitle("Absolute error with respect to the exact solution (h = 0.01)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Convergence study: error vs h (log-log)
# ---------------------------------------------------------------------------
def convergence_study(p, M=4, hs=(0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625),
                      models=("M1", "M2", "Mt")):
    """Max error (over the grid) of Euler and RK2 against the exact solution
    for a list of step sizes. T/h must be an integer for every h."""
    dose = equi_bolus(p, M)
    t_end = M * p["T"]
    hs = np.array(hs)
    err = {m: {"euler": [], "rk2": []} for m in models}
    for m in models:
        for h in hs:
            for method in ("euler", "rk2"):
                t, _, ac = simulate(m, t_end, h, p, dose, method=method)
                err[m][method].append(max_error(ac, analytical(m, t, p, dose)))
    return hs, {m: {k: np.array(v) for k, v in d.items()} for m, d in err.items()}


def fit_order(hs, e):
    """Slope of log(e) vs log(h): the observed order of convergence."""
    return float(np.polyfit(np.log(hs), np.log(e), 1)[0])


def plot_convergence(hs, err, fname="val_convergence.png"):
    fig, axes = plt.subplots(1, len(err), figsize=(15, 4.2))
    for ax, (m, d) in zip(np.atleast_1d(axes), err.items()):
        so_e = fit_order(hs, d["euler"])
        so_r = fit_order(hs, d["rk2"])
        ax.loglog(hs, d["euler"], "bo-", label=f"Euler (slope {so_e:.2f})")
        ax.loglog(hs, d["rk2"], "rs-", label=f"RK2 (slope {so_r:.2f})")
        ax.loglog(hs, d["euler"][0] * (hs / hs[0]), "b--", alpha=0.4, label="slope 1")
        ax.loglog(hs, d["rk2"][0] * (hs / hs[0]) ** 2, "r--", alpha=0.4, label="slope 2")
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("step size h (h)")
        ax.set_ylabel("max |error| (mg)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Convergence: Euler is first order, RK2 is second order")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Steady state: closed form vs long multi-dose run
# ---------------------------------------------------------------------------
def steady_state_check(p, models=("M1", "M2", "Mt"), M=80):
    """Compare steady_state() with the last dosing interval of an M-dose exact
    solution. Returns {model: max relative difference}."""
    T = p["T"]
    ti = np.linspace(0, T, 200, endpoint=False)
    dose = equi_bolus(p, M)
    out = {}
    for m in models:
        a_M = analytical(m, ti + (M - 1) * T, p, dose)
        a_ss = steady_state(m, ti, p)
        out[m] = float(np.abs(a_M - a_ss).max() / np.abs(a_ss).max())
    return out


def plot_steady_state(p, M=12, h=0.01, fname="val_steady_state.png"):
    """Time course approaching the periodic steady state (overlaid on the last interval)."""
    T = p["T"]
    dose = equi_bolus(p, M)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, m in zip(axes, ("M1", "M2", "Mt")):
        t, _, ac = simulate(m, M * T, h, p, dose, method="rk2")
        ax.plot(t, ac, "r", lw=1.2, label="RK2 numerical")
        ti = np.linspace(0, T, 400, endpoint=False)
        ax.plot(ti + (M - 1) * T, steady_state(m, ti, p), "k--", lw=2,
                label="steady state (exact)")
        ax.axhline(p["Dme"], color="g", ls=":", label="$D_{me}$")
        ax.axhline(p["DMS"], color="m", ls=":", label="$D_{MS}$")
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("t (h)")
        ax.set_ylabel("$a_c$ (mg)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Approach to the periodic steady state (D0 = 500 mg, T = 12 h)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Glibenclamide set (paper Fig. 5): needs a small step because k = 12.76
# ---------------------------------------------------------------------------
def glibenclamide_check(M=6, h=0.005):
    p = GLIBEN
    dose = equi_bolus(p, M)
    t, _, ac_rk = simulate("Mt", M * p["T"], h, p, dose, method="rk2")
    ac_ex = analytical("Mt", t, p, dose)
    return max_error(ac_rk, ac_ex), rmse(ac_rk, ac_ex)


# ---------------------------------------------------------------------------
def main():
    p = make_params(GENERIC, n=10)      # k = n / MTT = 10 / 3 h^-1
    h = 0.01

    # 1. comparison
    res = compare_all(p, M=6, h=h)
    print_error_table(res, h)
    plot_comparison(res, p)
    plot_error_in_time(res)

    # 2. convergence
    hs, err = convergence_study(p)
    print("\nObserved order of convergence (slope of log error vs log h):")
    for m, d in err.items():
        print(f"  {MODEL_NAMES[m]:<20} Euler: {fit_order(hs, d['euler']):.2f}"
              f"   RK2: {fit_order(hs, d['rk2']):.2f}")
    plot_convergence(hs, err)

    # 3. steady state
    print("\nSteady state formula vs 80-dose exact solution (max relative diff):")
    for m, v in steady_state_check(p).items():
        print(f"  {MODEL_NAMES[m]:<20} {v:.2e}")
    plot_steady_state(p)

    # 4. glibenclamide
    me, rm = glibenclamide_check()
    print(f"\nGlibenclamide (Mt, RK2, h=0.005): max error {me:.2e} mg, RMSE {rm:.2e} mg")
    print(f"\nFigures saved in: {RESULTS}")


if __name__ == "__main__":
    main()