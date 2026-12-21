"""
monte_carlo.py  (Member 4)
Inter-patient variability for the transit model Mt (GENERIC drug, n = 10).

Each virtual patient gets its own k, ka and ke, drawn from log-normal
distributions centred (median) on the nominal values with a coefficient of
variation CV (20 % and 30 % are run):
    theta_i = theta_nom * exp(sigma * z),  z ~ N(0, 1),  sigma = sqrt(ln(1 + CV^2))

For each regimen (T, D0) the periodic steady state of every patient is
computed with Member 2's exact solution, and the patient is counted as
  inside      : Dme <= a_c(t) <= DMS for the whole interval
  toxic       : peak above DMS
  sub-therap. : trough below Dme
(a patient can be both toxic and sub-therapeutic).

Run:  python monte_carlo.py        (figures are saved in results/)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from params import GENERIC, make_params, get_k
from dosing import equi_bolus
from solvers import simulate
from analytical import steady_state

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

# same daily dose (1000 mg/day) split in different ways, plus two other doses at 12 h
REGIMENS = [(6.0, 250.0), (8.0, 333.3), (12.0, 500.0), (24.0, 1000.0),
            (12.0, 400.0), (12.0, 600.0)]


def sample_patients(p, n_pat, cv, seed=0):
    """Log-normal k, ka, ke for n_pat patients. Returns dict of arrays."""
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    nom = {"k": get_k(p), "ka": p["ka"], "ke": p["ke"]}
    return {name: v * np.exp(sigma * rng.standard_normal(n_pat)) for name, v in nom.items()}


def patient_params(p, pats, i):
    return make_params(p, k=pats["k"][i], ka=pats["ka"][i], ke=pats["ke"][i])


def unit_extrema_patient(q, T, npts=481):
    """Steady-state min and max for D0 = 1 (the levels are linear in D0)."""
    t = np.linspace(0.0, T, npts)
    u = steady_state("Mt", t, make_params(q, T=T, D0=1.0))
    return u.min(), u.max()


def run_mc(p, n_pat=1000, cv=0.25, seed=0, regimens=REGIMENS):
    pats = sample_patients(p, n_pat, cv, seed)
    Ts = sorted({T for T, _ in regimens})
    umin = {T: np.zeros(n_pat) for T in Ts}
    umax = {T: np.zeros(n_pat) for T in Ts}
    for i in range(n_pat):
        q = patient_params(p, pats, i)
        for T in Ts:
            umin[T][i], umax[T][i] = unit_extrema_patient(q, T)

    res = []
    for T, D0 in regimens:
        cmin, cmax = D0 * umin[T], D0 * umax[T]
        tox = cmax > p["DMS"]
        sub = cmin < p["Dme"]
        inside = ~tox & ~sub
        res.append(dict(T=T, D0=D0, inside=100 * inside.mean(), toxic=100 * tox.mean(),
                        sub=100 * sub.mean(), cmin=cmin, cmax=cmax))
    return pats, res


def plot_bars(results_by_cv, fname="m4_monte_carlo_window.png"):
    fig, axes = plt.subplots(1, len(results_by_cv), figsize=(7 * len(results_by_cv), 4.8),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (cv, res) in zip(axes, results_by_cv.items()):
        x = np.arange(len(res))
        w = 0.27
        ax.bar(x - w, [r["inside"] for r in res], w, color="tab:green", label="inside window")
        ax.bar(x, [r["toxic"] for r in res], w, color="tab:red", label="toxic (peak > DMS)")
        ax.bar(x + w, [r["sub"] for r in res], w, color="tab:blue", label="sub-therapeutic")
        for xi, r in zip(x, res):
            ax.text(xi - w, r["inside"] + 1, f"{r['inside']:.0f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={r['T']:.0f} h\nD0={r['D0']:.0f}" for r in res], fontsize=8)
        ax.set_title(f"CV = {100 * cv:.0f} % on k, ka, ke")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("% of virtual patients")
    axes[0].legend(fontsize=8)
    fig.suptitle("Monte Carlo: patients whose steady state stays in [Dme, DMS] (Mt, n = 10)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


def plot_scatter_and_courses(p, pats, res, n_show=60, h=0.01, M=12,
                             fname="m4_monte_carlo_patients.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    r = next(r for r in res if r["T"] == 12.0 and abs(r["D0"] - 500) < 1)
    inside = (r["cmax"] <= p["DMS"]) & (r["cmin"] >= p["Dme"])
    axes[0].scatter(r["cmin"][inside], r["cmax"][inside], s=6, c="tab:green", label="inside")
    axes[0].scatter(r["cmin"][~inside], r["cmax"][~inside], s=6, c="tab:red", label="outside")
    axes[0].axvline(p["Dme"], color="k", ls="--")
    axes[0].axhline(p["DMS"], color="r", ls="--")
    axes[0].set_xlabel("steady-state trough (mg)")
    axes[0].set_ylabel("steady-state peak (mg)")
    axes[0].set_title(f"T = 12 h, D0 = 500 mg: {r['inside']:.1f} % inside")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    q0 = make_params(p, T=12.0, D0=500.0)
    dose = equi_bolus(q0, M)
    for i in range(n_show):
        q = make_params(q0, k=pats["k"][i], ka=pats["ka"][i], ke=pats["ke"][i])
        t, _, ac = simulate("Mt", M * 12.0, h, q, dose)
        axes[1].plot(t, ac, color="tab:gray", lw=0.6, alpha=0.6)
    t, _, ac = simulate("Mt", M * 12.0, h, q0, dose)
    axes[1].plot(t, ac, "k", lw=2, label="nominal patient")
    axes[1].axhline(p["Dme"], color="k", ls="--")
    axes[1].axhline(p["DMS"], color="r", ls="--")
    axes[1].set_xlabel("t (h)")
    axes[1].set_ylabel("$a_c$ (mg)")
    axes[1].set_title(f"{n_show} virtual patients (RK2), T = 12 h, D0 = 500 mg")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)


def main(n_pat=1000):
    p = make_params(GENERIC, n=10)
    results = {}
    for cv in (0.20, 0.30):
        pats, res = run_mc(p, n_pat=n_pat, cv=cv, seed=42)
        results[cv] = res
        print(f"\nCV = {100 * cv:.0f} %, {n_pat} patients")
        print(f"   {'T (h)':>6}{'D0 (mg)':>9}{'inside %':>10}{'toxic %':>9}{'sub %':>8}")
        for r in res:
            print(f"   {r['T']:>6.0f}{r['D0']:>9.0f}{r['inside']:>10.1f}"
                  f"{r['toxic']:>9.1f}{r['sub']:>8.1f}")
        if cv == 0.30:
            plot_scatter_and_courses(p, pats, res)
    plot_bars(results)
    print(f"\nFigures saved in: {RESULTS}")


if __name__ == "__main__":
    main()
