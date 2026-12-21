"""
transit_analysis.py  (Member 3)
Analysis of the transit compartment model Mt (Hof & Bridge 2021, Sections 2-4).

  1) Effect of the number of transit compartments n (fixed MTT) and
     convergence to the pure time-lag model            (like Fig. 4)
  2) Time-lag model vs transit model: steady-state fluctuation (like Fig. 7)
  3) Fixed MTT vs fixed k
  4) Effect of ka and ke
  5) Optional: least-squares fit of pseudo-data and the flip-flop
     (non-identifiability) of k and ka when n = 1

Run:  python transit_analysis.py        (figures are saved in results/)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from params import GENERIC, make_params, get_k
from dosing import single_dose, equi_bolus
from solvers import simulate
from analytical import analytical, steady_state, m2_steady

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

N_LIST = (1, 3, 10, 20, 60, 100)


# ---------------------------------------------------------------------------
# Time-lag model
# ---------------------------------------------------------------------------
def timelag(t, p, dosing, tau=None):
    """
    Oral model with a pure delay: every dose reaches the absorption
    compartment tau hours after it is taken (tau = MTT by default).
    It is M2 with all dose times shifted by tau, so the exact M2 solution
    of Member 2 is used.
    """
    tau = p["MTT"] if tau is None else tau
    times, amounts = dosing
    return analytical("M2", t, p, (np.asarray(times) + tau, amounts))


def timelag_steady(t_inf, p, tau=None):
    """Periodic steady state of the time-lag model: the M2 steady state
    shifted by tau (modulo T). Its trough and peak equal those of M2."""
    tau = p["MTT"] if tau is None else tau
    return m2_steady(np.mod(np.asarray(t_inf, float) - tau, p["T"]), p)


def fluctuation(y):
    """Peak-to-trough swing of a steady-state profile (mg)."""
    return float(np.max(y) - np.min(y))


# ---------------------------------------------------------------------------
# 1) number of transit compartments, fixed MTT
# ---------------------------------------------------------------------------
def n_study(p, t_end=36.0, npts=3601):
    t = np.linspace(0.0, t_end, npts)
    dose = single_dose(p)
    lag = timelag(t, p, dose)
    curves, dist = {}, {}
    for n in N_LIST:
        q = make_params(p, n=n)              # k = n / MTT changes with n
        ac = analytical("Mt", t, q, dose)
        curves[n] = ac
        dist[n] = float(np.abs(ac - lag).max())
    return t, curves, lag, dist


def rk2_check_large_n(p, n=100, h=0.01, t_end=36.0):
    """Check that RK2 is still fine for the stiffest case (k = 33.3 1/h)."""
    q = make_params(p, n=n)
    dose = single_dose(q)
    t, _, ac = simulate("Mt", t_end, h, q, dose, method="rk2")
    return float(np.abs(ac - analytical("Mt", t, q, dose)).max())


def plot_n_study(p, fname="m3_transit_n_convergence.png"):
    t, curves, lag, dist = n_study(p)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(N_LIST)))
    for c, n in zip(cmap, N_LIST):
        axes[0].plot(t, curves[n], color=c, lw=1.6, label=f"n = {n}")
    axes[0].plot(t, analytical("M2", t, p, single_dose(p)), "k:", lw=1.2,
                 label="M2 (no delay)")
    axes[0].plot(t, lag, "r--", lw=2, label=f"time lag, tau = MTT = {p['MTT']:.0f} h")
    axes[0].set_xlabel("t (h)")
    axes[0].set_ylabel("$a_c$ (mg)")
    axes[0].set_title(f"Single dose, fixed MTT = {p['MTT']:.0f} h (k = n/MTT)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    ns = np.array(N_LIST)
    d = np.array([dist[n] for n in N_LIST])
    axes[1].loglog(ns, d, "o-", lw=2)
    slope = np.polyfit(np.log(ns[2:]), np.log(d[2:]), 1)[0]
    axes[1].set_xlabel("number of transit compartments n")
    axes[1].set_ylabel("max |Mt - time lag| (mg)")
    axes[1].set_title(f"Distance to the time-lag model (slope = {slope:.2f})")
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return dist, slope


# ---------------------------------------------------------------------------
# 2) steady-state fluctuation: time lag vs transit
# ---------------------------------------------------------------------------
def fluctuation_study(p, n_list=N_LIST, T_list=np.arange(4.0, 24.1, 1.0)):
    t_inf = np.linspace(0.0, p["T"], 2001)
    prof = {n: steady_state("Mt", t_inf, make_params(p, n=n)) for n in n_list}
    lag = timelag_steady(t_inf, p)

    fl_T = {"lag": [], 1: [], 3: [], 10: []}
    for T in T_list:
        q = make_params(p, T=T)
        tt = np.linspace(0.0, T, 1201)
        fl_T["lag"].append(fluctuation(timelag_steady(tt, q)))
        for n in (1, 3, 10):
            fl_T[n].append(fluctuation(steady_state("Mt", tt, make_params(q, n=n))))
    return t_inf, prof, lag, T_list, fl_T


def plot_fluctuation(p, fname="m3_timelag_vs_transit_fluctuation.png"):
    t_inf, prof, lag, T_list, fl_T = fluctuation_study(p)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(N_LIST)))
    for c, n in zip(cmap, N_LIST):
        axes[0].plot(t_inf, prof[n], color=c, lw=1.5, label=f"Mt, n = {n}")
    axes[0].plot(t_inf, lag, "r--", lw=2, label="time lag")
    axes[0].axhline(p["Dme"], color="k", ls=":", lw=1)
    axes[0].set_xlabel("time since last dose (h)")
    axes[0].set_ylabel("steady-state $a_c$ (mg)")
    axes[0].set_title(f"Steady state over one interval (T = {p['T']:.0f} h)")
    axes[0].legend(fontsize=8)

    fl_n = [fluctuation(prof[n]) for n in N_LIST]
    axes[1].semilogx(N_LIST, fl_n, "o-", lw=2, label="transit Mt")
    axes[1].axhline(fluctuation(lag), color="r", ls="--", label="time lag (= M2)")
    axes[1].set_xlabel("n")
    axes[1].set_ylabel("peak - trough (mg)")
    axes[1].set_title("Steady-state fluctuation vs n (fixed MTT)")
    axes[1].legend()

    axes[2].plot(T_list, fl_T["lag"], "r--", lw=2, label="time lag")
    for n, st in ((1, "-"), (3, "-"), (10, "-")):
        axes[2].plot(T_list, fl_T[n], st, lw=1.6, label=f"Mt, n = {n}")
    axes[2].set_xlabel("dosing interval T (h)")
    axes[2].set_ylabel("peak - trough (mg)")
    axes[2].set_title(f"Fluctuation vs T ($D_0$ = {p['D0']:.0f} mg)")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return dict(zip(N_LIST, fl_n)), fluctuation(lag)


# ---------------------------------------------------------------------------
# 3) fixed MTT vs fixed k
# ---------------------------------------------------------------------------
def plot_fixed_k_vs_mtt(p, fname="m3_fixed_mtt_vs_fixed_k.png"):
    t = np.linspace(0.0, 48.0, 4801)
    dose = single_dose(p)
    k0 = get_k(make_params(p, n=10))          # 10/3 1/h
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    rows = []
    for n in (1, 3, 10, 20, 40):
        a = analytical("Mt", t, make_params(p, n=n), dose)               # k = n/MTT
        b = analytical("Mt", t, make_params(p, n=n, k=k0), dose)         # MTT = n/k0
        axes[0].plot(t, a, lw=1.6, label=f"n = {n}, k = {n / p['MTT']:.2f}")
        axes[1].plot(t, b, lw=1.6, label=f"n = {n}, MTT = {n / k0:.1f} h")
        rows.append((n, t[np.argmax(a)], a.max(), t[np.argmax(b)], b.max()))
    axes[0].set_title(f"Fixed MTT = {p['MTT']:.0f} h  (k = n / MTT)")
    axes[1].set_title(f"Fixed k = {k0:.2f} 1/h  (MTT = n / k)")
    for ax in axes:
        ax.set_xlabel("t (h)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$a_c$ (mg)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# 4) effect of ka and ke
# ---------------------------------------------------------------------------
def plot_ka_ke(p, M=8, h=0.01, fname="m3_effect_ka_ke.png"):
    dose = equi_bolus(p, M)
    t_end = M * p["T"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    rows = {"ka": [], "ke": []}
    for f in (0.25, 0.5, 1.0, 2.0, 4.0):
        q = make_params(p, ka=p["ka"] * f)
        t, _, ac = simulate("Mt", t_end, h, q, dose)
        axes[0].plot(t, ac, lw=1.4, label=f"ka = {q['ka']:.3g}")
        rows["ka"].append((q["ka"], ac.max(), ac[-int(p['T'] / h):].min()))
    for f in (0.5, 0.75, 1.0, 1.5, 2.0):
        q = make_params(p, ke=p["ke"] * f)
        t, _, ac = simulate("Mt", t_end, h, q, dose)
        axes[1].plot(t, ac, lw=1.4, label=f"ke = {q['ke']:.3g}")
        rows["ke"].append((q["ke"], ac.max(), ac[-int(p['T'] / h):].min()))
    axes[0].set_title("Effect of the absorption rate ka (Mt, n = 10)")
    axes[1].set_title("Effect of the elimination rate ke (Mt, n = 10)")
    for ax in axes:
        ax.axhline(p["Dme"], color="k", ls="--", lw=1)
        ax.axhline(p["DMS"], color="r", ls="--", lw=1)
        ax.set_xlabel("t (h)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$a_c$ (mg)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# 5) optional: parameter fitting and flip-flop at n = 1
# ---------------------------------------------------------------------------
def _model_n1(theta, t, base):
    k, ka, ke = np.exp(theta)
    q = make_params(base, n=1, k=k, ka=ka, ke=ke)
    return analytical("Mt", t, q, single_dose(q))


def fit_flip_flop(p, true=(1.5, 0.4, 0.0692), noise=0.02, seed=1):
    """
    Pseudo-data from Mt with n = 1 (k, ka, ke = true) plus 2 % noise.
    Two fits that start from different points end at (k, ka) and (ka, k)
    with the same cost: for n = 1 the response is symmetric in k and ka,
    so the data cannot tell which rate is which.
    """
    rng = np.random.default_rng(seed)
    t = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36])
    clean = _model_n1(np.log(true), t, p)
    data = clean * (1 + noise * rng.standard_normal(t.size))

    starts = {"start A (k > ka)": (3.0, 0.2, 0.1), "start B (k < ka)": (0.2, 3.0, 0.1)}
    fits = {}
    for name, s in starts.items():
        r = least_squares(lambda th: _model_n1(th, t, p) - data, np.log(s))
        k, ka, ke = np.exp(r.x)
        fits[name] = dict(k=k, ka=ka, ke=ke, cost=2 * r.cost)
    return t, data, fits


def plot_flip_flop(p, fname="m3_fit_flip_flop.png"):
    t, data, fits = fit_flip_flop(p)
    tt = np.linspace(0, 36, 721)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(t, data, "ko", label="pseudo-data")
    for (name, f), st in zip(fits.items(), ("b-", "r--")):
        y = _model_n1(np.log([f["k"], f["ka"], f["ke"]]), tt, p)
        axes[0].plot(tt, y, st, lw=2,
                     label=f"{name}: k={f['k']:.2f}, ka={f['ka']:.2f}, SSE={f['cost']:.1f}")
    axes[0].set_xlabel("t (h)")
    axes[0].set_ylabel("$a_c$ (mg)")
    axes[0].set_title("Least-squares fits of Mt with n = 1")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # SSE surface over (k, ka) with ke fixed at its fitted value
    ke = list(fits.values())[0]["ke"]
    g = np.linspace(0.1, 2.5, 90)
    S = np.zeros((g.size, g.size))
    for i, ka in enumerate(g):
        for j, k in enumerate(g):
            if abs(ka - ke) < 1e-6:
                ka += 1e-4
            S[i, j] = np.sum((_model_n1(np.log([k, ka, ke]), t, p) - data) ** 2)
    cs = axes[1].contourf(g, g, np.log10(S), 30, cmap="viridis")
    fig.colorbar(cs, ax=axes[1], label="log10 SSE")
    for f, m in zip(fits.values(), ("bo", "r^")):
        axes[1].plot(f["k"], f["ka"], m, ms=10, mec="w")
    axes[1].plot(g, g, "w:", lw=1)
    axes[1].set_xlabel("k (1/h)")
    axes[1].set_ylabel("ka (1/h)")
    axes[1].set_title("Two equal minima, mirror images about k = ka")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=150)
    plt.close(fig)
    return fits


# ---------------------------------------------------------------------------
def main():
    p = make_params(GENERIC, n=10)

    dist, slope = plot_n_study(p)
    print("\n1) Fixed MTT = 3 h: max |Mt - time lag| (mg), single dose")
    for n, d in dist.items():
        print(f"   n = {n:>3}: {d:8.2f}")
    print(f"   log-log slope for n >= 10: {slope:.2f}  (distance ~ n^{slope:.2f})")
    print(f"   RK2 check, n = 100 (k = 33.3, h = 0.01): max error "
          f"{rk2_check_large_n(p):.2e} mg")

    fl, fl_lag = plot_fluctuation(p)
    print("\n2) Steady-state fluctuation (peak - trough), T = 12 h")
    for n, v in fl.items():
        print(f"   Mt n = {n:>3}: {v:7.1f} mg")
    print(f"   time lag   : {fl_lag:7.1f} mg")

    rows = plot_fixed_k_vs_mtt(p)
    print("\n3) Fixed MTT vs fixed k (single dose)")
    print(f"   {'n':>3} | fixed MTT: tmax, Cmax | fixed k: tmax, Cmax")
    for n, ta, ca, tb, cb in rows:
        print(f"   {n:>3} | {ta:6.2f} h {ca:7.1f} mg | {tb:6.2f} h {cb:7.1f} mg")

    r = plot_ka_ke(p)
    print("\n4) Effect of ka and ke (Mt, 8 doses): max level, last trough")
    for name in ("ka", "ke"):
        for v, mx, tr in r[name]:
            print(f"   {name} = {v:7.4f}: max {mx:7.1f} mg, trough {tr:7.1f} mg")

    fits = plot_flip_flop(p)
    print("\n5) Flip-flop fit, true (k, ka, ke) = (1.5, 0.4, 0.0692)")
    for name, f in fits.items():
        print(f"   {name}: k = {f['k']:.3f}, ka = {f['ka']:.3f}, "
              f"ke = {f['ke']:.4f}, SSE = {f['cost']:.2f}")
    print(f"\nFigures saved in: {RESULTS}")


if __name__ == "__main__":
    main()
