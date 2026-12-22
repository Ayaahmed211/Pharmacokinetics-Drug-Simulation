"""
app.py  (all members)
Local web app for the whole project. Every number comes from the same modules
that main.py uses; this file only collects inputs, calls them and draws.

  python app.py                 start and open the browser
  python app.py --port 8080     use another port
  python app.py --no-browser    do not open the browser

Needs only the packages in requirements.txt. Stop it with Ctrl+C.
"""

import argparse
import base64
import io
import json
import math
import os
import threading
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import edrr
import monte_carlo
import sensitivity
import transit_analysis as ta
import validation
from analytical import analytical, steady_state_extrema
from dosing import equi_bolus, single_dose
from params import GENERIC, GLIBEN, get_k, make_params
from solvers import simulate

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("M1", "M2", "Mt")
NAMES = {"M1": "M1, IV", "M2": "M2, oral", "Mt": "Mt, oral + transit"}
COLORS = {"M1": "tab:blue", "M2": "tab:orange", "Mt": "tab:green"}
MAX_STEPS = 150_000
LOCK = threading.Lock()          # one calculation at a time


class InputError(ValueError):
    """A problem with the inputs, shown to the user as it is."""


# ---------------------------------------------------------------------------
# Inputs: name, label, default, min, max, step
# ---------------------------------------------------------------------------
PARAMS = [
    ("D0", "Dose D0 (mg)", GENERIC["D0"], 10, 3000, 10),
    ("T", "Time between doses T (h)", GENERIC["T"], 1, 48, 0.5),
    ("M", "Number of doses", 8, 1, 30, 1),
    ("n", "Transit compartments n", GENERIC["n"], 1, 100, 1),
    ("MTT", "Mean transit time MTT (h)", GENERIC["MTT"], 0.5, 12, 0.1),
    ("ka", "Absorption rate ka (1/h)", GENERIC["ka"], 0.05, 5, 0.01),
    ("ke", "Elimination rate ke (1/h)", GENERIC["ke"], 0.01, 1, 0.0001),
    ("F", "Fraction absorbed F", GENERIC["F"], 0.05, 1, 0.01),
    ("Dme", "Minimum effective level (mg)", GENERIC["Dme"], 1, 3000, 10),
    ("DMS", "Maximum safe level (mg)", GENERIC["DMS"], 1, 5000, 10),
]


def choice(name, label, default, values):
    return dict(name=name, label=label, default=default, choices=[list(v) for v in values])


def number(name, label, default, lo, hi, step):
    return dict(name=name, label=label, default=default, min=lo, max=hi, step=step)


MODEL_CHOICE = choice("model", "Model", "Mt", [(m, NAMES[m]) for m in MODELS])
STEP_CHOICE = choice("h", "Step size h (h)", "0.01",
                     [(v, v) for v in ("0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5")])


def check_number(value, label, lo, hi, whole=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{label}: enter a number.")
    if not math.isfinite(v) or not lo <= v <= hi:
        raise InputError(f"{label}: must be between {lo:g} and {hi:g}.")
    if whole:
        if v != int(v):
            raise InputError(f"{label}: must be a whole number.")
        return int(v)
    return v


def read_params(raw):
    p = {}
    for name, label, default, lo, hi, _ in PARAMS:
        p[name] = check_number(raw.get(name, default), label, lo, hi, name in ("M", "n"))
    if p["Dme"] >= p["DMS"]:
        raise InputError("The minimum effective level must be below the maximum safe level.")
    if abs(p["ka"] - p["ke"]) < 1e-6:
        raise InputError("ka and ke must be different: the exact formulas divide by ka - ke.")
    M = p.pop("M")
    return p, M


def read_options(study, raw):
    out = {}
    for o in study["options"]:
        v = raw.get(o["name"], o["default"])
        if "choices" in o:
            if str(v) not in [c[0] for c in o["choices"]]:
                raise InputError(f"{o['label']}: unknown choice.")
            out[o["name"]] = str(v)
        else:
            out[o["name"]] = check_number(v, o["label"], o["min"], o["max"], o["step"] == 1)
    return out


def check_step(T, t_end, h):
    if abs(round(T / h) * h - T) > 1e-9:
        raise InputError(f"T / h must be a whole number: T = {T:g} h does not fit h = {h:g} h.")
    if t_end / h > MAX_STEPS:
        raise InputError("Too many time steps. Use a larger h or fewer doses.")


def longest_T(p):
    """Longest interval for which the steady-state recurrence (Eq. 3.21) stays
    below the largest float: (k T)^(n-1) < 1e300."""
    return 10 ** (300 / max(p["n"] - 1, 1)) / get_k(p)


def check_steady(p):
    if p["T"] > longest_T(p):
        raise InputError(f"n = {p['n']} with MTT = {p['MTT']:g} h is too large for T = {p['T']:g} h: the "
                         "steady-state formula overflows. Use a smaller n or T, or a longer MTT.")


def T_axis(p, model, end, points):
    """Dosing intervals for the maps (fewer points when n is large, to stay fast)."""
    if model == "Mt":
        end = min(end, longest_T(p))
        points = points if p["n"] <= 30 else points // 3
    return np.linspace(1.0, end, points)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def panels(cols=1, **kw):
    fig = Figure(figsize=(11, 5.2), layout="constrained")
    return fig, np.atleast_1d(fig.subplots(1, cols, **kw))


def label(ax, x, y, title=None):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)


def window(ax, p):
    ax.axhspan(p["Dme"], p["DMS"], color="tab:green", alpha=0.07, zorder=0)
    ax.axhline(p["Dme"], color="k", ls="--", lw=1, label="minimum effective")
    ax.axhline(p["DMS"], color="r", ls="--", lw=1, label="maximum safe")


def mg(v):
    return f"{v:.1f}"


def result(fig, columns, rows, note, **extra):
    return dict(fig=fig, columns=columns, rows=rows, note=note, **extra)


# ---------------------------------------------------------------------------
# Member 1
# ---------------------------------------------------------------------------
def run_simulation(p, M, o):
    h, t_end = float(o["h"]), M * p["T"]
    check_step(p["T"], t_end, h)
    check_steady(p)
    dose = equi_bolus(p, M, DL=o["DL"] or None)
    models = MODELS if o["models"] == "all" else (o["models"],)
    fig, (ax,) = panels()
    rows = []
    for m in models:
        t, _, ac = simulate(m, t_end, h, p, dose, method=o["method"])
        c, lo, hi = edrr.classify_regimen(m, p, p["T"], p["D0"])
        ax.plot(t, ac, color=COLORS[m], lw=1.8, label=NAMES[m])
        i = int(np.argmax(ac))
        rows.append([NAMES[m], mg(ac[i]), f"{t[i]:.2f}", mg(lo), mg(hi), edrr.CLASS_NAMES[c]])
    window(ax, p)
    label(ax, "time (h)", "drug level in the blood (mg)")
    ax.legend(fontsize=9)
    return result(fig, ["Model", "Highest level (mg)", "at time (h)", "Steady-state trough (mg)",
                        "Steady-state peak (mg)", "Verdict at steady state"], rows,
                  "The verdict uses the exact steady state, after many equal doses. "
                  "The first intervals can still be below the minimum effective level.")


def run_stability(p, M, o):
    q, h, doses = GLIBEN, float(o["h"]), 4
    t_end, dose = doses * q["T"], equi_bolus(q, doses)
    k = get_k(q)
    tt = np.linspace(0, t_end, 1201)
    exact = analytical("Mt", tt, q, dose)
    fig, axes = panels(2, sharey=True)
    rows = []
    for ax, (method, name) in zip(axes, (("euler", "Euler"), ("rk2", "RK2"))):
        t, _, ac = simulate("Mt", t_end, h, q, dose, method=method)
        err = np.abs(ac - analytical("Mt", t, q, dose)).max()
        rel = err / exact.max()
        verdict = "blows up" if rel > 1000 else "wrong" if rel > 0.25 else "close to exact"
        ax.plot(tt, exact, "k", lw=2, label="exact")
        ax.plot(t, ac, "r.-", lw=1, label=f"{name}, h = {h:g}")
        ax.set_ylim(-0.5 * exact.max(), 2.5 * exact.max())
        label(ax, "time (h)", "drug level in the blood (mg)", name)
        ax.legend(fontsize=9)
        rows.append([name, f"{h * k:.2f}", f"{np.abs(ac).max():.3g}", f"{exact.max():.3g}", verdict])
    return result(fig, ["Method", "h x k", "Largest value (mg)", "Exact peak (mg)", "Verdict"], rows,
                  f"Uses the glibenclamide set (k = {k:g} 1/h). The project rule is h x k below about 0.7. "
                  "The graph is cut at 2.5 times the exact peak.")


# ---------------------------------------------------------------------------
# Member 2
# ---------------------------------------------------------------------------
def run_exact(p, M, o):
    h, m, t_end = float(o["h"]), o["model"], M * p["T"]
    check_step(p["T"], t_end, h)
    dose = equi_bolus(p, M)
    t, _, eu = simulate(m, t_end, h, p, dose, method="euler")
    _, _, rk = simulate(m, t_end, h, p, dose, method="rk2")
    ex = analytical(m, t, p, dose)
    fig, (a, b) = panels(2)
    a.plot(t, ex, "k", lw=3, alpha=0.35, label="exact formula")
    a.plot(t, eu, "b:", lw=1.6, label="Euler")
    a.plot(t, rk, "r--", lw=1.3, label="RK2")
    a.set_ylim(0, 1.3 * ex.max())
    label(a, "time (h)", "drug level in the blood (mg)", NAMES[m])
    a.legend(fontsize=9)
    rows = []
    for y, c, name in ((eu, "b", "Euler"), (rk, "r", "RK2")):
        b.semilogy(t, validation.abs_error(y, ex) + 1e-16, color=c, lw=1, label=name)
        rows.append([name, f"{validation.max_error(y, ex):.3g}", f"{validation.rmse(y, ex):.3g}"])
    label(b, "time (h)", "|numerical - exact| (mg)", "Error over time")
    b.legend(fontsize=9)
    return result(fig, ["Method", "Largest error (mg)", "RMSE (mg)"], rows,
                  "The exact formulas are the ones from Hof and Bridge (2021).")


def run_convergence(p, M, o):
    T, doses = p["T"], 4
    first = max(60, math.ceil(T / 0.2 - 1e-9), math.ceil(T * get_k(p) / 0.7 - 1e-9))
    hs, err = validation.convergence_study(p, M=doses, hs=[T / first / 2 ** i for i in range(6)])
    fig, axes = panels(3, sharey=True)
    rows = []
    for ax, m in zip(axes, MODELS):
        row = [NAMES[m]]
        for method, st, name in (("euler", "bo-", "Euler"), ("rk2", "rs-", "RK2")):
            s = validation.fit_order(hs, err[m][method])
            ax.loglog(hs, err[m][method], st, label=f"{name}, slope {s:.2f}")
            row += [f"{s:.2f}", f"{err[m][method][-1]:.2g}"]
        label(ax, "step size h (h)", "largest error (mg)" if m == "M1" else "", NAMES[m])
        ax.legend(fontsize=9)
        rows.append(row)
    return result(fig, ["Model", "Euler slope", "Euler error, smallest h (mg)", "RK2 slope",
                        "RK2 error, smallest h (mg)"], rows,
                  f"Four doses, h from {hs[0]:.3g} to {hs[-1]:.3g} h. "
                  "Slope 1: half the step gives half the error. Slope 2: half the step gives a quarter.")


# ---------------------------------------------------------------------------
# Member 3
# ---------------------------------------------------------------------------
def run_refinement(p, M, o):
    check_steady(p)
    fig, (a, b) = panels(2)
    one = max(48.0, 2 * p["T"])
    t1, t2 = np.linspace(0, one, 4801), np.linspace(0, M * p["T"], 6001)
    rows = []
    for m in MODELS:
        y = analytical(m, t1, p, single_dose(p))
        a.plot(t1, y, color=COLORS[m], lw=2, label=NAMES[m])
        b.plot(t2, analytical(m, t2, p, equi_bolus(p, M)), color=COLORS[m], lw=1.5)
        lo, hi = steady_state_extrema(m, p)
        i = int(np.argmax(y))
        rows.append([NAMES[m], mg(y[i]), f"{t1[i]:.2f}", mg(lo), mg(hi), mg(hi - lo)])
    window(a, p)
    window(b, p)
    label(a, "time (h)", "drug level in the blood (mg)", "One dose")
    label(b, "time (h)", "", f"{M} doses, every {p['T']:g} h")
    a.legend(fontsize=9)
    return result(fig, ["Model", "One-dose peak (mg)", "at time (h)", "Steady-state trough (mg)",
                        "Steady-state peak (mg)", "Fluctuation (mg)"], rows,
                  "Fluctuation is the steady-state peak minus the trough.")


def run_compartments(p, M, o):
    t, curves, lag, dist = ta.n_study(p, t_end=max(36.0, 6 * p["MTT"]))
    ns = sorted(set(ta.N_LIST) | {p["n"]})
    if p["n"] not in curves:
        curves[p["n"]] = analytical("Mt", t, p, single_dose(p))
        dist[p["n"]] = float(np.abs(curves[p["n"]] - lag).max())
    fig, (a, b) = panels(2)
    from matplotlib import colormaps
    cm = colormaps["viridis"]
    for i, n in enumerate(ns):
        mine = n == p["n"]
        a.plot(t, curves[n], color=cm(0.9 * i / (len(ns) - 1)), lw=3 if mine else 1.4,
               label=f"n = {n}" + (" (yours)" if mine else ""))
    a.plot(t, lag, "r--", lw=2, label=f"time lag, {p['MTT']:g} h")
    label(a, "time (h)", "drug level in the blood (mg)", "One dose, same mean transit time")
    a.legend(fontsize=8)
    b.loglog(ns, [dist[n] for n in ns], "o-", lw=2)
    b.plot(p["n"], dist[p["n"]], "o", ms=12, mfc="none", mec="tab:red", mew=2)
    label(b, "number of compartments n", "largest gap to the time lag (mg)", "Gap to the time-lag model")
    rows = [[str(n), f"{n / p['MTT']:.2f}", mg(curves[n].max()), f"{t[np.argmax(curves[n])]:.2f}",
             mg(dist[n])] for n in ns]
    return result(fig, ["n", "k = n / MTT (1/h)", "Peak (mg)", "at time (h)", "Gap to time lag (mg)"], rows,
                  f"MTT stays at {p['MTT']:g} h while n changes. From n = {ns[0]} to n = {ns[-1]} "
                  f"the gap goes from {dist[ns[0]]:.0f} to {dist[ns[-1]]:.0f} mg.")


def run_timelag(p, M, o):
    check_steady(p)
    ns = [n for n in sorted(set(ta.N_LIST) | {p["n"]}) if p["T"] <= longest_T(make_params(p, n=n))]
    t, prof, lag, Ts, fl_T = ta.fluctuation_study(p, n_list=ns)
    fig, (a, b) = panels(2)
    fl = {n: ta.fluctuation(y) for n, y in prof.items()}
    fl_lag = ta.fluctuation(lag)
    for n in sorted({1, 10, p["n"]}):
        a.plot(t, prof[n], lw=1.8, label=f"transit, n = {n}")
    a.plot(t, lag, "r--", lw=2, label="time lag")
    label(a, "time since the last dose (h)", "drug level in the blood (mg)",
          f"Steady state, one dose every {p['T']:g} h")
    a.legend(fontsize=9)
    for n in (1, 3, 10):
        b.plot(Ts, fl_T[n], lw=1.6, label=f"transit, n = {n}")
    b.plot(Ts, fl_T["lag"], "r--", lw=2, label="time lag")
    label(b, "time between doses T (h)", "fluctuation, peak - trough (mg)", "Same dose, other intervals")
    b.legend(fontsize=9)
    rows = [["time lag", mg(lag.min()), mg(lag.max()), mg(fl_lag)]]
    rows += [[f"transit, n = {n}", mg(y.min()), mg(y.max()), mg(fl[n])] for n, y in prof.items()]
    lower = (all(v < fl_lag for v in fl.values())
             and all(x < y for n in (1, 3, 10) for x, y in zip(fl_T[n], fl_T["lag"])))
    return result(fig, ["Model", "Trough (mg)", "Peak (mg)", "Fluctuation (mg)"], rows,
                  "With these values the transit model fluctuates less than the time lag in every case tested: "
                  "a lag only delays the dose, the transit chain also spreads it." if lower else
                  "With these values the transit model does not fluctuate less in every case tested.")


def run_fit(p, M, o):
    q = make_params(p, n=1)
    if len({round(v, 6) for v in (o["k_true"], o["ka_true"], p["ke"])}) < 3:
        raise InputError("True k, true ka and ke must be three different values.")
    t, data, fits = ta.fit_flip_flop(q, true=(o["k_true"], o["ka_true"], p["ke"]), noise=o["noise"] / 100)
    fig, (a, b) = panels(2)
    tt = np.linspace(0, 36, 721)
    a.plot(t, data, "ko", label="test data")
    rows = []
    for (name, f), st, tag in zip(fits.items(), ("b-", "r--"), ("Fit A", "Fit B")):
        a.plot(tt, ta._model_n1(np.log([f["k"], f["ka"], f["ke"]]), tt, q), st, lw=2, label=tag)
        rows.append([tag, f"{f['k']:.3f}", f"{f['ka']:.3f}", f"{f['ke']:.4f}", f"{f['cost']:.2f}"])
    label(a, "time (h)", "drug level in the blood (mg)", "Two fits to the same data")
    a.legend(fontsize=9)
    ke = fits[next(iter(fits))]["ke"]
    top = 1.6 * max(max(f["k"], f["ka"]) for f in fits.values())
    g = np.linspace(top / 45, top, 45)
    S = np.array([[np.sum((ta._model_n1(np.log([k, ka + (1e-4 if abs(ka - ke) < 1e-6 else 0), ke]), t, q)
                           - data) ** 2) for k in g] for ka in g])
    cs = b.contourf(g, g, np.log10(np.maximum(S, 1e-6)), 30, cmap="viridis")
    fig.colorbar(cs, ax=b, label="log10 of the error (SSE)")
    for f, st in zip(fits.values(), ("bo", "r^")):
        b.plot(f["k"], f["ka"], st, ms=11, mec="w")
    b.plot(g, g, "w:", lw=1)
    label(b, "k (1/h)", "ka (1/h)", "Error for every pair (k, ka)")
    A, B = fits.values()
    mirrored = abs(A["k"] - B["ka"]) < 0.01 * A["k"] and abs(A["ka"] - B["k"]) < 0.01 * A["ka"]
    return result(fig, ["", "k (1/h)", "ka (1/h)", "ke (1/h)", "Error (SSE)"], rows,
                  "The two fits are mirror images with the same error, so the blood data cannot tell k from ka. "
                  "This comes from the equation, not from the noise: set the noise to 0 and it stays."
                  if mirrored else "The two fits did not end at mirror images with these values.")


# ---------------------------------------------------------------------------
# Member 4
# ---------------------------------------------------------------------------
def close_time(T, lo, hi):
    """T where the acceptable dose range disappears (linear interpolation)."""
    w = hi - lo
    i = np.flatnonzero((w[:-1] >= 0) & (w[1:] < 0))
    if not len(i):
        return None
    i = i[-1]
    return T[i] + (T[i + 1] - T[i]) * w[i] / (w[i] - w[i + 1])


def run_regions(p, M, o):
    m = o["model"]
    check_steady(p)
    T = T_axis(p, m, max(40.0, 1.2 * p["T"]), 157)
    lo, hi = edrr.grid_bounds(m, p, T, npts=601)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise InputError("The formulas give no valid number for these values. Try less extreme ones.")
    ok = lo <= hi
    top = 1.25 * max(hi[ok].max() if ok.any() else 0, p["D0"])
    D = np.linspace(0, top, 300)
    C = edrr.classify_value(D[:, None] * (p["Dme"] / lo), D[:, None] * (p["DMS"] / hi), p)
    fig, (ax,) = panels()
    ax.pcolormesh(T, D, C, cmap=ListedColormap(edrr.CLASS_COLORS), vmin=-0.5, vmax=3.5, shading="nearest")
    ax.plot(T[ok], lo[ok], "k", lw=2)
    ax.plot(T[ok], hi[ok], "k", lw=2)
    ax.plot(p["T"], p["D0"], "w*", ms=20, mec="k", label="your regimen")
    ax.set_xlim(T[0], T[-1])
    ax.set_ylim(0, top)
    label(ax, "time between doses T (h)", "dose D0 (mg)", NAMES[m])
    ax.grid(False)
    handles = [Patch(color=c, label=s) for c, s in zip(edrr.CLASS_COLORS, edrr.CLASS_NAMES)]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    ax.legend(loc="upper left")
    rows = []
    for name in MODELS:
        c, a, b = edrr.classify_regimen(name, p, p["T"], p["D0"])
        d1, d2 = p["Dme"] * p["D0"] / a, p["DMS"] * p["D0"] / b
        rows.append([NAMES[name], mg(a), mg(b), edrr.CLASS_NAMES[c],
                     f"{d1:.0f} to {d2:.0f}" if d1 <= d2 else "none"])
    end = close_time(T, lo, hi)
    return result(fig, ["Model", "Trough (mg)", "Peak (mg)", "Your regimen", f"Good doses at T = {p['T']:g} h (mg)"],
                  rows, "Click the map to try another regimen. "
                  + (f"For {NAMES[m]}, no dose works when T is longer than {end:.1f} h." if end else ""),
                  click=ax)


def run_sensitivity(p, M, o):
    m = o["model"]
    check_steady(p)
    T = T_axis(p, m, 45.0, 133)
    base = make_params(p, F=1.0)
    done = {}

    def bounds(q):
        """Dose bounds on the T axis and at the user's T. Each drug is solved once."""
        key = (q["ka"], q["ke"])
        if key not in done:
            if abs(q["ka"] - q["ke"]) < 1e-6:
                raise InputError("One of the tested cases has ka equal to ke. Change ka or ke a little.")
            lo_hi = edrr.grid_bounds(m, q, T, npts=301)
            done[key] = (*lo_hi, *edrr.unit_extrema(m, q, p["T"]))
        return done[key]

    fig, axes = panels(3, sharey=True)
    rows, top = [], 0
    for ax, name in zip(axes, ("ke", "ka", "F")):
        for v, c in zip(sensitivity.CASES[name], ("tab:blue", "k", "tab:red")):
            if name == "F":                      # levels are linear in F: bounds scale by 1/F
                q, F, text = base, v, f"F = {v:.2f}"
            else:
                (q, text), F = sensitivity.case_params(base, name, v), p["F"]
            lo, hi, a, b = bounds(q)
            lo, hi, d1, d2 = lo / F, hi / F, p["Dme"] / a / F, p["DMS"] / b / F
            ok = lo <= hi
            if ok.any():
                top = max(top, hi[ok].max())
            ax.fill_between(T[ok], lo[ok], hi[ok], color=c, alpha=0.12)
            ax.plot(T[ok], lo[ok], color=c, lw=2, label=text)
            ax.plot(T[ok], hi[ok], color=c, lw=2)
            end = close_time(T, lo, hi)
            rows.append([text, f"{d1:.0f} to {d2:.0f}" if d1 <= d2 else "none",
                         f"{end:.1f}" if end else (f"over {T[-1]:.0f}" if ok.any() else "none")])
        label(ax, "time between doses T (h)", "dose D0 (mg)" if name == "ke" else "", f"Effect of {name}")
        ax.legend(fontsize=9, loc="upper left")
    axes[0].set_ylim(0, 1.1 * top if top else 1)
    return result(fig, ["Case", f"Good doses at T = {p['T']:g} h (mg)", "Longest T that works (h)"], rows,
                  "The area between the two lines of one colour is the acceptable region. "
                  "ke and ka are multiples of your values; F is tested at 0.6, 0.8 and 1.")


def run_patients(p, M, o):
    check_steady(p)
    most = int(2000 / max(1.0, p["n"] / 10) ** 1.4)
    if o["patients"] > most:
        raise InputError(f"This would take minutes with n = {p['n']}. Use {most} patients or fewer, or a smaller n.")
    mine = (p["T"], p["D0"])
    regs = [r for r in monte_carlo.REGIMENS if r != mine]
    pats, res = monte_carlo.run_mc(p, n_pat=o["patients"], cv=o["cv"] / 100, seed=42, regimens=[mine] + regs)
    if not all(np.isfinite(r["cmin"]).all() and np.isfinite(r["cmax"]).all() for r in res):
        raise InputError("The formulas give no valid number for some patients. Use a smaller n or variation.")
    fig, (a, b) = panels(2)
    x, w = np.arange(len(res)), 0.27
    for i, (key, c, name) in enumerate((("inside", "tab:green", "inside the window"),
                                        ("toxic", "tab:red", "too high"), ("sub", "tab:blue", "too low"))):
        a.bar(x + (i - 1) * w, [r[key] for r in res], w, color=c, label=name)
    a.set_xticks(x, [("yours\n" if i == 0 else "") + f"{r['T']:g} h\n{r['D0']:.0f} mg"
                     for i, r in enumerate(res)], fontsize=8)
    label(a, "", "% of virtual patients", f"Rates vary by {o['cv']:g} %")
    a.set_ylim(0, 118)
    a.legend(fontsize=8, ncols=3, loc="upper center")
    r = res[0]
    good = (r["cmax"] <= p["DMS"]) & (r["cmin"] >= p["Dme"])
    b.scatter(r["cmin"][good], r["cmax"][good], s=9, c="tab:green", label="inside")
    b.scatter(r["cmin"][~good], r["cmax"][~good], s=9, c="tab:red", label="outside")
    b.axvline(p["Dme"], color="k", ls="--", lw=1)
    b.axhline(p["DMS"], color="r", ls="--", lw=1)
    label(b, "steady-state trough (mg)", "steady-state peak (mg)", "Your regimen, one dot per patient")
    b.legend(fontsize=9)
    rows = [[f"{r['T']:g} h, {r['D0']:.0f} mg" + (" (yours)" if i == 0 else ""), f"{r['inside']:.1f}",
             f"{r['toxic']:.1f}", f"{r['sub']:.1f}"] for i, r in enumerate(res)]
    return result(fig, ["Regimen", "Inside (%)", "Too high (%)", "Too low (%)"], rows,
                  f"{o['patients']} virtual patients with different k, ka and ke, transit model. "
                  "A patient can be both too high and too low.")


# ---------------------------------------------------------------------------
# Study list (order = menu). uses: the shared inputs that change the result
# ---------------------------------------------------------------------------
ALL = [x[0] for x in PARAMS]


def study(sid, member, title, about, run, uses, options=()):
    return dict(id=sid, member=member, title=title, about=about, run=run, uses=uses, options=list(options))


def without(*names):
    return [x for x in ALL if x not in names]


M1, M2, M3, M4 = ("Member 1: models and solvers", "Member 2: exact solutions",
                  "Member 3: transit compartments", "Member 4: safe regimens")
STUDIES = [
    study("simulation", M1, "Simulation", "Drug level over time after repeated doses.", run_simulation, ALL,
          [choice("models", "Model", "all", [("all", "All three")] + [(m, NAMES[m]) for m in MODELS]),
           choice("method", "Solver", "rk2", [("rk2", "RK2"), ("euler", "Euler")]), STEP_CHOICE,
           number("DL", "Loading dose (mg), 0 = none", 0, 0, 5000, 10)]),
    study("stability", M1, "Stability", "What happens when the time step is too large.", run_stability, [],
          [choice("h", "Step size h (h)", "0.1", [(v, v) for v in ("0.01", "0.02", "0.05", "0.1", "0.2")])]),
    study("exact", M2, "Exact or numerical", "Euler and RK2 against the exact formula.", run_exact,
          without("Dme", "DMS"), [MODEL_CHOICE, STEP_CHOICE]),
    study("convergence", M2, "Convergence", "How fast the error falls when the step gets smaller.",
          run_convergence, without("Dme", "DMS", "M")),
    study("refinement", M3, "Levels of detail", "The same dose in the three models.", run_refinement, ALL),
    study("compartments", M3, "Number of compartments", "More compartments bring the curve closer to a pure delay.",
          run_compartments, ["D0", "n", "MTT", "ka", "ke", "F"]),
    study("timelag", M3, "Time lag or transit", "Two ways to model a delay, compared at steady state.",
          run_timelag, without("M", "Dme", "DMS")),
    study("fit", M3, "Fitting k and ka", "Can blood data tell the two rates apart?", run_fit, ["D0", "ke", "F"],
          [number("noise", "Noise (%)", 2, 0, 20, 0.5), number("k_true", "True k (1/h)", 1.5, 0.1, 5, 0.1),
           number("ka_true", "True ka (1/h)", 0.4, 0.1, 5, 0.1)]),
    study("regions", M4, "Safe dose map", "Which dose and interval keep the level inside the window.", run_regions,
          without("M"), [MODEL_CHOICE]),
    study("sensitivity", M4, "Sensitivity", "How the safe region moves when the drug changes.", run_sensitivity,
          without("M", "D0"), [choice("model", "Model", "Mt", [("M2", NAMES["M2"]), ("Mt", NAMES["Mt"])])]),
    study("patients", M4, "Virtual patients", "The same regimen in patients who are all a little different.",
          run_patients, without("M"),
          [number("patients", "Number of patients", 300, 50, 1000, 1), number("cv", "Variation, CV (%)", 20, 5, 60, 1)]),
]
BY_ID = {s["id"]: s for s in STUDIES}


def run_study(sid, params=None, options=None):
    """Run one study. Returns a JSON-ready dict (graph as base64 PNG)."""
    s = BY_ID.get(sid)
    if s is None:
        raise InputError("Unknown study.")
    p, M = read_params(params or {})
    o = read_options(s, options or {})
    with LOCK, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r = s["run"](p, M, o)
            if any(word in cell.lower().split() for row in r["rows"] for cell in row for word in ("nan", "inf")):
                raise InputError("The formulas give no valid number for these values. Try less extreme ones.")
            buf = io.BytesIO()
            r["fig"].savefig(buf, format="png", dpi=150)
        notes = sorted({str(w.message) for w in caught if "h*k" in str(w.message)})
    out = dict(image=base64.b64encode(buf.getvalue()).decode(), columns=r["columns"], rows=r["rows"],
               note=r["note"], warnings=notes)
    if "click" in r:
        ax = r["click"]
        out["click"] = dict(box=list(ax.get_position().extents), x=list(ax.get_xlim()), y=list(ax.get_ylim()))
    return out


def meta():
    return dict(
        params=[dict(name=a, label=b, default=c, min=d, max=e, step=f) for a, b, c, d, e, f in PARAMS],
        studies=[{k: v for k, v in s.items() if k != "run"} for s in STUDIES])


# ---------------------------------------------------------------------------
# Web server (only reachable from this computer)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            with open(os.path.join(HERE, "app.html"), "rb") as f:
                self.send(200, f.read(), "text/html")
        elif self.path == "/api/meta":
            self.send(200, meta())
        else:
            self.send(404, dict(error="Not found."))

    def do_POST(self):
        if self.path != "/api/run":
            return self.send(404, dict(error="Not found."))
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > 20_000:
                raise InputError("Request too large.")
            req = json.loads(self.rfile.read(size))
            self.send(200, run_study(req.get("study"), req.get("params"), req.get("options")))
        except OverflowError:
            self.send(400, dict(error="These values are too extreme for the formulas. Try a smaller n or T."))
        except (InputError, json.JSONDecodeError, AttributeError) as e:
            self.send(400, dict(error=str(e)))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:                      # keep the app alive, show the reason
            self.log_error("study failed: %r", e)
            self.send(500, dict(error=f"The calculation failed: {e}"))

    def log_message(self, fmt, *args):
        if "failed" in fmt:
            super().log_message(fmt, *args)


def main():
    a = argparse.ArgumentParser(description="Web app for the pharmacokinetics project")
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--no-browser", action="store_true")
    a = a.parse_args()
    for port in range(a.port, a.port + 20):         # next free port if this one is busy
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("No free port found. Try: python app.py --port 9000")
    url = f"http://localhost:{port}"
    print(f"Open {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
