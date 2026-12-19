"""
member1_experiments.py
Member 1 experiments:
  1) Multi-dose runs of M1, M2, Mt (RK2)
  2) Step-size study: accuracy and runtime of Euler vs RK2
  3) Stability limit for large transit rate constants
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

from params import GENERIC, GLIBEN, get_k
from dosing import single_dose, equi_bolus
from solvers import simulate

os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------
# Experiment 1: multi-dose time courses for the three models
# ---------------------------------------------------------------
def exp_multidose():
    p = GENERIC
    M = 6
    dose = equi_bolus(p, M)
    t_end = M * p["T"]

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
    titles = {"M1": "M1: IV bolus (one-compartment)",
              "M2": "M2: oral (absorption + central)",
              "Mt": f"Mt: oral with n={p['n']} transit compartments"}

    for ax, model in zip(axes, ["M1", "M2", "Mt"]):
        t, X, ac = simulate(model, t_end, 0.01, p, dose, "rk2")
        ax.plot(t, ac, lw=1.5)
        ax.axhline(p["Dme"], color="k", ls=":", label="Dme")
        ax.axhline(p["DMS"], color="r", ls="--", label="DMS")
        ax.set_ylabel("ac(t) (mg)")
        ax.set_title(titles[model])
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("time (h)")
    plt.tight_layout()
    plt.savefig("results/m1_multidose_models.png", dpi=200)
    plt.close()
    print("Saved results/m1_multidose_models.png")


# ---------------------------------------------------------------
# Experiment 2: step-size study (reference = RK2 with tiny h)
# ---------------------------------------------------------------
def exp_step_size():
    p = GENERIC
    M = 6
    dose = equi_bolus(p, M)
    t_end = M * p["T"]
    h_ref = 0.001
    hs = [0.4, 0.2, 0.1, 0.05, 0.01]

    results = {}
    for model in ["M1", "M2", "Mt"]:
        _, _, ac_ref = simulate(model, t_end, h_ref, p, dose, "rk2")
        print(f"\nModel {model}")
        print(f"{'method':<7}{'h':>7}{'max error (mg)':>18}{'time (s)':>11}")
        for method in ["euler", "rk2"]:
            errs = []
            for h in hs:
                t0 = time.perf_counter()
                _, _, ac = simulate(model, t_end, h, p, dose, method)
                dt = time.perf_counter() - t0
                step = int(round(h / h_ref))
                err = np.max(np.abs(ac - ac_ref[::step]))
                errs.append(err)
                print(f"{method:<7}{h:>7}{err:>18.3e}{dt:>11.3f}")
            results[(model, method)] = errs

    # error vs h plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, model in zip(axes, ["M1", "M2", "Mt"]):
        ax.loglog(hs, results[(model, "euler")], "o-", label="Euler")
        ax.loglog(hs, results[(model, "rk2")], "s-", label="RK2")
        ax.set_title(model)
        ax.set_xlabel("step size h (h)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("max |error| in ac (mg)")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig("results/m1_step_size_study.png", dpi=200)
    plt.close()
    print("\nSaved results/m1_step_size_study.png")


# ---------------------------------------------------------------
# Experiment 3: stability limit (glibenclamide, large k)
# ---------------------------------------------------------------
def exp_stability():
    p = GLIBEN
    M = 4
    dose = equi_bolus(p, M)
    t_end = M * p["T"]
    k = get_k(p)
    print(f"\nStability test, k = {k} 1/h, 2/k = {2 / k:.3f} h")
    print(f"{'method':<7}{'h':>7}{'max ac (mg)':>16}")
    for method in ["euler", "rk2"]:
        for h in [0.2, 0.1, 0.05]:
            _, _, ac = simulate("Mt", t_end, h, p, dose, method)
            print(f"{method:<7}{h:>7}{np.max(np.abs(ac)):>16.3e}")


if __name__ == "__main__":
    exp_multidose()
    exp_step_size()
    exp_stability()