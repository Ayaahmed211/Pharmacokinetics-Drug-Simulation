import numpy as np
from params import GENERIC
from dosing import single_dose
from solvers import simulate

p = GENERIC
dose = single_dose(p)

def max_error(method, h):
    t, X, ac = simulate("M1", 48.0, h, p, dose, method)
    exact = p["F"] * p["D0"] * np.exp(-p["ke"] * t)
    return np.max(np.abs(ac - exact))

for method in ["euler", "rk2"]:
    print(method)
    prev = None
    for h in [0.4, 0.2, 0.1, 0.05]:
        e = max_error(method, h)
        ratio = "" if prev is None else f"  ratio = {prev / e:.2f}"
        print(f"  h = {h:<5} max error = {e:.3e}{ratio}")
        prev = e
        