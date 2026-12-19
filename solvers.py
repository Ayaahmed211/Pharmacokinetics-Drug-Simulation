"""
solvers.py
Fixed-step Euler and RK2 (Heun) solvers for  dx/dt = B x
with impulsive doses added to the first compartment.
"""

import warnings
import numpy as np
from models import build_system
from dosing import dose_steps
from params import get_k


def euler_step(B, x, h):
    """Explicit Euler: x_{n+1} = x_n + h f(x_n)."""
    return x + h * (B @ x)


def rk2_step(B, x, h):
    """RK2 (Heun): average of the slopes at both ends of the step."""
    k1 = B @ x
    k2 = B @ (x + h * k1)
    return x + 0.5 * h * (k1 + k2)


STEPPERS = {"euler": euler_step, "rk2": rk2_step}


def simulate(model, t_end, h, p, dosing, method="rk2"):
    """
    Solve the chosen model numerically.

    model  : 'M1', 'M2' or 'Mt'
    t_end  : final time (h)
    h      : fixed step size (h); T/h must be an integer
    p      : parameter dict
    dosing : (times, amounts) tuple from dosing.py
    method : 'euler' or 'rk2'

    Returns
      t  : time grid
      X  : all states, shape (len(t), number of compartments)
      ac : central compartment drug level, shape (len(t),)
    """
    # warn if the step is too large for the transit rate constant
    if model == "Mt" and h * get_k(p) > 0.7:
        warnings.warn(
            f"h*k = {h * get_k(p):.2f} > 0.7: solution may be inaccurate "
            "or unstable. Use a smaller h."
        )

    B, out_idx = build_system(model, p)
    step = STEPPERS[method]

    n_steps = int(round(t_end / h))
    t = np.arange(n_steps + 1) * h
    X = np.zeros((n_steps + 1, B.shape[0]))

    doses = dose_steps(dosing[0], dosing[1], h)
    x = np.zeros(B.shape[0])

    for i in range(n_steps + 1):
        if i in doses:
            x[0] += doses[i]          # impulse: jump in first compartment
        X[i] = x                      # store value right after the dose
        if i < n_steps:
            x = step(B, x, h)

    return t, X, X[:, out_idx]