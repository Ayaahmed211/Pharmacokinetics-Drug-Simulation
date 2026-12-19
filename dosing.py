"""
dosing.py
Builds the dosing schedule. A dose is an impulse: at time t_j we add
F*D0 to the first compartment (replaces the Dirac delta in the paper).

Schedule format:
  times   : numpy array of dose times (h)
  amounts : numpy array of effective doses F*dose (mg)
"""

import numpy as np


def single_dose(p):
    """One bolus at t = 0 (regimen B1)."""
    return np.array([0.0]), np.array([p["F"] * p["D0"]])


def equi_bolus(p, M, DL=None):
    """
    M equal doses D0 every T hours starting at t = 0 (regimen Beq).
    If DL is given, the first dose is a loading dose DL (regimen BeqL).
    """
    times = np.arange(M) * p["T"]
    amounts = np.full(M, p["F"] * p["D0"])
    if DL is not None:
        amounts[0] = p["F"] * DL
    return times, amounts


def dose_steps(times, amounts, h):
    """
    Convert dose times to step indices on a grid with step size h.
    Returns a dict {step_index: amount}.
    Doses at the same step are summed.
    """
    steps = {}
    for t, a in zip(times, amounts):
        idx = int(round(t / h))
        if abs(idx * h - t) > 1e-9:
            raise ValueError(
                f"Dose time {t} is not a multiple of h={h}. "
                "Choose h so that T/h is an integer."
            )
        steps[idx] = steps.get(idx, 0.0) + a
    return steps