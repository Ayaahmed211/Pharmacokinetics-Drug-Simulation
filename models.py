"""
models.py
Builds the system matrix B for  dx/dt = B x  (+ dose impulses added elsewhere).

State vectors:
  M1 : x = [ac]
  M2 : x = [ab, ac]
  Mt : x = [a1, ..., an, ab, ac]

The dose always enters x[0] (first compartment), amount F*D0.
"""

import numpy as np
from params import get_k


def build_system(model, p):
    """
    Return (B, out_idx)
      B       : system matrix (numpy array)
      out_idx : index of the central compartment ac inside x
    """
    ke = p["ke"]

    if model == "M1":
        B = np.array([[-ke]])
        return B, 0

    if model == "M2":
        ka = p["ka"]
        B = np.array([[-ka, 0.0],
                      [ ka, -ke]])
        return B, 1

    if model == "Mt":
        ka = p["ka"]
        k = get_k(p)
        n = p["n"]
        N = n + 2                      # n transit + absorption + central
        B = np.zeros((N, N))

        for i in range(n):             # transit compartments a1..an
            B[i, i] = -k               # loss from compartment i
            B[i + 1, i] = k            # gain in the next compartment

        B[n, n] = -ka                  # absorption compartment ab
        B[n + 1, n] = ka               # gain in central compartment ac
        B[n + 1, n + 1] = -ke          # elimination from ac
        return B, n + 1

    raise ValueError("model must be 'M1', 'M2' or 'Mt'")