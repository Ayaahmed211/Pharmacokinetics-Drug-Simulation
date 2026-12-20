"""Quick checks for Member 4 (edrr.py, sensitivity.py, monte_carlo.py)."""

import numpy as np
from params import GENERIC, make_params
from edrr import (iv_bounds, iv_T_max, oral_bounds, grid_bounds, classify_regimen,
                  check_by_simulation)
from monte_carlo import sample_patients, run_mc

p = make_params(GENERIC, n=10)
T = np.linspace(2, 16, 15)

# 1) IV and oral closed forms agree with the grid method
lo, hi = iv_bounds(T, p)
glo, ghi = grid_bounds("M1", p, T, npts=4001)
assert np.allclose(lo, glo, rtol=1e-9) and np.allclose(hi, ghi, rtol=1e-9)
lo, hi = oral_bounds(T, p)
glo, ghi = grid_bounds("M2", p, T, npts=4001)
assert np.allclose(lo, glo, rtol=1e-6) and np.allclose(hi, ghi, rtol=1e-6)

# 2) the IV petal closes at ln(DMS/Dme)/ke
lo, hi = iv_bounds(iv_T_max(p), p)
assert abs(lo - hi) < 1e-9

# 3) classification of the four example regimens
assert classify_regimen("Mt", p, 12.0, 500.0)[0] == 0      # acceptable
assert classify_regimen("Mt", p, 12.0, 950.0)[0] == 1      # toxic
assert classify_regimen("Mt", p, 12.0, 300.0)[0] == 2      # sub-therapeutic
assert classify_regimen("Mt", p, 30.0, 1400.0)[0] == 3     # both

# 4) steady state used for the EDRR matches a long RK2 run
_, cmin, cmax = classify_regimen("Mt", p, 12.0, 500.0)
smin, smax = check_by_simulation(p, 12.0, 500.0)
assert abs(cmin - smin) < 0.5 and abs(cmax - smax) < 0.5

# 5) log-normal sampling: median at the nominal value, CV close to the target
pats = sample_patients(p, 20000, 0.25, seed=1)
assert abs(np.median(pats["ke"]) / p["ke"] - 1) < 0.02
cv = np.std(pats["ka"]) / np.mean(pats["ka"])
assert abs(cv - 0.25) < 0.02

# 6) Monte Carlo percentages add up and more variability means fewer patients inside
_, r20 = run_mc(p, n_pat=200, cv=0.20, seed=3, regimens=[(12.0, 500.0)])
_, r30 = run_mc(p, n_pat=200, cv=0.30, seed=3, regimens=[(12.0, 500.0)])
assert r30[0]["inside"] <= r20[0]["inside"]
assert r20[0]["inside"] + r20[0]["toxic"] + r20[0]["sub"] >= 99.99

print("test_member4: all checks passed")
