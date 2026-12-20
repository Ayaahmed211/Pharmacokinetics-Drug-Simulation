"""Quick checks for Member 3 (refinement.py, transit_analysis.py)."""

import numpy as np
from params import GENERIC, make_params
from dosing import single_dose, equi_bolus
from analytical import analytical, m2_steady
from transit_analysis import timelag, timelag_steady, fluctuation, fit_flip_flop
from refinement import steady_table

p = make_params(GENERIC, n=10)
t = np.linspace(0, 48, 2401)

# 1) time-lag model = M2 delayed by MTT
tau = p["MTT"]
lag = timelag(t, p, single_dose(p))
m2 = analytical("M2", t - tau, p, single_dose(p))
assert np.allclose(lag[t >= tau], m2[t >= tau]) and np.all(lag[t < tau] == 0)

# 2) time-lag steady state has the same trough and peak as M2
tt = np.linspace(0, p["T"], 4001)
assert abs(fluctuation(timelag_steady(tt, p)) - fluctuation(m2_steady(tt, p))) < 1e-6

# 3) Mt approaches the time-lag model as n grows (fixed MTT)
d = [np.abs(analytical("Mt", t, make_params(p, n=n), single_dose(p)) - lag).max()
     for n in (3, 10, 100)]
assert d[0] > d[1] > d[2]

# 4) n = 1: swapping k and ka gives the same a_c (flip-flop)
a = analytical("Mt", t, make_params(p, n=1, k=1.5, ka=0.4), single_dose(p))
b = analytical("Mt", t, make_params(p, n=1, k=0.4, ka=1.5), single_dose(p))
assert np.allclose(a, b, rtol=1e-8, atol=1e-8)

# 5) the two fits find mirror solutions with equal cost
_, _, fits = fit_flip_flop(p)
fa, fb = fits.values()
assert abs(fa["k"] - fb["ka"]) < 1e-3 and abs(fa["ka"] - fb["k"]) < 1e-3
assert abs(fa["cost"] - fb["cost"]) < 1e-6 * fa["cost"]

# 6) refinement smooths the steady state: swing M1 > M2 > Mt
sw = [r[3] for r in steady_table(p)]
assert sw[0] > sw[1] > sw[2]

print("test_member3: all checks passed")
