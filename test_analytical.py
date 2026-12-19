"""Quick checks for analytical.py and validation.py (Member 2). Run: python test_analytical.py"""

import numpy as np
from scipy.linalg import expm

from params import GENERIC, GLIBEN, make_params
from models import build_system
from dosing import equi_bolus, single_dose
from analytical import (analytical, analytical_states, steady_state,
                        lower_incomplete_gamma, lower_incomplete_gamma_sum,
                        mt_steady_initial_values, mt_steady_initial_closed_form,
                        m1_after_M, m2_after_M)
from validation import solve_ivp_reference, rmse, convergence_study, fit_order


def expm_reference(model, t, p, dosing):
    """Independent exact solution with the matrix exponential."""
    B, _ = build_system(model, p)
    X = np.zeros((len(t), B.shape[0]))
    for td, a in zip(*dosing):
        x0 = np.zeros(B.shape[0]); x0[0] = a
        for i, tt in enumerate(t):
            if tt >= td - 1e-12:
                X[i] += expm(B * (tt - td)) @ x0
    return X


def test_gamma():
    x = np.array([0.5, 3.0, 9.0])
    assert np.allclose(lower_incomplete_gamma(7, x), lower_incomplete_gamma_sum(7, x), rtol=1e-9)
    print("gamma OK")


def test_single_dose_known_values():
    p = GENERIC
    t = np.array([0.0, 5.0, 10.0])
    d = single_dose(p)
    assert np.allclose(analytical("M1", t, p, d), p["F"] * p["D0"] * np.exp(-p["ke"] * t))
    assert analytical("M2", np.array([0.0]), p, d)[0] == 0.0
    print("single dose OK")


def test_against_matrix_exponential():
    t = np.linspace(0, 72, 73)
    cases = [("M1", GENERIC), ("M2", GENERIC), ("Mt", GENERIC), ("Mt", GLIBEN),
             ("Mt", make_params(GENERIC, n=1)),          # k < ka  (negative gammainc argument)
             ("Mt", make_params(GENERIC, n=3)),
             ("Mt", make_params(GENERIC, n=100)),
             ("Mt", make_params(GENERIC, n=5, k=GENERIC["ka"]))]   # k == ka  (0/0 case)
    for m, p in cases:
        d = equi_bolus(p, 6)
        A = analytical_states(m, t, p, d)
        R = expm_reference(m, t, p, d)
        assert np.abs(A - R).max() / np.abs(R).max() < 1e-10, (m, p.get("n"))
    print("analytical == matrix exponential (all compartments) OK")


def test_compact_forms():
    p = GENERIC
    M = 5
    tM = np.linspace(0, p["T"], 20, endpoint=False)
    d = equi_bolus(p, M)
    t_full = tM + (M - 1) * p["T"]
    assert np.allclose(m1_after_M(tM, M, p), analytical("M1", t_full, p, d))   # Eq. 3.2
    assert np.allclose(m2_after_M(tM, M, p), analytical("M2", t_full, p, d))   # Eq. 3.10
    print("Eq. 3.2 / 3.10 OK")


def test_steady_state():
    for m, p in [("M1", GENERIC), ("M2", GENERIC), ("Mt", GENERIC),
                 ("Mt", make_params(GENERIC, n=1)), ("Mt", GLIBEN)]:
        M, T = 80, p["T"]
        ti = np.linspace(0, T, 100, endpoint=False)
        a_M = analytical(m, ti + (M - 1) * T, p, equi_bolus(p, M))
        a_ss = steady_state(m, ti, p)
        assert np.abs(a_M - a_ss).max() / np.abs(a_ss).max() < 1e-9, (m, p.get("n"))
    p = make_params(GENERIC, n=6)
    assert np.allclose(mt_steady_initial_values(p)[0], mt_steady_initial_closed_form(p), rtol=1e-9)
    print("steady state OK (incl. recurrence 3.21 == Stirling closed form 3.23)")


def test_solve_ivp_reference():
    p = GENERIC
    d = equi_bolus(p, 4)
    t = np.linspace(0, 48, 481)
    for m in ("M1", "M2", "Mt"):
        assert rmse(solve_ivp_reference(m, t, p, d), analytical(m, t, p, d)) < 1e-6
    print("solve_ivp reference OK")


def test_convergence_orders():
    p = make_params(GENERIC, n=10)
    hs, err = convergence_study(p, M=3, hs=(0.1, 0.05, 0.025, 0.0125))
    for m, e in err.items():
        assert abs(fit_order(hs, e["euler"]) - 1) < 0.15, m
        assert abs(fit_order(hs, e["rk2"]) - 2) < 0.15, m
    print("orders: Euler ~1, RK2 ~2 OK")


if __name__ == "__main__":
    test_gamma()
    test_single_dose_known_values()
    test_against_matrix_exponential()
    test_compact_forms()
    test_steady_state()
    test_solve_ivp_reference()
    test_convergence_orders()
    print("\nAll Member 2 tests passed.")