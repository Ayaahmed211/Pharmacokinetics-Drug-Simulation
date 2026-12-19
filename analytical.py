"""
analytical.py  (Member 2)
Closed-form (exact) solutions from Hof & Bridge (2021),
J Pharmacokinet Pharmacodyn 48:99-131.

Units: mg and hours.  Compartments follow models.py:
  M1 : x = [ac]
  M2 : x = [ab, ac]
  Mt : x = [a1, ..., an, ab, ac]

Main entry points
  analytical(model, t, p, dosing)         -> ac(t)            (central level)
  analytical_states(model, t, p, dosing)  -> all compartments (same layout as solvers.simulate)
  steady_state(model, t_inf, p)           -> periodic steady-state ac(t_inf), 0 <= t_inf < T
  steady_state_extrema(model, p)          -> (min, max) of the steady-state profile

`dosing` is the (times, amounts) tuple from dosing.py. The amounts are already
the *effective* doses F*D0, so every dose is handled by superposition of the
unit-impulse response (the models are linear). This reproduces Eqs. 3.1, 3.9,
3.15, 3.16, 3.18 (and also the loading-dose Eqs. 3.4 and 3.12).
"""

import numpy as np
from scipy.special import gamma, gammainc, gammaln, stirling2

from params import get_k

_Z_SERIES = 1.0      # below this value of (k-s)*t the series form is used


# ---------------------------------------------------------------------------
# Lower incomplete gamma function
# ---------------------------------------------------------------------------
def lower_incomplete_gamma(n, x):
    """gamma(n, x) = Gamma(n) * P(n, x)   (Eq. 3.31, valid for x >= 0)."""
    return gamma(n) * gammainc(n, x)


def lower_incomplete_gamma_sum(n, x):
    """Finite-sum form, Eq. 3.17 (integer n). Used only for cross-checking."""
    x = np.asarray(x, dtype=float)
    s = np.zeros_like(x)
    term = np.ones_like(x)
    for p in range(n):
        if p > 0:
            term = term * x / p
        s = s + term
    return gamma(n) * (1.0 - np.exp(-x) * s)


def _G(m, k, s, t):
    """
    G(m, k, s, t) = (k/(k-s))^m * gamma(m, (k-s) t) / (m-1)!

    This is the combination that appears in Eqs. 3.16, 3.18, 3.25, 3.28, 3.29.
    Because gamma(m, x) = (m-1)! * gammainc(m, x), the factorial cancels and
    G = (k/(k-s))^m * gammainc(m, (k-s) t)   when (k-s) t > 0.

    The paper's formula breaks down when k <= s (negative argument of gammainc)
    and is 0/0 when k = s. In that case the series
        gamma(m, z) = z^m * sum_j (-z)^j / (j! (m+j))
    is used, which gives the same function (analytic continuation):
        G = (k t)^m / (m-1)! * sum_j (-(k-s) t)^j / (j! (m+j)).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    z = (k - s) * t
    out = np.zeros_like(t)

    ser = z < _Z_SERIES
    reg = ~ser

    if np.any(reg):
        P = gammainc(m, z[reg])
        with np.errstate(divide="ignore", over="ignore"):
            out[reg] = np.exp(m * np.log(k / (k - s)) + np.log(P))

    if np.any(ser):
        ts, zs = t[ser], z[ser]
        n_terms = int(np.ceil(np.e * np.abs(zs).max())) + 40
        term = np.ones_like(zs)            # (-z)^j / j!
        S = term / m
        for j in range(1, n_terms):
            term = term * (-zs) / j
            S = S + term / (m + j)
        with np.errstate(divide="ignore"):
            pref = np.exp(m * np.log(k * ts) - gammaln(m))
        out[ser] = pref * S

    return out


# ---------------------------------------------------------------------------
# Unit-impulse responses (one dose of effective amount 1 at tau = 0)
# ---------------------------------------------------------------------------
def _check_rates(p, need_ka=True):
    if need_ka and abs(p["ka"] - p["ke"]) < 1e-12:
        raise ValueError("ka == ke: the formulas of the paper need ka != ke.")


def _resp_M1(tau, p):
    return [np.exp(-p["ke"] * tau)]


def _resp_M2(tau, p):
    ka, ke = p["ka"], p["ke"]
    _check_rates(p)
    ab = np.exp(-ka * tau)
    ac = ka / (ke - ka) * (np.exp(-ka * tau) - np.exp(-ke * tau))      # Eq. 3.9
    return [ab, ac]


def _resp_Mt(tau, p):
    ka, ke, k, n = p["ka"], p["ke"], get_k(p), p["n"]
    _check_rates(p)
    out = []

    # transit compartments, Eq. 3.15
    for i in range(1, n + 1):
        if i == 1:
            ai = np.exp(-k * tau)
        else:
            with np.errstate(divide="ignore"):
                ai = np.exp((i - 1) * np.log(k * tau) - gammaln(i) - k * tau)
        out.append(ai)

    Ga = _G(n, k, ka, tau)
    Ge = _G(n, k, ke, tau)
    ab = np.exp(-ka * tau) * Ga                                        # Eq. 3.16
    ac = ka / (ke - ka) * (np.exp(-ka * tau) * Ga
                           - np.exp(-ke * tau) * Ge)                   # Eq. 3.18
    out += [ab, ac]
    return out


_RESPONSES = {"M1": _resp_M1, "M2": _resp_M2, "Mt": _resp_Mt}


def _n_states(model, p):
    return {"M1": 1, "M2": 2, "Mt": p.get("n", 0) + 2}[model]


# ---------------------------------------------------------------------------
# Multi-dose solution by superposition (Eqs. 3.1, 3.9, 3.15, 3.16, 3.18)
# ---------------------------------------------------------------------------
def analytical_states(model, t, p, dosing):
    """Exact solution of ALL compartments. Shape (len(t), n_states).
    A dose at time t_j is included for t >= t_j (value right after the jump,
    same convention as solvers.simulate)."""
    if model not in _RESPONSES:
        raise ValueError("model must be 'M1', 'M2' or 'Mt'")
    t = np.asarray(t, dtype=float)
    times, amounts = dosing
    X = np.zeros((t.size, _n_states(model, p)))
    resp = _RESPONSES[model]

    for td, a in zip(times, amounts):
        tau = t - td
        mask = tau > -1e-9                       # Heaviside H(t_j)
        if not np.any(mask):
            continue
        r = resp(np.clip(tau[mask], 0.0, None), p)
        for c, rc in enumerate(r):
            X[mask, c] += a * rc
    return X


def analytical(model, t, p, dosing):
    """Central compartment level ac(t) (mg) - the project's common output."""
    X = analytical_states(model, t, p, dosing)
    return X[:, -1]


# ---------------------------------------------------------------------------
# Paper's compact forms (time since the M-th dose / steady state)
# ---------------------------------------------------------------------------
def m1_after_M(tM, M, p):
    """Eq. 3.2: ac after the M-th dose, 0 <= tM < T."""
    ke, T = p["ke"], p["T"]
    tM = np.asarray(tM, float)
    return (p["F"] * p["D0"] * (1 - np.exp(-M * ke * T)) / (1 - np.exp(-ke * T))
            * np.exp(-ke * tM))


def m1_steady(t_inf, p):
    """Eq. 3.3: periodic steady state, 0 <= t_inf < T."""
    ke, T = p["ke"], p["T"]
    t_inf = np.asarray(t_inf, float)
    return p["F"] * p["D0"] / (1 - np.exp(-ke * T)) * np.exp(-ke * t_inf)


def m2_after_M(tM, M, p):
    """Eq. 3.10: ac after the M-th dose, 0 <= tM < T."""
    ka, ke, T = p["ka"], p["ke"], p["T"]
    _check_rates(p)
    tM = np.asarray(tM, float)
    A = (1 - np.exp(-M * ka * T)) / (1 - np.exp(-ka * T)) * np.exp(-ka * tM)
    E = (1 - np.exp(-M * ke * T)) / (1 - np.exp(-ke * T)) * np.exp(-ke * tM)
    return ka / (ke - ka) * p["F"] * p["D0"] * (A - E)


def m2_steady(t_inf, p):
    """Eq. 3.11: periodic steady state, 0 <= t_inf < T."""
    ka, ke, T = p["ka"], p["ke"], p["T"]
    _check_rates(p)
    t_inf = np.asarray(t_inf, float)
    return ka / (ke - ka) * p["F"] * p["D0"] * (
        np.exp(-ka * t_inf) / (1 - np.exp(-ka * T))
        - np.exp(-ke * t_inf) / (1 - np.exp(-ke * T)))


def mt_after_M(model_states, tM, M, p):
    """Mt after the M-th dose, using Eqs. 3.15, 3.16, 3.18 summed over the M doses.
    model_states: 'ac', 'ab' or 'all'."""
    tM = np.asarray(tM, float)
    T = p["T"]
    dosing = (np.arange(M) * T, np.full(M, p["F"] * p["D0"]))
    X = analytical_states("Mt", tM + (M - 1) * T, p, dosing)
    return {"ac": X[:, -1], "ab": X[:, -2], "all": X}[model_states]


# ---------------------------------------------------------------------------
# Steady state of the transit model (Eqs. 3.19 - 3.30)
# ---------------------------------------------------------------------------
def mt_steady_initial_values(p):
    """
    Initial values of the steady-state dosing interval (t_inf = 0, just after
    the dose).  Returns (a_i0 array of length n, ab0, ac0).
      a_1(0)  : Eq. 3.20
      a_i(0)  : recurrence Eq. 3.21
      ab(0)   : Eq. 3.26
      ac(0)   : Eq. 3.29
    """
    F, D0, T = p["F"], p["D0"], p["T"]
    ka, ke, k, n = p["ka"], p["ke"], get_k(p), p["n"]
    _check_rates(p)

    phi = k * T
    beta = np.exp(-phi) / (1 - np.exp(-phi))                # Eq. 3.22

    a0 = np.zeros(n)                                        # a_1..a_n  (index 0..n-1)
    a0[0] = F * D0 / (1 - np.exp(-phi))                     # Eq. 3.20
    for i in range(2, n + 1):                               # Eq. 3.21
        s = 0.0
        for q in range(1, i):
            s += a0[i - q - 1] / np.exp(gammaln(q + 1)) * phi ** q
        a0[i - 1] = beta * s

    # sums over p = 1..n shared by ab(0) and ac(0)
    def _sum(s_rate, t_val):
        tot = 0.0
        for q in range(1, n + 1):
            m = n - q + 1
            tot += a0[q - 1] * _G(m, k, s_rate, np.array([t_val]))[0]
        return tot

    beta_a = np.exp(-ka * T) / (1 - np.exp(-ka * T))        # Eq. 3.27
    ab0 = beta_a * _sum(ka, T)                              # Eq. 3.26

    beta_c = ka / ((ka - ke) * (1 - np.exp(-ke * T)))       # Eq. 3.30
    ac0 = beta_c * (ab0 * (np.exp(-ke * T) - np.exp(-ka * T))
                    + np.exp(-ke * T) * _sum(ke, T)
                    - np.exp(-ka * T) * _sum(ka, T))        # Eq. 3.29
    return a0, ab0, ac0


def mt_steady_initial_closed_form(p):
    """a_i(0) from the closed form Eq. 3.23 (Stirling numbers). Only meant as a
    cross-check of the recurrence for small n (it overflows for large n)."""
    F, D0, T, k, n = p["F"], p["D0"], p["T"], get_k(p), p["n"]
    phi = k * T
    beta = np.exp(-phi) / (1 - np.exp(-phi))
    a0 = np.zeros(n)
    for i in range(1, n + 1):
        s = 0.0
        for q in range(0, i):
            s += gamma(q + 1) * float(stirling2(i - 1, q, exact=True)) * beta ** q
        a0[i - 1] = F * D0 / (1 - np.exp(-phi)) * phi ** (i - 1) / gamma(i) * s
    return a0


def mt_steady_states(t_inf, p):
    """Steady-state profiles of all compartments, Eqs. 3.19, 3.25, 3.28.
    Returns array (len(t_inf), n+2) in the layout [a1..an, ab, ac]."""
    t = np.atleast_1d(np.asarray(t_inf, float))
    ka, ke, k, n = p["ka"], p["ke"], get_k(p), p["n"]
    a0, ab0, ac0 = mt_steady_initial_values(p)

    X = np.zeros((t.size, n + 2))

    # transit compartments, Eq. 3.19
    for i in range(1, n + 1):
        s = np.zeros_like(t)
        for q in range(0, i):
            with np.errstate(divide="ignore", invalid="ignore"):
                pw = np.where(t == 0, 1.0 if q == 0 else 0.0,
                              np.exp(q * np.log(k * t) - gammaln(q + 1)))
            s += a0[i - q - 1] * pw
        X[:, i - 1] = s * np.exp(-k * t)

    # sums over p = 1..n
    Sa = np.zeros_like(t)
    Se = np.zeros_like(t)
    for q in range(1, n + 1):
        m = n - q + 1
        Sa += a0[q - 1] * _G(m, k, ka, t)
        Se += a0[q - 1] * _G(m, k, ke, t)

    X[:, n] = (ab0 + Sa) * np.exp(-ka * t)                                  # Eq. 3.25
    X[:, n + 1] = (ac0 * np.exp(-ke * t) + ka / (ka - ke) * (
        ab0 * (np.exp(-ke * t) - np.exp(-ka * t))
        + Se * np.exp(-ke * t) - Sa * np.exp(-ka * t)))                     # Eq. 3.28
    return X


def steady_state(model, t_inf, p):
    """Periodic steady-state central level a_c^inf(t_inf), 0 <= t_inf < T."""
    if model == "M1":
        return m1_steady(t_inf, p)
    if model == "M2":
        return m2_steady(t_inf, p)
    if model == "Mt":
        return mt_steady_states(t_inf, p)[:, -1]
    raise ValueError("model must be 'M1', 'M2' or 'Mt'")


def steady_state_extrema(model, p, npts=2001):
    """(min, max) of the steady-state profile over one interval, found on a
    fine grid. Used by Member 4 for the Mt EDRR grid method (Table 3)."""
    t = np.linspace(0.0, p["T"], npts)
    y = steady_state(model, t, p)
    return float(y.min()), float(y.max())