"""
params.py
Shared parameters for the whole project.
Units: amount in mg, time in hours, rate constants in 1/h.
Source: Hof & Bridge (2021), J Pharmacokinet Pharmacodyn 48:99-131.
"""

# Hypothetical drug (Figs. 3, 4, 7a, 9, 10 in the paper)
GENERIC = {
    "F": 1.0,        # bioavailability (fraction absorbed)
    "ke": 0.0692,    # elimination rate constant (1/h)
    "ka": 0.7,       # absorption rate constant (1/h)
    "D0": 500.0,     # dose (mg)
    "T": 12.0,       # dosing interval (h)
    "n": 10,         # number of transit compartments (used by Mt only)
    "MTT": 3.0,      # mean transit time (h), used to get k = n / MTT
    "Dme": 300.0,    # minimum effective level (mg)
    "DMS": 1000.0,   # maximum safe level (mg)
}

# Glibenclamide fitted to Savic et al. data (Fig. 5 in the paper)
GLIBEN = {
    "F": 0.69,
    "ke": 0.96,
    "ka": 9.11,
    "k": 12.76,      # transit rate constant (1/h)
    "D0": 3.5,
    "T": 3.0,
    "n": 10,
}


def get_k(p):
    """Transit rate constant: use p['k'] if given, otherwise k = n / MTT."""
    if "k" in p:
        return p["k"]
    return p["n"] / p["MTT"]


def make_params(base, **overrides):
    """Return a copy of a parameter set with some values changed.
    Example: make_params(GENERIC, n=3, T=8.0)
    """
    p = dict(base)
    p.update(overrides)
    return p