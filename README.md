# SBE4140 Project – Pharmacokinetics Drug Simulation
 
Multi-dose pharmacokinetic (PK) models with transit compartments, based on:
 
> Hof F., Bridge L.J. (2021). *Exact solutions and equi-dosing regimen regions for multi-dose pharmacokinetics models with transit compartments.* J Pharmacokinet Pharmacodyn 48:99–131. https://doi.org/10.1007/s10928-020-09719-8
 
All code is written in Python (numpy, scipy, matplotlib). Units: **mg** and **hours**.
 
---
 
## Member 1 – Core Models and Numerical Solvers
 
This part implements the three compartmental models, the dosing schedule, and the numerical solvers (Euler and RK2, written from scratch), plus experiments on step size and stability.
 
### Files
 
| File | Purpose |
|---|---|
| `params.py` | Shared parameter sets (`GENERIC`, `GLIBEN`), helper `get_k`, and `make_params` (copy a set with overrides) |
| `models.py` | Builds the system matrix `B` for `dx/dt = Bx` for models M1, M2, Mt |
| `dosing.py` | Dosing schedules (single dose, equi-bolus, optional loading dose) and mapping of dose times to grid steps |
| `solvers.py` | Euler and RK2 (Heun) fixed-step solvers and the main `simulate` function |
| `member1_experiments.py` | Multi-dose runs, step-size study, stability test |
| `test_params.py`, `test_models.py`, `test_dosing.py`, `test_solvers.py` | Quick checks for each module |
 
### Models
 
All models are linear, `dx/dt = Bx`, with the dose added to the first compartment.
 
| Model | Description | State vector `x` |
|---|---|---|
| M1 | IV bolus, one-compartment | `[ac]` |
| M2 | Oral, absorption + central | `[ab, ac]` |
| Mt | Oral with `n` transit compartments | `[a1, ..., an, ab, ac]` |
 
Mt uses the linear chain with transit rate constant `k` (either given directly, or `k = n / MTT`).
 
### Dosing
 
Doses are represented as impulses: at each dose time `t_j = jT`, the amount `F * D0` is added to `x[0]` (this replaces the Dirac delta of the paper, Eq. 2.3). The step size `h` must be chosen so that `T / h` is an integer.
 
### Usage
 
```python
from params import GENERIC, make_params
from dosing import equi_bolus
from solvers import simulate
 
p = make_params(GENERIC, n=10)
dose = equi_bolus(p, M=6)                      # 6 doses of D0 every T hours
t, X, ac = simulate("Mt", 72.0, 0.01, p, dose, method="rk2")
# t  : time grid
# X  : all compartments, shape (len(t), n_compartments)
# ac : central compartment drug level (mg)
```
 
Signature: `simulate(model, t_end, h, p, dosing, method="rk2")` with `model` in `{"M1", "M2", "Mt"}` and `method` in `{"euler", "rk2"}`.
 
### How to run
 
```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
 
python test_params.py
python test_models.py
python test_dosing.py
python test_solvers.py
python member1_experiments.py    # saves figures into results/
```
 
### Results
 
**Order of accuracy** (M1, single dose, compared with the exact solution `F*D0*exp(-ke*t)`): halving `h` halves the Euler error and divides the RK2 error by four.
 
| Method | Error ratio when h is halved | Order |
|---|---|---|
| Euler | ≈ 2.0 | 1 |
| RK2 | ≈ 4.0 | 2 |
 
**Step-size study** (6 doses, `GENERIC`, reference = RK2 with `h = 0.001`; max |error| in `ac`, in mg):
 
| Model | Euler, h = 0.01 | RK2, h = 0.01 |
|---|---|---|
| M1 | 2.06e-01 | 4.70e-05 |
| M2 | 7.00e-01 | 1.66e-03 |
| Mt (n = 10) | 1.33e+00 | 5.52e-03 |
 
Run time for every case is below 0.11 s. Figures: `results/m1_multidose_models.png` and `results/m1_step_size_study.png`.
 
**Stability / stiffness** (Mt with the glibenclamide set, `k = 12.76 1/h`, dose `F*D0 = 2.415 mg`):
 
| h | h·k | Euler max ac (mg) | RK2 max ac (mg) | Verdict |
|---|---|---|---|---|
| 0.2 | 2.55 | 1.6e+24 | 1.7e+28 | unstable (blow-up) |
| 0.1 | 1.28 | 59.4 | 26.6 | wrong (exceeds the dose) |
| 0.05 | 0.64 | 1.85 | 1.59 | acceptable |
 
The condition `h < 2/k` is necessary but not sufficient: the transit chain has repeated eigenvalues (`-k`) and a non-normal matrix, which causes transient growth even below the limit. As a practical rule, use `h·k ≲ 0.7` for Mt. `simulate` prints a warning when `h·k > 0.7`. The default `h = 0.01` is safe for all parameter sets used here.
 
### Notes
 
- The values stored at a dose time are the values **right after** the jump.
- The step-size reference solution is RK2 with a tiny step, not the analytical solution; the analytical comparison is done in the validation part (Member 2).
- Parameter values come from the paper: `GENERIC` from Figs. 3, 4, 7a, 9, 10 (with `ke` taken by the authors from Brocks & Mehvar, 2010); `GLIBEN` from the fitting in Fig. 5. Cite the paper wherever these are used.
 
### Requirements
 
`numpy`, `scipy`, `matplotlib` (see `requirements.txt`).
 