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
 
---

## Member 3 – Refinement Levels and Transit Compartment Analysis

### Files

| File | Purpose |
|---|---|
| `refinement.py` | M1 → M2 → Mt under the same dose (single and multi-dose), steady-state trough/peak of each level |
| `transit_analysis.py` | Effect of `n`, time-lag model, steady-state fluctuation, fixed MTT vs fixed `k`, effect of `ka` and `ke`, optional fitting / flip-flop |
| `test_member3.py` | Quick checks |

### Time-lag model

Every dose reaches the absorption compartment after a pure delay `tau` (`tau = MTT`). This is M2 with all dose times shifted by `tau`, so it uses Member 2's exact M2 solution. Its steady state is the M2 steady state shifted by `tau` (mod `T`), so it has the **same trough and peak as M2**.

### Results (GENERIC, `MTT = 3 h`, `n = 10` unless stated)

**Levels of refinement** (`results/m3_refinement_levels.png`)

| Model | Single dose Cmax (mg) | tmax (h) | Steady-state trough – peak (mg) | Swing (mg) |
|---|---|---|---|---|
| M1 (IV) | 500.0 | 0 | 386.3 – 886.3 | 500.0 |
| M2 (oral) | 387.9 | 3.67 | 428.6 – 732.2 | 303.6 |
| Mt (transit) | 378.2 | 7.06 | 472.9 – 714.5 | 241.7 |

Each refinement delays and flattens the profile: oral absorption cuts the peak, and the transit chain adds a delay and smooths the profile even more.

**Number of transit compartments, fixed MTT** (`results/m3_transit_n_convergence.png`, like Fig. 4 of the paper). With `k = n / MTT`, the curves move toward the time-lag curve as `n` grows. The largest gap to the time-lag model drops from 188 mg (`n = 1`) to 37 mg (`n = 100`), roughly as `n^-0.4`. RK2 with `h = 0.01` is still accurate at `n = 100` (`k = 33.3 1/h`, error 0.05 mg).

**Steady-state fluctuation** (`results/m3_timelag_vs_transit_fluctuation.png`, like Fig. 7)

| Model | n = 1 | 3 | 10 | 20 | 60 | 100 | time lag |
|---|---|---|---|---|---|---|---|
| peak − trough (mg) | 148.5 | 184.9 | 241.7 | 262.4 | 281.2 | 286.5 | 303.6 |

The transit model always has a smaller fluctuation than the time-lag model, and it approaches the time-lag value from below as `n → ∞`. The same holds for every dosing interval from 4 to 24 h. A pure delay only shifts the profile in time; it does not spread it out. The transit chain spreads each dose over time, and that lowers the peak and raises the trough.

**Fixed MTT vs fixed k** (`results/m3_fixed_mtt_vs_fixed_k.png`). With fixed MTT, adding compartments keeps tmax near 7 h and makes the peak sharper. With fixed `k = 3.33 1/h`, MTT = n/k grows with `n`, so the peak moves later (4 h → 17 h for n = 1 → 40) and gets lower.

**Effect of ka and ke** (`results/m3_effect_ka_ke.png`). A larger `ka` raises the peak and lowers the trough (more fluctuation, 640 → 758 mg peak for ka × 0.25 → × 4). `ke` controls the overall level: halving `ke` almost doubles the levels and pushes them above DMS. Doubling `ke` drops the trough below Dme.

**Optional – fitting and flip-flop** (`results/m3_fit_flip_flop.png`). Pseudo-data: Mt with `n = 1`, `(k, ka, ke) = (1.5, 0.4, 0.0692)`, 2 % noise, fitted with `scipy.optimize.least_squares` from two starting points. The two fits end at `(k, ka) = (1.445, 0.408)` and `(0.408, 1.445)`, both with SSE = 71.60. For `n = 1` the central level is symmetric in `k` and `ka`, so the data cannot tell which rate is which (non-identifiability). The SSE surface has two mirror-image valleys about `k = ka`.

---

## Member 4 – EDRR, Sensitivity Analysis and Monte Carlo

### Files

| File | Purpose |
|---|---|
| `edrr.py` | EDRR bounds (IV closed form, oral `f_lo`/`f_hi`, transit grid method), classification of regimens, example time courses |
| `sensitivity.py` | EDRR for changed `ke`, `ka`, `F` (oral and transit) |
| `monte_carlo.py` | Inter-patient variability (log-normal `k`, `ka`, `ke`) and % of patients inside the window |
| `test_member4.py` | Quick checks |

### Method

A regimen `(T, D0)` is acceptable when the periodic steady state stays in `[Dme, DMS] = [300, 1000] mg`. The models are linear, so the steady state equals `D0 × u(t; T)`, where `u` is the steady state for a unit dose. For every `T`, the acceptable doses therefore form an interval `D_lo(T) = Dme / min u ≤ D0 ≤ D_hi(T) = DMS / max u`.

- **IV (M1)**, Eqs. 5.3, 5.4: `D_lo = Dme (e^{ke T} − 1)/F`, `D_hi = DMS (1 − e^{−ke T})/F`. The petal closes at `T = ln(DMS/Dme)/ke = 17.4 h`.
- **Oral (M2)**, Eq. 5.6: the trough is at `t = 0` and the peak at `t* = ln[ka(1 − e^{−ke T}) / (ke(1 − e^{−ka T}))]/(ka − ke)`, both taken from the steady state Eq. 3.11.
- **Transit (Mt)**: grid method (Table 3). On a `(T, D0)` grid, Member 2's steady-state profile (Eqs. 3.19–3.30) gives the min and max, and each point is classified as acceptable, toxic, sub-therapeutic or both.

Checks: the closed forms match the grid method to within 2e-7 (relative). The Mt steady state matches a 200-hour RK2 run to within 0.1 mg.

### Results

**EDRRs** (`results/m4_edrr_regions.png`)

| Model | Petal closes at T (h) | Area (h·mg) | Acceptable D0 at T = 12 h (mg) |
|---|---|---|---|
| M1 | 17.3 (exact 17.4) | 2364 | 388 – 564 |
| M2 | 22.1 | 4869 | 350 – 683 |
| Mt (n = 10) | 24.3 | 6146 | 317 – 700 |

Every refinement level makes the region larger, because the smoother profile fits more easily inside the window. The nominal regimen (12 h, 500 mg) is acceptable for all three models.

**Example regimens, Mt** (`results/m4_edrr_time_courses.png`, like Figs. 9, 10): (12 h, 500 mg) acceptable; (12 h, 950 mg) toxic; (12 h, 300 mg) sub-therapeutic; (30 h, 1400 mg) both. Note: in the acceptable case the **first** trough (about 270 mg at 14 h) is still below Dme. The EDRR only judges the steady state. A loading dose (`equi_bolus(p, M, DL=...)`) would fix the first intervals.

**Sensitivity** (`results/m4_sensitivity_oral.png`, `results/m4_sensitivity_transit.png`, Mt numbers):

| Change | T_close (h) | Area (h·mg) | D0 at T = 12 h (mg) |
|---|---|---|---|
| ke × 0.75 / 1 / 1.25 | 30.4 / 24.3 / 20.6 | 6936 / 6146 / 5703 | 223–547 / 317–700 / 423–841 |
| ka × 0.5 / 1 / 2 | 27.5 / 24.3 / 22.7 | 8463 / 6146 / 5132 | 295–742 / 317–700 / 330–671 |
| F = 0.6 / 0.8 / 1.0 | 24.3 (all) | 10244 / 7683 / 6146 | 529–1166 / 397–875 / 317–700 |

- `ke` moves the whole petal: faster elimination needs larger doses and shorter intervals.
- Slower absorption (smaller `ka`) gives a wider and longer petal.
- `F` only scales the dose axis by `1/F`, so the petal keeps its shape and its closing `T`.

**Monte Carlo** (`results/m4_monte_carlo_window.png`, `results/m4_monte_carlo_patients.png`). 1000 virtual patients for each CV. `k`, `ka` and `ke` are log-normal around the nominal values (median = nominal). A patient counts as inside when the whole steady-state interval is in the window.

| Regimen | inside % (CV 20 %) | inside % (CV 30 %) |
|---|---|---|
| 6 h, 250 mg | 99.1 | 91.3 |
| 8 h, 333 mg | 98.2 | 88.9 |
| 12 h, 500 mg | 92.9 | 79.3 |
| 24 h, 1000 mg | 12.2 | 11.5 |
| 12 h, 400 mg | 82.1 | 70.9 |
| 12 h, 600 mg | 82.3 | 69.2 |

For the same daily dose (1000 mg/day), shorter intervals keep many more patients inside the window. Once a day fails for most patients. At 12 h, a dose in the middle of the petal (500 mg) is the most robust. Moving toward one of the edges (400 or 600 mg) makes more patients sub-therapeutic or toxic.

---

## Web app

All the studies of the four members in one page, with inputs you can change. It calls the same modules as `main.py` and needs no extra packages.

```bash
pip install -r requirements.txt
python app.py            # opens http://localhost:8000 in the browser, Ctrl+C to stop
python test_app.py       # quick checks
```

| File | Purpose |
|---|---|
| `app.py` | Local web server: checks the inputs, runs the study, draws the graph |
| `app.html` | The page itself |
| `test_app.py` | Runs every study and compares key numbers with this README |

The app runs only on your own computer. In "Safe dose map", click the map to pick a dose and an interval.

---

## Running everything

```bash
pip install -r requirements.txt
python main.py           # all experiments, about 35 s, every figure into results/
python main.py --fast    # 200 Monte Carlo patients instead of 1000
python test_member3.py
python test_member4.py
```

Note: the Member 1 experiments live in `test_member1.py` (the README section above calls it `member1_experiments.py`). `main.py` imports it from `test_member1.py`.
