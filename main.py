"""
main.py  (all members)
Runs every experiment of the project and saves every figure into results/.

  python main.py           full run (about 1 minute)
  python main.py --fast    fewer Monte Carlo patients (quick check)
"""

import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                         # Member 1 saves to the relative path results/
os.makedirs("results", exist_ok=True)

import test_member1                    # Member 1 experiments (member1_experiments in the README)
import validation                      # Member 2
import refinement                      # Member 3
import transit_analysis                # Member 3
import edrr                            # Member 4
import sensitivity                     # Member 4
import monte_carlo                     # Member 4


def section(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def main():
    fast = "--fast" in sys.argv
    t0 = time.time()

    section("Member 1: models, solvers, step size, stability")
    test_member1.exp_multidose()
    test_member1.exp_step_size()
    test_member1.exp_stability()

    section("Member 2: analytical solutions, validation, convergence")
    validation.main()

    section("Member 3: levels of refinement")
    refinement.main()

    section("Member 3: transit compartment analysis")
    transit_analysis.main()

    section("Member 4: equi-dosing regimen regions")
    edrr.main()

    section("Member 4: sensitivity of the EDRR")
    sensitivity.main()

    section("Member 4: Monte Carlo inter-patient variability")
    monte_carlo.main(n_pat=200 if fast else 1000)

    print(f"\nAll experiments done in {time.time() - t0:.0f} s. Figures in {os.path.join(HERE, 'results')}")


if __name__ == "__main__":
    main()
