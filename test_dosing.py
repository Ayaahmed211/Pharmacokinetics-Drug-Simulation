from params import GENERIC
from dosing import single_dose, equi_bolus, dose_steps

print(single_dose(GENERIC))

t, a = equi_bolus(GENERIC, M=4)
print(t, a)

t, a = equi_bolus(GENERIC, M=4, DL=800)
print(t, a)

print(dose_steps(t, a, h=0.1))

# should raise an error: 12/0.5 is fine, but 12/0.7 is not an integer
try:
    dose_steps(t, a, h=0.7)
except ValueError as e:
    print("OK, error raised:", e)