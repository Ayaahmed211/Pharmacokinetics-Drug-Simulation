import numpy as np
from params import GENERIC, make_params
from models import build_system

# shapes
for m in ["M1", "M2", "Mt"]:
    B, out = build_system(m, GENERIC)
    print(m, B.shape, "out_idx =", out)

# mass conservation for Mt: every column sums to 0 except the last (elimination)
p = make_params(GENERIC, n=3)
B, out = build_system("Mt", p)
print(B.round(3))
print("column sums:", B.sum(axis=0).round(4))