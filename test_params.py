from params import GENERIC, make_params

# Make a copy with n=3 and T=8
p = make_params(GENERIC, n=3, T=8.0)

print(p["n"], p["T"])              # expect: 3 8.0
print(GENERIC["n"], GENERIC["T"])  # expect: 10 12.0  (original unchanged)