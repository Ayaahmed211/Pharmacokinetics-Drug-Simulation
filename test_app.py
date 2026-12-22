"""Quick checks for the web app (app.py): every study runs, and key numbers match the README."""

import app

for s in app.STUDIES:
    opts = {"patients": 50} if s["id"] == "patients" else {}
    r = app.run_study(s["id"], {}, opts)
    assert r["image"] and r["rows"], s["id"]

rows = app.run_study("refinement")["rows"]
assert [r[-1] for r in rows] == ["500.0", "303.6", "241.7"]          # steady-state fluctuation
rows = app.run_study("regions")["rows"]
assert [r[-1] for r in rows] == ["388 to 564", "350 to 683", "317 to 700"]
rows = app.run_study("fit")["rows"]
assert rows[0][1:3] == ["1.445", "0.408"] and rows[1][1:3] == ["0.408", "1.445"]

for bad in ({"D0": -5}, {"T": "abc"}, {"ka": 0.5, "ke": 0.5}, {"Dme": 1000, "DMS": 300}, {"n": 100, "T": 48}):
    try:
        app.run_study("regions", bad)
    except app.InputError:
        continue
    raise AssertionError(f"accepted bad input {bad}")

print("test_app: all checks passed")
