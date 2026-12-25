"""The tutorial parameter sets must match the paper's Supporting Information.

Table values are transcribed from the SI; a mismatch means the tutorials no
longer reproduce the paper's figures.

(i)   HER, HOR, serial-ORR and OER rate constants equal Tables S1, S3, S5, S7;
(ii)  branched-ORR step potentials and K_i^0 equal Table S4;
(iii) the HER and OER cases show the slopes quoted in the paper.

Run from anywhere:  python tests/test_paper_tables.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tutorials"))

import core                  # noqa: E402
import mechanisms as M       # noqa: E402

failures = []


def check(tag, ok):
    print(("ok   " if ok else "FAIL ") + tag)
    if not ok:
        failures.append(tag)


def constants(mech):
    """k_1, k_-1, k_2, k_-2, ... at eta = 0."""
    return [st[k] for st in mech.steps for k in ("k0", "km0")]


def same(a, b, rtol=1e-9):
    return len(a) == len(b) and np.allclose(a, b, rtol=rtol, atol=0)


# (i) rate constants, in table order k1, k-1, k2, k-2, ...
S = 10 ** 1.5
TABLE_S1 = {
    "Volmer":    [1e-3, 1, 1, 1e-3, 1, 1e-6],
    "Heyrovsky": [1, 100, 1e-3, 1e-5, 1e-6, 1e-10],
    "Tafel":     [1, 100, 1e-8, 1e-10, 1e-4, 1e-8],
    "Mixed":     [1, 1 / S, 3, 3 * S, 1e-3, 1],
}
TABLE_S3 = {
    "Volmer":    [1e-6, 1e-3, 1000, 1, 1e-6, 1e-12],
    "Heyrovsky": [1, 1, 1e-3, 1e-3, 1e-6, 1e-6],
    "Tafel":     [1, 100, 1e-8, 1e-10, 1, 1e-4],
    "Parallel":  [0.03, 0.03, 1, 1, 1, 1],
}
TABLE_S5 = {                                    # 2.15e4 is rounded in the table
    "ChemAds": [1e-3, 1e-3, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5],
    "ET1":     [1e5, 1e7, 1e-3, 1e-3, 1e5, 2.15e4, 1e5, 2.15e4, 1e5, 2.15e4],
    "ET2":     [1e5, 1e7, 1e5, 1e7, 1e-3, 1e-3, 1e5, 1e3, 1e5, 1e3],
    "ET3":     [1e5, 1e7, 1e5, 1e7, 1e5, 1e7, 1e-3, 1e-3, 1e5, 1e-1],
    "ET4":     [1e5, 1e7, 1e5, 1e7, 1e5, 1e7, 1e5, 1e7, 1e-3, 1e-11],
}
TABLE_S7 = {
    "ET1":     [1e-3, 1e-3, 1, 1, 1, 1, 1, 1, 1, 1],
    "ET2":     [1, 1e2, 1e-3, 1e-3, 1, 0.215, 1, 0.215, 1, 0.215],
    "ET3":     [1, 1e2, 1, 1e2, 1e-3, 1e-3, 1, 1e-2, 1, 1e-2],
    "ChemPT":  [1, 1e2, 1, 1e2, 1, 1e2, 1e-3, 1e-3, 1, 1e-6],
    "ET4":     [1, 1e2, 1, 1e2, 1, 1e2, 1, 1e2, 1e-3, 1e-11],
}
for table, ref, names, build, rtol in (
        ("S1 HER", TABLE_S1, M.HER_CASES, lambda n: M.her_mechanism(**M.HER_CASES[n]), 1e-9),
        ("S3 HOR", TABLE_S3, M.HOR_CASES, lambda n: M.her_mechanism(**M.HOR_CASES[n]), 1e-9),
        ("S5 serial ORR", TABLE_S5, M.ORR_CASE_NAMES, M.orr_case, 3e-3),
        ("S7 OER", TABLE_S7, M.OER_CASE_NAMES, M.oer_case, 3e-3)):
    check(f"Table {table}: same scenarios", set(ref) == set(names))
    for name, k in ref.items():
        check(f"Table {table}: {name}", same(constants(build(name)), k, rtol))

# (ii) branched ORR, Table S4 (K_2^0 includes a_H2O2 = 1e-6)
steps = M.orr_branched_mechanism().steps
f = core.F / (core.R * 298.15)
K0 = [st["k0"] * st.get("a_fwd", 1.0) / (st["km0"] * st.get("a_rev", 1.0)) for st in steps]
Eeq = [1.23 + np.log(st["k0"] / st["km0"]) / f for st in steps]
check("Table S4: step equilibrium potentials", np.allclose(Eeq, [0.10, 1.30, 1.30, 1.86, 1.66], atol=1e-6))
check("Table S4: equilibrium constants", same(K0, [7.9e-20, 1.5e7, 15, 4.5e10, 1.9e7], 3e-2))


# (iii) slopes quoted in the paper (mV/dec)
def slope(mech, eta):
    return abs(core.tafel_slope(mech, eta))


for name, eta, ref, tol in (("Heyrovsky", -0.05, 40, 2), ("Heyrovsky", -0.40, 118, 1), ("Tafel", -0.05, 30, 2),
                            ("Tafel", -0.75, 118, 2), ("Volmer", -0.25, 118, 1), ("Mixed", -0.25, 118, 1)):
    b = slope(M.her_mechanism(**M.HER_CASES[name]), eta)
    check(f"HER {name} at {eta:+.2f} V: {b:.1f} (paper ~{ref})", abs(b - ref) < tol)
for name, ref in (("ET2", 40), ("ET3", 24), ("ChemPT", 20), ("ET4", 17)):
    b = slope(M.oer_case(name), 0.05)
    check(f"OER {name} at +0.05 V: {b:.1f} (paper ~{ref})", abs(b - ref) < 0.05 * ref)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
