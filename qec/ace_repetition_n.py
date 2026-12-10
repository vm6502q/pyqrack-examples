# Does logical state fidelity keep rising with repetition length n on ACE?
# n-qubit repetition code (fan-out of the input over ACE's supported couplers, crossing seams),
# input at the quarter point (theta=pi/4, phi=0). Logical Bloch vector:
#   Z_L = majority of Z readouts;  X_L = parity of X readouts;  Y_L = Y on the leader, X on the rest (parity).
# F = (1 + r . r_ideal) / 2 with r_ideal = the input Bloch vector (exact for this encoding).
# Z-only ceiling (X_L = Y_L = 0, Z_L -> +-1): (1 + |z|) / 2 = 0.854 at the quarter point.
#
# By (Anthropic) Claude and Dan Strano
#
# Usage example:
#    python3 ace_repetition_n.py 1024 36 3,9,13,27

import math, sys
from collections import deque
from pyqrack import QrackAceBackend

def tree(sim, n, root=0):
    cm = {}
    for a, b in sim.get_logical_coupling_map():
        cm.setdefault(a, []).append(b)
    order, parent, seen, dq = [root], {}, {root}, deque([root])
    while dq and len(order) < n:
        a = dq.popleft()
        for b in sorted(cm.get(a, [])):
            if b not in seen and len(order) < n:
                seen.add(b); parent[b] = a; order.append(b); dq.append(b)
    return order, parent

def run(width, n, th, ph, which, shots, kw):
    sim = QrackAceBackend(width, **kw)
    order, parent = tree(sim, n)
    seams = sum(len(sim._unpack(q)) > 1 for q in order)
    sim.u(order[0], th, ph, 0)
    for q in order[1:]:
        sim.mcx([parent[q]], q)
    if which == "X":
        for q in order: sim.h(q)
    elif which == "Y":
        sim.adjs(order[0]); sim.h(order[0])
        for q in order[1:]: sim.h(q)
    tot = 0
    for s in sim.measure_shots(order, shots):
        ones = bin(s).count("1")
        if which == "Z":
            v = 1 if ones < n - ones else (-1 if ones > n - ones else 0)
        else:
            v = 1 - 2 * (ones & 1)
        tot += v
    return tot / shots, seams

if __name__ == "__main__":
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 36
    kw = dict(long_range_rows=1, long_range_columns=1)
    th, ph = math.pi / 4, 0.0
    ideal = (math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th))
    print(f"ACE width {width} {kw}, input theta=pi/4; Z-only ceiling {(1 + abs(ideal[2])) / 2:.3f}; unencoded dephased {(1 + ideal[2]**2) / 2:.3f}")
    for n in [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "3,9,27").split(",")]:
        r = []
        for w in "XYZ":
            v, seams = run(width, n, th, ph, w, shots, kw)
            r.append(v)
        f = (1 + sum(a * b for a, b in zip(r, ideal))) / 2
        print(f"  n={n:3d} ({seams} seam qubits): <X_L> {r[0]:+.3f} <Y_L> {r[1]:+.3f} <Z_L> {r[2]:+.3f}   F = {f:.3f}", flush=True)
