# Logical Bloch-sphere fidelity of Shor-9 on QrackBridge, including inputs rotated halfway
# between the Z and X axes -- does any input orientation get "partial coherence in both bases"?
#
# By (Anthropic) Claude and Dan Strano
#
# For each logical input |psi> = cos(th/2)|0> + e^{i ph} sin(th/2)|1> (prepared on the input leader
# with u(th, ph, 0), then encoded), the script estimates the logical Bloch vector:
#   <Z_L> decoded (X-basis readout, majority of block signs)
#   <X_L> decoded (Z-basis readout, parity of block majorities)
#   <Y_L> raw     (one representative, Y.X.X on block 0 times Z on the other two block leaders)
# to encode a logical +z or -z eigenstate in 3 different choices of basis,
# and the state fidelity F = (1 + r_ace . r_exact) / 2, where r_exact is the same estimator run on an
# exact QrackSimulator (so all sign conventions calibrate themselves).
#
# Benchmark: the average fidelity over the six axis states (= the Bloch-sphere average for a
# Pauli-type channel).
#
# For a purely classical channel, Z-basis information could be retained while X-basis and Y-basis
# coherence should be lost. This would imply perfect fidelity on a single axis, 50/50 random agreement
# on the two others, and an entanglement-breaking bound of 2/3. If a Z-basis eigenstate were instead
# rotated by a quarter turn on each axis, Born rule implies sin(π/4) overlap on all 3 axes, implying 3/4
# fidelity, and this becomes the bound to beat with QEC codes to demonstrate coherence gain. (Choice of
# basis definition for X/Y/Z axes is arbitrary up to requirements of orthogonality and "right-hand rule.")
#
# Usage: python3 ace_3-repetition_bloch.py [shots] [module]
# module: optional Python module to import QrackBridge from (default: pyqrack)

import importlib
import math
import sys
from collections import Counter

from pyqrack import QrackSimulator, Pauli

LAYOUTS = {
    "seam parallel": (9, dict(long_range_rows=1, long_range_columns=3, is_torus=False), False, [3, 4, 5]),
    "seam perp. (middle)": (9, dict(long_range_rows=3, long_range_columns=1, is_torus=False), False, [3, 4, 5]),
    "seam perp. (across)": (9, dict(long_range_rows=3, long_range_columns=1, is_torus=False), True, [3, 4, 5]),
}
STATES = {
    "+z": (0, 0), "-z": (math.pi, 0),
    "+x": (math.pi / 2, 0), "-x": (math.pi / 2, math.pi),
    "+y": (math.pi / 2, math.pi / 2), "-y": (math.pi / 2, -math.pi / 2),
}

def cx(sim, a, b):
    sim.mcx([a], b)


def encode(sim, o, code, th, ph):
    a, b, c = code
    if o:
        sim.u(c, th, ph, 0)
        cx(sim, c, b)
    else:
        sim.u(b, th, ph, 0)
        cx(sim, b, c)
    cx(sim, b, a)
    for q in code:
        sim.h(q)


def decode(sim, code, th, ph):
    a, b, c = code
    for q in code:
        sim.h(q)
    cx(sim, b, c)
    cx(sim, a, b)


def expectation(make, n, o, code, th, ph, which):
    sim = make(n)
    encode(sim, o, code, th, ph)

    # Flush all buffers
    if hasattr(sim, "sim"):
        for s in sim.sim:
            s.are_factorized(list(range(1, s.num_qubits())), [0], True)
    else:
        sim.are_factorized(list(range(1, sim.num_qubits())), [0], True)

    decode(sim, code, th, ph)

    q = code[0]
    if which == "Y":
        sim.adjs(q)
    if which in "XY":
        sim.h(q)

    return 2 * sim.prob(q) - 1


def bloch(make, n, o, code, th, ph):
    return [expectation(make, n, o, code, th, ph, w) for w in "XYZ"]


def main():
    mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "pyqrack")
    for name, (n, kw, o, code) in LAYOUTS.items():
        ace = lambda m, kw=kw: mod.QrackAceBackend(m, **kw)
        exact = lambda m: QrackSimulator(m)
        # Print OpenCL banner
        _ = bloch(exact, n, o, code, 0, 0)
        print(f"{name}: {n} qubits {kw}, code {code}")
        print("IDEAL:")
        print(f"   {'input':14s} {'<X_L>':>7s} {'<Y_L>':>7s} {'<Z_L>':>7s}   F")
        axis_f = []
        for label, (th, ph) in STATES.items():
            r = bloch(exact, n, o, code, th, ph)
            r0 = bloch(exact, n, o, code, th, ph)
            f = 1 - sum((x - y) ** 2 for x, y in zip(r, r0))
            axis_f.append(f)
            print(f"   {label:14s} {r[0]:+7.3f} {r[1]:+7.3f} {r[2]:+7.3f}   {f:.3f}")
        print("APPROXIMATE (ACE):")
        print(f"   {'input':14s} {'<X_L>':>7s} {'<Y_L>':>7s} {'<Z_L>':>7s}   F")
        axis_f = []
        for label, (th, ph) in STATES.items():
            r = bloch(ace, n, o, code, th, ph)
            r0 = bloch(exact, n, o, code, th, ph)
            f = 1 - sum((x - y) ** 2 for x, y in zip(r, r0))
            axis_f.append(f)
            print(f"   {label:14s} {r[0]:+7.3f} {r[1]:+7.3f} {r[2]:+7.3f}   {f:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

