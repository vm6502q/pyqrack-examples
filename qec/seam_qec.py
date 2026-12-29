# Error correction on QrackBridge seams, with saturated bonds
#
# By (Anthropic) Claude and Dan Strano.
#
# Two logical qubits get a logical CNOT every cycle (plus random logical H and S), while random bulk circuits keep the
# bonds of a 3-patch chain saturated. Every seam gate is truncated eagerly to max_bonds.
#
# Truncating a cut is an operator that acts on ONE side of it. So a code can undo it if the qubits it has on that side
# hold no logical information. Here, each Steane [[7,1,3]] block is split 2|3|2 over the patches so that no patch holds a
# logical operator: either outer pair is a located, correctable error. Logical gates are transversal, and every
# physical pair of the logical CNOT is inside one patch: only syndrome checks cross the seams.
#
# Arms:
#   direct     bare qubits in patches 0 and 1, CNOT straight across the seam
#   teleport   the same, but the CNOT goes through a fresh Bell pair on one spare qubit per patch
#   home       bare qubits that both live in patch 1 (control: nothing logical ever crosses a seam)
#   seam-raw   straddling code, no syndrome rounds
#   seam-qec   straddling code, with measured syndromes and located correction every cycle
#
# "sever" (seam-raw and seam-qec): each cycle also truncates the code's bonds at one cut to ZERO, alternating cuts. The
# outer pair of each block is maximally mixed, so any basis is a Schmidt basis, and measuring it is that truncation.
#
# Logical fidelity is with the exact 2-qubit logical state, from Pauli expectation values of logical operators. (These
# are for scoring only: the corrections use nothing but measured syndromes, and the known location of the cut.)

import cmath
import itertools
import math
import random
import sys
import time

import numpy as np
from pyqrack import Pauli, QrackBridge

CHECKS = [[3, 4, 5, 6], [1, 2, 5, 6], [0, 2, 4, 6]]  # both X and Z; syndrome bits spell (qubit index + 1)
SPLIT = [[0, 1], [2, 4, 6], [3, 5]]                   # code qubits in each patch
PAULI = [Pauli.PauliI, Pauli.PauliX, Pauli.PauliY, Pauli.PauliZ]
MATRIX = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
ARMS = ("direct", "teleport", "home", "seam-raw", "seam-qec")


class Trial:
    def __init__(self, arm, width, max_bonds, seed):
        self.arm, self.is_code = arm, arm.startswith("seam")
        self.rng = random.Random(seed)
        self.sim = QrackBridge(3 * width, max_bonds=max_bonds, patches=3, seed=seed + 1)
        self.fired = 0
        free = [list(range(p * width, (p + 1) * width)) for p in range(3)]
        if self.is_code:
            self.logical = [[0] * 7, [0] * 7]
            for block in self.logical:
                for p in range(3):
                    for i in SPLIT[p]:
                        block[i] = free[p].pop(0)
        else:
            self.logical = [[free[1 if arm == "home" else 0].pop(0)], [free[1].pop(0)]]
        self.spare = [f.pop(0) for f in free]
        # Every arm gets the same bulk size.
        self.bulk = [f[-(width - (7 if p == 1 else 5)):] for p, f in enumerate(free)]
        self.ideal = np.array([1, 0, 0, 0], dtype=complex)

    # --- workload -------------------------------------------------------------

    def haar_u(self, q):
        self.sim.u(q, math.acos(self.rng.uniform(-1, 1)), *(self.rng.uniform(-math.pi, math.pi) for _ in range(2)))

    def bulk_layer(self, seam):
        for p in (seam, seam + 1):
            for q in self.bulk[p]:
                self.haar_u(q)
            order = self.rng.sample(self.bulk[p], len(self.bulk[p]))
            for a, b in zip(order[::2], order[1::2]):
                self.sim.cx(a, b)
        self.sim.cx(self.rng.choice(self.bulk[seam]), self.rng.choice(self.bulk[seam + 1]))

    # --- logical qubits ---------------------------------------------------------

    def track(self, m, k):
        self.ideal = (np.kron(np.eye(2), m) if k == 0 else np.kron(m, np.eye(2))) @ self.ideal

    def prepare(self, rng):
        s = self.sim
        for k, q in enumerate(self.logical):
            th, ph = math.acos(rng.uniform(-1, 1)), rng.uniform(-math.pi, math.pi)
            s.u(q[2] if self.is_code else q[0], th, ph, 0.0)
            c, d, e = math.cos(th / 2), math.sin(th / 2), cmath.exp(1j * ph)
            self.track(np.array([[c, -d], [e * d, e * c]]), k)
            if self.is_code:
                with s.deferred():
                    for x in (4, 5):
                        s.cx(q[2], q[x])
                    for lead, check in zip((3, 1, 0), CHECKS):
                        s.h(q[lead])
                        for x in check:
                            if x != lead:
                                s.cx(q[lead], q[x])

    def logical_layer(self, rng):
        s = self.sim
        for k, block in enumerate(self.logical):
            if rng.random() < 0.5:
                for q in block:
                    s.h(q)
                self.track(np.array([[1, 1], [1, -1]]) / math.sqrt(2), k)
            if rng.random() < 0.5:
                for q in block:
                    (s.adjs if self.is_code else s.s)(q)  # (transversal S^-1 is logical S)
                self.track(np.diag([1, 1j]), k)
        if self.arm == "teleport":
            self.teleported_cnot()
        else:
            for a, b in zip(*self.logical):
                s.cx(a, b)
        self.ideal = self.ideal[[0, 3, 2, 1]]

    def teleported_cnot(self):
        s, (a, b), (c,), (t,) = self.sim, self.spare[:2], *self.logical
        s.h(a)
        s.cx(a, b)  # the only gate that crosses the seam
        s.cx(c, a)
        if s.m(a):
            s.x(a)
            s.x(b)
        s.cx(b, t)
        s.h(b)
        if s.m(b):
            s.x(b)
            s.z(c)

    # --- damage and correction ----------------------------------------------------

    def sever(self, seam):
        """Truncate the code's own bonds at this cut to zero."""
        for block in self.logical:
            for i in SPLIT[0 if seam == 0 else 2]:
                self.sim.m(block[i])

    def syndrome(self, block, basis):
        s, a, v = self.sim, self.spare[1], 0
        for check in CHECKS:
            if basis == "X":
                s.h(a)
                for i in check:
                    s.cx(a, block[i])
                s.h(a)
            else:
                for i in check:
                    s.cx(block[i], a)
            bit = s.m(a)
            if bit:
                s.x(a)
            v = 2 * v + bit
        return v

    def correct(self, seam, max_rounds=4):
        # The error is on the outer pair next to the truncated cut, so 2-qubit errors are correctable, too.
        table = {}
        for r in range(3):
            for subset in itertools.combinations(SPLIT[0 if seam == 0 else 2], r):
                v = 0
                for i in subset:
                    v ^= i + 1
                table[v] = subset
        for block in self.logical:
            for _ in range(max_rounds):
                is_clean = True
                for basis in "ZX":
                    v = self.syndrome(block, basis)
                    if v:
                        is_clean = False
                        self.fired += 1
                        for i in table.get(v, (v - 1,)):
                            (self.sim.x if basis == "Z" else self.sim.z)(block[i])
                if is_clean:
                    break

    # --- score -----------------------------------------------------------------------

    def fidelity(self):
        f = 1.0
        for i, j in itertools.product(range(4), repeat=2):
            e = np.vdot(self.ideal, np.kron(MATRIX[j], MATRIX[i]) @ self.ideal).real
            if (i == j == 0) or abs(e) < 1e-9:
                continue
            qubits, paulis = [], []
            for block, k in zip(self.logical, (i, j)):
                if k:
                    qubits += block
                    paulis += [PAULI[k]] * len(block)
                    if self.is_code and k == 2:
                        e = -e  # Y on all 7 qubits is -Y_L
            f += e * self.sim.pauli_expectation(qubits, paulis)
        return f / 4


def run(arm, width, max_bonds, cycles, burn_in, seed, is_severed):
    t, rng = Trial(arm, width, max_bonds, seed), random.Random(seed + 7919)
    for _ in range(burn_in):
        t.bulk_layer(0)
        t.bulk_layer(1)
    t.prepare(rng)
    trace = [(t.fidelity(),) * 2]
    for c in range(cycles):
        seam = c & 1
        t.bulk_layer(seam)
        t.logical_layer(rng)
        if is_severed and t.is_code:
            t.sever(seam)
        before = t.fidelity()
        if arm == "seam-qec":
            t.correct(seam)
        trace.append((before, t.fidelity()))
    return trace, t


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 seam_qec.py [max_bonds=5] [cycles=6] [trials=3] [sever=1] [patch_width=9] [burn_in=5]")
        return 0
    args = [int(x) for x in sys.argv[1:]]
    max_bonds, cycles, trials, sever, width, burn_in = args + [5, 6, 3, 1, 9, 5][len(args):]
    if width < 9:
        raise ValueError("patch_width must be at least 9 (6 code qubits, 1 spare and 2 bulk qubits in the middle patch).")
    print(f"3 patches of {width}, max_bonds={max_bonds}, {trials} trials, code bonds severed each cycle: {bool(sever)}")
    print("Mean logical fidelity: initial, then before>after correction in each cycle")
    for arm in ARMS:
        start, traces, fired, truncations = time.perf_counter(), [], 0, 0
        for seed in range(trials):
            trace, t = run(arm, width, max_bonds, cycles, burn_in, seed, sever)
            traces.append(trace)
            fired += t.fired
            truncations += t.sim.truncations
        mean = np.mean(traces, axis=0)
        cells = " ".join((f"{a:.3f}>{b:.3f}" if arm == "seam-qec" else f"{b:.3f}") for a, b in mean[1:])
        print(f"{arm:9s} {mean[0][0]:.3f} | {cells} | syndromes/cycle {fired / (trials * cycles):.1f}, "
              f"truncations {truncations / trials:.0f}, bonds {t.sim.bond}, {time.perf_counter() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
