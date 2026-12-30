# RCS on QrackBridgeQuadSimulator with single-qubit interfaces, with and without error correction on them
#
# By Dan Strano and (Anthropic) Claude.
#
# Four patches, all-to-all inside, joined only by one coupler per seam, from the last qubit of each patch to the first of
# the next. Layers alternate: a random matching inside of every patch, and then every seam coupler at once.
#
# Arms:
#   bare        no code
#   bare-mem    no code, with the qubits that the code would have used in each patch spent on bonds, instead
#   coded       encoded interface qubits, no correction
#   corrected   encoded interface qubits, with syndrome measurement and correction after every seam coupler
#
# Score: fidelity with the exact state. For "bare" arms, it is the overlap. For coded arms, it is direct fidelity
# estimation: Paulis are drawn with probability <P>^2 / 2^n, and the mean of <P>_bridge / <P>_exact is unbiased.

import argparse
import math
import random
import time

import numpy as np

from pyqrack import Pauli
from qiskit import QuantumCircuit
from qiskit.providers.qrack import QrackBridgeQuadSimulator
from qiskit.quantum_info import Statevector

COUPLERS = "swap", "zswap", "iswap", "ziswap", "cx", "cy", "cz"


def coupler(qc, name, a, b):
    if name[0] == "z":
        qc.cz(a, b)
        name = name[1:]
    getattr(qc, name)(a, b)


def u_layer(qc, rng):
    for q in range(qc.num_qubits):
        qc.u(math.acos(rng.uniform(-1, 1)), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), q)


def seam_circuit(n, depth, wrap, rng):
    w, qc = n // 4, QuantumCircuit(n)
    parts = [list(range(p * w, (p + 1) * w)) for p in range(4)]
    for d in range(depth):
        u_layer(qc, rng)
        pairs = [(parts[p][-1], parts[(p + 1) % 4][0]) for p in range(4 if wrap else 3)] if d & 1 else []
        busy = {q for x in pairs for q in x}
        for part in parts:
            free = [q for q in part if q not in busy]
            rng.shuffle(free)
            pairs += zip(free[::2], free[1::2])
        for a, b in pairs:
            coupler(qc, rng.choice(COUPLERS if a // w == b // w else COUPLERS[4:]), a, b)
    u_layer(qc, rng)
    return qc


def wht(a):
    a, h = a.copy().reshape(-1), 1
    while h < len(a):
        a = a.reshape(-1, 2, h)
        a = np.stack((a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]), axis=1).reshape(-1)
        h *= 2
    return a


def draw_paulis(psi, count, rng):
    """(x mask, z mask, <P>) with probability <P>^2 / 2^n"""
    n, p, idx = len(psi), np.abs(psi) ** 2, np.arange(len(psi))
    px = np.maximum(wht(wht(p) ** 2) / n, 0)
    for x in rng.choice(n, size=count, p=px / px.sum()):
        f = wht(np.conj(psi[idx ^ x]) * psi)
        pz = np.abs(f) ** 2
        z = rng.choice(n, p=pz / pz.sum())
        yield int(x), int(z), (f[z] * 1j ** (int(x & z).bit_count())).real


def coded_fidelity(coded, slot, psi, count, rng):
    table = {(1, 0): Pauli.PauliX, (1, 1): Pauli.PauliY, (0, 1): Pauli.PauliZ}
    ratio = []
    for x, z, exact in draw_paulis(psi, count, rng):
        qs = [q for q in range(len(slot)) if ((x | z) >> q) & 1]
        got = coded.pauli_expectation(
            [slot[q] for q in qs], [table[(x >> q) & 1, (z >> q) & 1] for q in qs]) if qs else 1.0
        ratio.append(got / exact)
    return float(np.mean(ratio)), float(np.std(ratio) / math.sqrt(count))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=16, help="circuit qubits (a multiple of 4)")
    p.add_argument("--depths", default="4,8,12")
    p.add_argument("--max-bonds", type=int, default=4)
    p.add_argument("--code", default="four", help="four, steane or shor")
    p.add_argument("--wrap", type=int, default=0, help="1: torus, 0: open chain")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--samples", type=int, default=200, help="Paulis per fidelity estimate")
    p.add_argument("--arms", default="bare,bare-mem,coded,corrected")
    p.add_argument("--gpu", action="store_true")
    o = p.parse_args()
    wrap = bool(o.wrap)
    print(f"{o.width} qubits, 4 patches, max_bonds={o.max_bonds}, code={o.code}, {'torus' if wrap else 'chain'}")
    for depth in map(int, o.depths.split(",")):
        for arm in o.arms.split(","):
            fid, err, start, meta = [], [], time.perf_counter(), {}
            for seed in range(o.trials):
                qc = seam_circuit(o.width, depth, wrap, random.Random(seed))
                psi, is_coded = Statevector(qc).data, not arm.startswith("bare")
                fields = dict(n_qubits=o.width, patch_qubits=40, max_bonds=o.max_bonds, wrap=wrap, is_gpu=o.gpu, seed=seed)
                probe = QrackBridgeQuadSimulator(**{**fields, "seam_code": o.code})
                if arm == "bare-mem":
                    fields["max_bonds"] += probe._seam_overhead(probe.options) // 2
                if is_coded:
                    fields.update(seam_code=o.code, seam_correct=arm == "corrected")
                backend, keep = QrackBridgeQuadSimulator(**fields), []
                make = backend._make_bridge
                backend._make_bridge = lambda *a: keep.append(make(*a)) or keep[-1]
                if not is_coded:
                    backend.set_options(auto_map=False)
                meta = backend.run(qc, shots=0).result().results[0].metadata
                if is_coded:
                    coded, slot, late = backend._last_coded
                    assert not late
                    f, e = coded_fidelity(coded, slot, psi, o.samples, np.random.default_rng(seed))
                    err.append(e)
                else:
                    ket = keep[0].out_ket()
                    f = abs(np.vdot(psi, ket)) ** 2 / np.vdot(ket, ket).real
                fid.append(f)
            print(f"depth {depth:2d} {arm:9s} F = {np.mean(fid):.4f} +/- {np.std(fid) / math.sqrt(len(fid)):.4f} "
                  f"| each {np.round(fid, 3)} | widest patch {meta['peak_patch_qubits']}, corrections "
                  f"{meta.get('seam_corrections', '-')}, {(time.perf_counter() - start) / o.trials:.1f}s/trial", flush=True)


if __name__ == "__main__":
    main()
