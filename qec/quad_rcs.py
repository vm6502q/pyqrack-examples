# Mapped nearest-neighbor RCS on QrackBridgeQuadSimulator (Qiskit back end)
#
# By Dan Strano and (Anthropic) Claude.
#
# The circuit is nn_qb.py's: Haar-random single-qubit gates and random couplers, in the ABCDCDAB pattern, on a
# row_len x col_len torus. The back end maps it onto four bridged patches, and samples are scored by XEB and HOG against
# exact simulation, up to --ideal-max qubits. Past that, nothing is sampled by default, and the score is
# the bridge's own fidelity estimate, (the product of the weight kept by each truncation).
#
# XEB is not a fidelity for shallow circuits: compare it with fidelity_estimate.
#
# With no --width, this is the back end's full size for a 16 GB GPU. (Expect that to need 32 to 48 GB of host memory.)

import argparse
import math
import random
import sys
import time

import numpy as np

from pyqrack import QrackSimulator
from qiskit import QuantumCircuit, transpile
from qiskit.providers.qrack import ISwapDgGate, QrackBridgeQuadSimulator


def factor_width(width):
    col_len = math.floor(math.sqrt(width))
    while ((width // col_len) * col_len) != width:
        col_len -= 1
    return width // col_len, col_len


def swap_like(name):
    def f(qc, a, b):
        if name[0] == "z":
            qc.cz(a, b)
        kind = name.lstrip("z")
        if kind == "swap":
            qc.swap(a, b)
        elif kind == "iswap":
            qc.iswap(a, b)
        else:
            qc.append(ISwapDgGate(), [a, b])
    return f


GATES = [swap_like(x) for x in ("swap", "zswap", "ziswap", "zadjiswap", "iswap", "adjiswap")] + [
    lambda qc, a, b: qc.cx(a, b), lambda qc, a, b: qc.cy(a, b), lambda qc, a, b: qc.cz(a, b),
    lambda qc, a, b: qc.cx(a, b, ctrl_state=0), lambda qc, a, b: qc.cy(a, b, ctrl_state=0),
    lambda qc, a, b: qc.cz(a, b, ctrl_state=0),
]


def rcs_circuit(width, depth, rng):
    row_len, col_len = factor_width(width)
    if col_len < 2:
        raise ValueError(f"Width {width} has no 2D grid. Use a composite width.")
    qc, pattern = QuantumCircuit(width), [0, 3, 2, 1, 2, 1, 0, 3]
    for d in range(depth):
        for q in range(width):
            qc.u(math.acos(rng.uniform(-1, 1)), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), q)
        gate, used = pattern[d % 8], set()
        for row in range(1, row_len, 2):
            for col in range(col_len):
                r = (row + (1 if gate & 2 else -1)) % row_len
                c = (col + (1 if gate & 1 else 0)) % col_len
                a, b = col * row_len + row, c * row_len + r
                if a != b and not used & {a, b}:
                    used |= {a, b}
                    rng.choice(GATES)(qc, a, b)
    return qc


def score(ideal, samples):
    # XEB and heavy-output rate, as in nn_qb.py
    mean = ideal.mean()
    centered = ideal - mean
    xeb = (ideal[samples].mean() - mean) / np.dot(centered, centered)
    return xeb, float(np.mean(ideal[samples] > np.median(ideal)))


def ideal_probs(qc):
    sim = QrackSimulator(qc.num_qubits)
    basis = ["u", "x", "y", "z", "h", "s", "sdg", "cx", "cy", "cz", "swap", "iswap"]
    sim.run_qiskit_circuit(transpile(qc, basis_gates=basis, optimization_level=0), shots=0)
    return np.asarray(sim.out_probs(), dtype=np.float64)


def main():
    p = argparse.ArgumentParser(description="Mapped nearest-neighbor RCS on four bridged patches")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--max-bonds", type=int, default=4)
    p.add_argument("--patch-qubits", type=int, default=28, help="largest patch, with its bonds (28: 2 GiB each)")
    p.add_argument("--wrap", type=int, default=None, help="1: torus, 0: open chain (default: the back end's)")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--shots", type=int, default=None, help="default: 8192 if scored against the ideal, or else 0")
    p.add_argument("--ideal-max", type=int, default=28)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-map", action="store_true", help="contiguous patches, and couplers exactly as given")
    p.add_argument("--code", default=None, help="four, steane, or shor")
    o = p.parse_args()

    fields = {"max_bonds": o.max_bonds, "patch_qubits": o.patch_qubits, "n_qubits": o.width, "auto_map": not o.no_map}
    if o.wrap is not None:
        fields["wrap"] = bool(o.wrap)
    backend = QrackBridgeQuadSimulator(**fields)
    width, rng = backend.num_qubits, random.Random(o.seed)
    print(f"{width} qubits {factor_width(width)}, depth {o.depth}, 4 patches, max_bonds={o.max_bonds}, "
          f"wrap={backend.options.wrap}")
    shots = o.shots if o.shots is not None else (8192 if width <= o.ideal_max else 0)
    for t in range(o.trials):
        qc = rcs_circuit(width, o.depth, rng)
        run = qc.copy()
        run.measure_all()
        start = time.perf_counter()
        result = backend.run(run, shots=shots, memory=True).result().results[0]
        line = {"seconds": round(time.perf_counter() - start, 2)}
        if shots and width <= o.ideal_max:
            samples = np.array([int(x, 16) for x in result.data.memory], dtype=np.int64)
            line["xeb"], line["hog"] = (round(float(x), 4) for x in score(ideal_probs(qc), samples))
        meta = result.metadata
        line.update({k: meta[k] for k in (
            "fidelity_estimate", "peak_patch_qubits", "truncations", "bridged_gates", "bridged_cost", "relabeled_swaps", "postponed_gates"
        ) if k in meta})
        print(f"trial {t}: {line}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
