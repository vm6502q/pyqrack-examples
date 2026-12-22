# Fully-connected RCS, transpiled onto QrackShorSeamBackend's topology: a universal baseline
#
# By Dan Strano and (Anthropic) Claude.
#
# Same circuit protocol as fc_qiskit_qab.py (Haar-random U3 on every qubit, then CX on a random perfect matching of
# ALL qubits, per layer), transpiled by Qiskit (optimization_level=3) against ShorSeamQasmSimulator's target, whose
# coupling map holds only couplers with a real gate in some patch (no shadow-only cross-patch pairs). The ideal is
# computed from the transpiled circuit, so the compared bitstrings are physical-qubit outcomes either way.
#
# Note: as in seam_qab.py, "preparations" > 1 re-runs the circuit that many times, splitting the shots, since cross-
# patch shadow decisions are made once per prepared state.

import math
import random
import sys
import time

from collections import Counter

import numpy as np
from pyqrack import QrackSimulator
from qiskit import QuantumCircuit, transpile
from qiskit.providers.qrack.backends import ShorSeamQasmSimulator


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def calc_stats(ideal_probs, counts, shots):
    ideal = np.asarray(ideal_probs, dtype=np.float64)
    threshold = np.median(ideal)
    u_u = ideal.mean()
    ideal_centered = ideal - u_u
    denom = np.dot(ideal_centered, ideal_centered)

    keys = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    patch = np.fromiter(counts.values(), dtype=np.float64, count=len(counts)) / shots

    numer = np.dot(ideal_centered[keys], patch) - u_u * ideal_centered.sum()
    hog_prob = patch[ideal[keys] > threshold].sum()

    return numer / denom, hog_prob


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def bench_qrack(patch_grid, bulk_qubits, depth, is_torus=True, ace_qb=28, preparations=1, shots=None):
    sim = ShorSeamQasmSimulator(patch_grid=patch_grid, bulk_qubits=bulk_qubits, is_torus=is_torus)
    width = sim.num_qubits
    all_bits = list(range(width))
    if shots is None:
        shots = 1 << min(13, width + 2)
    print(f"width: {width} ({len(sim.get_seams())} seams), couplers: {len(sim.get_logical_coupling_map())}")

    # -----------------------------------------------------------------------
    # Build circuit in Qiskit
    # -----------------------------------------------------------------------
    t_circ = time.perf_counter()
    qc = QuantumCircuit(width)

    for _ in range(depth):
        # Single-qubit gates
        for i in all_bits:
            ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(2))
            # Keep it Haar-random towards the poles:
            th = math.acos(random.uniform(-1, 1))
            qc.u(th, ph, lm, i)

        # 2-qubit couplers (fully connected)
        unused_bits = all_bits.copy()
        random.shuffle(unused_bits)
        while len(unused_bits) > 1:
            c = unused_bits.pop()
            t = unused_bits.pop()
            qc.cx(c, t)

    logical_2q = qc.count_ops().get("cx", 0)
    qc = transpile(qc, target=sim.target, optimization_level=3)
    ops = qc.count_ops()
    physical_2q = sum(ops.get(g, 0) for g in ("cx", "cy", "cz", "swap", "iswap"))

    t_trans = time.perf_counter()
    print(f"transpile_seconds: {t_trans - t_circ:.4f}")
    print(f"two_qubit_gates: logical {logical_2q} -> transpiled {physical_2q} {dict((k, v) for k, v in ops.items() if k in ('cx', 'cy', 'cz', 'swap', 'iswap'))}")

    # -----------------------------------------------------------------------
    # Method: ShorSeamQasmSimulator (QrackShorSeamBackend)
    # -----------------------------------------------------------------------
    qcm = qc.copy()
    qcm.measure_all()
    seam_counts = Counter()
    per_prep = [shots // preparations + (1 if i < shots % preparations else 0) for i in range(preparations)]
    for s in per_prep:
        for k, v in sim.run(qcm, shots=s).result().get_counts().items():
            seam_counts[int(k, 2)] += v
    seam_counts = dict(seam_counts)

    t_seam = time.perf_counter()
    print(f"seam_seconds: {t_seam - t_trans:.4f}")

    # -----------------------------------------------------------------------
    # Ideal ground truth via QrackSimulator
    # -----------------------------------------------------------------------
    sim_ideal = QrackSimulator(width)
    sim_ideal.set_ace_max_qb(ace_qb)
    sim_ideal.run_qiskit_circuit(qc, shots=0)
    ideal_probs = np.asarray(sim_ideal.out_probs(), dtype=np.float64)
    del sim_ideal

    t_ideal = time.perf_counter()
    print(f"ideal_seconds: {t_ideal - t_seam:.4f}")

    xeb, hog = calc_stats(ideal_probs, seam_counts, shots)

    return {
        "patch_grid":   "x".join(str(d) for d in patch_grid),
        "bulk_qubits":  bulk_qubits,
        "width":        width,
        "depth":        depth,
        "is_torus":     is_torus,
        "preparations": preparations,
        "shots":        shots,
        "xeb_seam":     xeb,
        "hog_seam":     hog,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_grid(s):
    return tuple(int(x) for x in s.lower().split("x"))


def main():
    if len(sys.argv) < 4:
        raise RuntimeError(
            "Usage: python3 seam_fc_qiskit_qab.py [patch_grid, e.g. 2x2] [bulk_qubits] [depth] "
            "[is_torus=1] [ace_qb=28] [preparations=1] [shots=2^min(13,width+2)]"
        )
    patch_grid = parse_grid(sys.argv[1])
    bulk_qubits = int(sys.argv[2])
    depth = int(sys.argv[3])
    is_torus = (sys.argv[4] not in ("0", "False", "false")) if len(sys.argv) > 4 else True
    ace_qb = int(sys.argv[5]) if len(sys.argv) > 5 else 28
    preparations = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    shots = int(sys.argv[7]) if len(sys.argv) > 7 else None
    result = bench_qrack(patch_grid, bulk_qubits, depth, is_torus, ace_qb, preparations, shots)
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
