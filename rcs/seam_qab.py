# Native-topology RCS: QrackShorSeamBackend (tiled patches joined by one Shor 9-qubit code per seam)
#
# By Dan Strano and (Anthropic) Claude.
#
# Circuit protocol (makes maximal, fair use of this topology's natural connectivity):
#   every layer = Haar-random U3 on every qubit, then one layer of random 2-qubit couplers:
#   * each seam qubit couples to a random free bulk qubit of ONE of the two patches it joins, alternating sides
#     layer by layer (even layers: home patch, odd layers: neighbor patch), so each seam serves both patches equally;
#   * the remaining bulk qubits of each patch are paired at random (intra-patch connectivity is full);
#   * each coupler is a random gate from the same 12-gate set as nn_qab.py; the layer is shuffled.
# XEB and HOG are computed against QrackSimulator's ideal probabilities (greedily patched past ace_qb qubits).
#
# Note: QrackShorSeamBackend (like QrackAceBackend) makes its cross-patch "shadow" decisions once per prepared state,
# so all shots of one preparation share them. "preparations" > 1 re-runs the circuit that many times and splits the
# shots between them (default 1, the same protocol as the other scripts here).

import math
import random
import sys
import time

from collections import Counter

import numpy as np
from pyqrack import QrackSimulator, QrackShorSeamBackend


def u(sim, q, th, ph, lm):
    sim.u(q, th, ph, lm)


def cx(sim, q1, q2):
    sim.mcx([q1], q2)


def cy(sim, q1, q2):
    sim.mcy([q1], q2)


def cz(sim, q1, q2):
    sim.mcz([q1], q2)


def acx(sim, q1, q2):
    sim.macx([q1], q2)


def acy(sim, q1, q2):
    sim.macy([q1], q2)


def acz(sim, q1, q2):
    sim.macz([q1], q2)


def swap(sim, q1, q2):
    sim.swap(q1, q2)


def iswap(sim, q1, q2):
    sim.iswap(q1, q2)


def iiswap(sim, q1, q2):
    sim.adjiswap(q1, q2)


def pswap(sim, q1, q2):
    sim.mcz([q1], q2)
    sim.swap(q1, q2)


def mswap(sim, q1, q2):
    sim.mcz([q1], q2)
    sim.iswap(q1, q2)


def nswap(sim, q1, q2):
    sim.mcz([q1], q2)
    sim.adjiswap(q1, q2)


TWO_BIT_GATES = swap, pswap, mswap, nswap, iswap, iiswap, cx, cy, cz, acx, acy, acz


def run_circuit(sim, circ):
    for g in circ:
        g[0](sim, *g[1:])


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
# Circuit generation
# ---------------------------------------------------------------------------

def native_circuit(layout, depth):
    """layout: a QrackShorSeamBackend (only its topology is read)."""
    width = layout.num_qubits()
    n_patches = layout.num_patches()
    bulk = layout.bulk_qubits
    seams = layout.get_seams()
    patch_bulk = [list(range(p * bulk, (p + 1) * bulk)) for p in range(n_patches)]

    qc = []
    for d in range(depth):
        # Single-qubit gates
        for i in range(width):
            ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(2))
            # Keep it Haar-random towards the poles:
            th = math.acos(random.uniform(-1, 1))
            qc.append((u, i, th, ph, lm))

        layer = []
        free = [pb.copy() for pb in patch_bulk]
        for f in free:
            random.shuffle(f)

        # Seam couplers: alternate toward each patch the seam joins
        seam_order = list(range(len(seams)))
        random.shuffle(seam_order)
        for k in seam_order:
            home, nbr, _ = seams[k]
            side = home if (d % 2 == 0) else nbr
            if not free[side]:
                continue  # every bulk qubit of that patch already coupled this layer
            partner = free[side].pop()
            s = n_patches * bulk + k
            pair = (s, partner) if random.random() < 0.5 else (partner, s)
            layer.append((random.choice(TWO_BIT_GATES), *pair))

        # Intra-patch couplers: full connectivity, random pairing of what's left
        for f in free:
            while len(f) > 1:
                layer.append((random.choice(TWO_BIT_GATES), f.pop(), f.pop()))

        random.shuffle(layer)
        qc += layer

    return qc


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def bench_qrack(patch_grid, bulk_qubits, depth, is_torus=True, ace_qb=28, preparations=1, shots=None):
    layout = QrackShorSeamBackend(patch_grid, bulk_qubits=bulk_qubits, is_torus=is_torus, is_gpu=False)
    width = layout.num_qubits()
    all_bits = list(range(width))
    if shots is None:
        shots = 1 << min(13, width + 2)
    print(f"width: {width} ({layout.num_patches()} patches x {bulk_qubits} bulk + {len(layout.get_seams())} seams)")
    print(f"seams (home, neighbor, axis): {layout.get_seams()}")

    t_circ = time.perf_counter()
    qc = native_circuit(layout, depth)
    layout = None
    t_circ_end = time.perf_counter()
    print(f"circuit_seconds: {t_circ_end - t_circ:.4f}")

    # -----------------------------------------------------------------------
    # Method: QrackShorSeamBackend
    # -----------------------------------------------------------------------
    counts = Counter()
    per_prep = [shots // preparations + (1 if i < shots % preparations else 0) for i in range(preparations)]
    for s in per_prep:
        sim = QrackShorSeamBackend(patch_grid, bulk_qubits=bulk_qubits, is_torus=is_torus)
        run_circuit(sim, qc)
        counts.update(sim.measure_shots(all_bits, s))
        del sim
    seam_counts = dict(counts)

    t_seam = time.perf_counter()
    print(f"seam_seconds: {t_seam - t_circ_end:.4f}")

    # -----------------------------------------------------------------------
    # Ideal (or patched) ground truth via QrackSimulator
    # -----------------------------------------------------------------------
    sim_ideal = QrackSimulator(width)
    # "Greedy" patching happens automatically.
    sim_ideal.set_ace_max_qb(ace_qb)
    run_circuit(sim_ideal, qc)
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
            "Usage: python3 seam_qab.py [patch_grid, e.g. 2x2] [bulk_qubits] [depth] "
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
