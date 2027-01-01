# Nearest-neighbor RCS: Automatic circuit elision
#
# By Dan Strano and (Anthropic) Claude.

import math
import random
import statistics
import sys
import time

from collections import Counter

import numpy as np
from pyqrack import QrackSimulator, QrackAceLiveBackend


def factor_width(width):
    col_len = math.floor(math.sqrt(width))
    while ((width // col_len) * col_len) != width:
        col_len -= 1
    row_len = width // col_len

    return (row_len, col_len)


def u(sim, q, th, ph, lm):
    sim.u(q, th, ph, lm)


def cx(sim, q1, q2):
    sim.mcx([q1], q2)


def cy(sim, q1, q2):
    sim.mcy([q1], q2)


def cz(sim, q1, q2):
    sim.mcz([q1], q2)


def acx(sim, q1, q2):
    sim.x(q1)
    sim.mcx([q1], q2)
    sim.x(q1)


def acy(sim, q1, q2):
    sim.x(q1)
    sim.mcy([q1], q2)
    sim.x(q1)


def acz(sim, q1, q2):
    sim.x(q1)
    sim.mcz([q1], q2)
    sim.x(q1)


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

    # Only sampled bitstrings have nonzero empirical probability, so work on
    # those indices alone instead of a dense 2^n array of counts.
    keys = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    patch = np.fromiter(counts.values(), dtype=np.float64, count=len(counts)) / shots

    # numer = sum_b ic[b] * (patch[b] - u_u); split so the patch term is sparse.
    numer = np.dot(ideal_centered[keys], patch) - u_u * ideal_centered.sum()
    hog_prob = patch[ideal[keys] > threshold].sum()

    return numer / denom, hog_prob


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def bench_qrack(width, depth, lrc=4, lrr=4, max_bonds=4, ace_qb=28, devs=[]):
    lcv_range = range(width)
    all_bits  = list(lcv_range)
    n_pow     = 1 << width
    shots     = 1 << min(13, width + 2)

    # Nearest-neighbor couplers:
    gateSequence = [0, 3, 2, 1, 2, 1, 0, 3]
    two_bit_gates = swap, pswap, mswap, nswap, iswap, iiswap, cx, cy, cz, acx, acy, acz

    row_len, col_len = factor_width(width)

    # -----------------------------------------------------------------------
    # Build circuit in Qiskit
    # -----------------------------------------------------------------------
    t_circ = time.perf_counter()
    qc = []

    for _ in range(depth):
        # Single-qubit gates
        layer = []
        for i in lcv_range:
            ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(2))
            # Keep it Haar-random towards the poles:
            th = math.acos(random.uniform(-1, 1))
            layer.append((u, i, th, ph, lm))

        # Help distribute across patches
        random.shuffle(layer)
        qc += layer

        # Nearest-neighbor couplers:
        ############################
        gate = gateSequence.pop(0)
        gateSequence.append(gate)
        layer = []
        for row in range(1, row_len, 2):
            for col in range(col_len):
                temp_row = row
                temp_col = col
                temp_row = temp_row + (1 if (gate & 2) else -1)
                temp_col = temp_col + (1 if (gate & 1) else 0)

                if temp_row < 0:
                    continue
                if temp_col < 0:
                    continue
                if temp_row >= row_len:
                    continue
                if temp_col >= col_len:
                    continue

                b1 = col * row_len + row
                b2 = temp_col * row_len + temp_row

                if (b1 >= width) or (b2 >= width):
                    continue

                g = random.choice(two_bit_gates)
                layer.append((g, b1, b2))

        # If the circuit exceeds "vanilla" ACE limits, we'll patch at random.
        random.shuffle(layer)
        qc += layer

    # -----------------------------------------------------------------------
    # Method: QrackAceLiveBackend
    # -----------------------------------------------------------------------
    t_circ_end = time.perf_counter()
    print(f"circuit_seconds: {t_circ_end - t_circ:.4f}")

    sim = QrackAceLiveBackend(width, long_range_columns=lrc, long_range_rows=lrr, max_bonds=max_bonds)
    if len(devs) > 0:
        for i, s in enumerate(sim.sim):
            s.set_device(devs[i % len(devs)])
    run_circuit(sim, qc)
    ace_counts = dict(Counter(sim.measure_shots(all_bits, shots)))
    
    t_ace = time.perf_counter()
    print(f"ace_seconds: {t_ace - t_circ_end:.4f}")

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
    print(f"ideal_seconds: {t_ideal - t_ace:.4f}")

    xeb_ace, hog_ace = calc_stats(ideal_probs, ace_counts, shots)

    return {
        "width":              width,
        "depth":              depth,
        "long_range_columns": lrc,
        "long_range_rows":    lrr,
        "xeb_ace":            xeb_ace,
        "hog_ace":            hog_ace,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        raise RuntimeError(
            "Usage: python3 nn_qab.py [width] [depth] "
            "[long_range_columns=4] [long_range_rows=4] "
            "[max_bonds=4] [ace_qb=28]"
        )
    width = int(sys.argv[1])
    depth = int(sys.argv[2])
    lrc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    lrr = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    max_bonds = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    ace_qb = int(sys.argv[6]) if len(sys.argv) > 6 else 28
    if width > ace_qb:
        print(f"Width ({width}) > ACE qb ({ace_qb}): Circuit will automatically 'greedily' patch.")
    devs = []
    if len(sys.argv) > 6:
        for i in range(6, len(sys.argv)):
            devs.append(int(sys.argv[6]))
    result = bench_qrack(width, depth, lrc, lrr, max_bonds, ace_qb, devs)
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
