# Single-qubit-seam RCS: all-to-all patches, joined only by their first/last qubits
#
# By Dan Strano and (Anthropic) Claude.
#
# Coupling map: any pair inside a QrackBridge patch, plus one coupler per seam, from the last qubit of each patch to the
# first qubit of the next. Layers alternate between
#   - "mixing" layers: a random perfect matching of every patch (which is how connector qubits meet the rest), and
#   - "seam" layers: every seam coupler at once, with the remaining qubits of each patch matched at random.
# The patches are an open chain by default. wrap=1 also joins the last to the first (3+ patches), but a ring's cost climbs
# far faster with max_bonds: keep it to about 4.
# No routing (swap) gates are added for the coupling map; swap-like gates are only among the random couplers.

import math
import random
import sys
import time

from collections import Counter

import numpy as np
from pyqrack import QrackSimulator, QrackBridge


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
# Coupling map
# ---------------------------------------------------------------------------

def patch_layout(width, patches):
    """Contiguous blocks, as QrackBridge makes them (the last width % patches get one extra qubit)."""
    base, rem = divmod(width, patches)
    parts, start = [], 0
    for p in range(patches):
        size = base + (1 if p >= patches - rem else 0)
        parts.append(list(range(start, start + size)))
        start += size

    return parts


def seam_couplers(parts, wrap):
    """(last qubit of a patch, first qubit of the next), closing the ring if asked (3+ patches, as QrackBridge)."""
    seams = [(parts[p][-1], parts[p + 1][0]) for p in range(len(parts) - 1)]
    if wrap and len(parts) > 2:
        seams.append((parts[-1][-1], parts[0][0]))

    return seams


def coupler_layer(parts, seams, is_seam_layer):
    pairs = list(seams) if is_seam_layer else []
    busy = {q for pair in pairs for q in pair}
    for part in parts:
        free = [q for q in part if q not in busy]
        random.shuffle(free)
        # (With an odd number of free qubits, one idles.)
        pairs += list(zip(free[::2], free[1::2]))
    random.shuffle(pairs)

    layer = []
    for a, b in pairs:
        # Random direction: it matters to controlled gates.
        if random.random() < 0.5:
            a, b = b, a
        layer.append((random.choice(TWO_BIT_GATES), a, b))

    return layer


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

def bench_qrack(width, depth, patches=2, max_bonds=8, ace_qb=28, wrap=False):
    all_bits = list(range(width))
    shots    = 1 << min(13, width + 2)

    parts = patch_layout(width, patches)
    if len(parts[0]) < 3:
        raise ValueError("Each patch needs at least 3 qubits (2 connectors and an interior).")
    wrap  = wrap and patches > 2
    seams = seam_couplers(parts, wrap)
    print(f"patches: {[len(p) for p in parts]}, seam couplers: {seams}")

    # -----------------------------------------------------------------------
    # Build circuit
    # -----------------------------------------------------------------------
    t_circ = time.perf_counter()
    qc = []
    for d in range(depth):
        # Single-qubit gates
        for i in all_bits:
            ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(2))
            # Keep it Haar-random towards the poles:
            th = math.acos(random.uniform(-1, 1))
            qc.append((u, i, th, ph, lm))
        # Mixing layers are even, and seam layers are odd.
        qc += coupler_layer(parts, seams, (d & 1) == 1)

    # -----------------------------------------------------------------------
    # Method: QrackBridge
    # -----------------------------------------------------------------------
    t_circ_end = time.perf_counter()
    print(f"circuit_seconds: {t_circ_end - t_circ:.4f}")

    sim = QrackBridge(width, max_bonds=max_bonds, patches=patches, wrap=wrap)
    run_circuit(sim, qc)
    bridge_counts = dict(Counter(sim.measure_shots(all_bits, shots)))

    t_bridge = time.perf_counter()
    print(f"bridge_seconds: {t_bridge - t_circ_end:.4f}")

    # Read the bridge's own statistics, then free it before the ideal simulation.
    bridge_stats = {
        # Bond qubits per cut at the end, and the widest that any cut got before truncation
        "bonds":                sim.bond,
        "peak_bonds":           sim.peak_bonds,
        # Widest patch engine, including its bond qubits: 2^this amplitudes is the footprint to watch.
        "peak_patch_qubits":    sim.peak_patch_qubits,
        "truncations":          sim.truncations,
        "bond_weight_retained": sim.fidelity_estimate,
    }
    del sim

    # -----------------------------------------------------------------------
    # Ideal (or patched) ground truth via QrackSimulator
    # -----------------------------------------------------------------------
    t_ideal_start = time.perf_counter()
    sim_ideal = QrackSimulator(width)
    # "Greedy" patching happens automatically.
    sim_ideal.set_ace_max_qb(ace_qb)
    run_circuit(sim_ideal, qc)
    ideal_probs = np.asarray(sim_ideal.out_probs(), dtype=np.float64)
    del sim_ideal
    print(f"ideal_seconds: {time.perf_counter() - t_ideal_start:.4f}")

    xeb, hog = calc_stats(ideal_probs, bridge_counts, shots)

    return {
        "width":     width,
        "depth":     depth,
        "patches":   patches,
        "max_bonds": max_bonds,
        "wrap":      wrap,
        "xeb":       xeb,
        "hog":       hog,
        **bridge_stats,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        raise RuntimeError(
            "Usage: python3 seam_qb.py [width] [depth] [patches=2] [max_bonds=8] [ace_qb=28] [wrap=0]"
        )
    width = int(sys.argv[1])
    depth = int(sys.argv[2])
    patches = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    max_bonds = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    ace_qb = int(sys.argv[5]) if len(sys.argv) > 5 else 28
    wrap = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
    if width > ace_qb:
        print(f"Width ({width}) > ACE qb ({ace_qb}): Circuit will automatically 'greedily' patch.")
    result = bench_qrack(width, depth, patches, max_bonds, ace_qb, wrap)
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
