# Nearest-neighbor RCS mirror circuits, on ACE patches with coherent ("live") seams
#
# By Dan Strano and (Anthropic) Claude.

import math
import random
import sys
import time

from qiskit.providers.qrack import AceLiveQasmSimulator
from qiskit import QuantumCircuit, transpile


# Most qubits per patch, by default. (Each patch also needs up to max_bonds + 3 spare qubits.)
MAX_PATCH_QUBITS = 20


def factor_width(width):
    col_len = math.floor(math.sqrt(width))
    while ((width // col_len) * col_len) != width:
        col_len -= 1
    row_len = width // col_len

    return (row_len, col_len)


def cx(sim, q1, q2):
    sim.cx(q1, q2)


def cy(sim, q1, q2):
    sim.cy(q1, q2)


def cz(sim, q1, q2):
    sim.cz(q1, q2)


def acx(sim, q1, q2):
    sim.x(q1)
    sim.cx(q1, q2)
    sim.x(q1)


def acy(sim, q1, q2):
    sim.x(q1)
    sim.cy(q1, q2)
    sim.x(q1)


def acz(sim, q1, q2):
    sim.x(q1)
    sim.cz(q1, q2)
    sim.x(q1)


def swap(sim, q1, q2):
    sim.swap(q1, q2)


def iswap(sim, q1, q2):
    sim.iswap(q1, q2)


def iiswap(sim, q1, q2):
    sim.iswap(q1, q2)
    sim.iswap(q1, q2)
    sim.iswap(q1, q2)


def pswap(sim, q1, q2):
    sim.cz(q1, q2)
    sim.swap(q1, q2)


def mswap(sim, q1, q2):
    sim.cz(q1, q2)
    sim.iswap(q1, q2)


def nswap(sim, q1, q2):
    sim.cz(q1, q2)
    sim.iswap(q1, q2)
    sim.iswap(q1, q2)
    sim.iswap(q1, q2)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def make_backend(width, max_bonds, patch_cols):
    # Same grid as the circuit, cut into a chain of patches, each "patch_cols" columns wide and the full height
    row_len, col_len = factor_width(width)
    if patch_cols is None:
        # Cut evenly, into at least 2 patches. (There would be no seam to test, otherwise.)
        patches = max(2, math.ceil(row_len / max(1, MAX_PATCH_QUBITS // col_len)))
        patch_cols = math.ceil(row_len / patches)
    patch_cols = min(patch_cols, row_len)

    return AceLiveQasmSimulator(
        n_qubits=width,
        row_length=row_len,
        # (One more column and row per patch are its boundary.)
        long_range_columns=patch_cols - 1,
        long_range_rows=col_len - 1,
        max_bonds=max_bonds,
    )


def bench_qrack(width, depth, max_bonds, patch_cols, shots):
    lcv_range = range(width)

    # Nearest-neighbor couplers:
    gateSequence = [0, 3, 2, 1, 2, 1, 0, 3]
    two_bit_gates = swap, pswap, mswap, nswap, iswap, iiswap, cx, cy, cz, acx, acy, acz

    row_len, col_len = factor_width(width)

    # -----------------------------------------------------------------------
    # Build circuit in Qiskit
    # -----------------------------------------------------------------------
    t_circ = time.perf_counter()
    qc = QuantumCircuit(width, width)

    # Randomize initial permutation
    for i in lcv_range:
        if random.random() < 0.5:
            qc.x(i)

    for _ in range(depth):
        # Single-qubit gates
        for i in lcv_range:
            ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(2))
            # Keep it Haar-random towards the poles:
            th = math.acos(random.uniform(-1, 1))
            qc.u(th, ph, lm, i)

        # Nearest-neighbor couplers:
        ############################
        gate = gateSequence.pop(0)
        gateSequence.append(gate)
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
                g(qc, b1, b2)

    # -----------------------------------------------------------------------
    # Method: QrackAceLiveBackend
    # -----------------------------------------------------------------------
    sim = make_backend(width, max_bonds, patch_cols)
    # Connectivity is all-to-all, so the transpiler might shuffle qubits between patches, unless we fix the layout. (That
    # would turn nearest neighbors into long-range couplers across seams.)
    qc = transpile(qc, backend=sim, optimization_level=3, initial_layout=list(lcv_range))
    layout = qc.layout
    qc = qc & qc.inverse()

    t_trans = time.perf_counter()
    print(f"transpile_seconds: {t_trans - t_circ:.4f}")

    # The inverse half also undoes any permutation from transpilation, so every logical qubit ends where it began.
    logical_to_physical = layout.initial_index_layout(filter_ancillas=True) if layout else list(lcv_range)

    for logical_idx in lcv_range:
        # Measure the exact physical wire into its designated classical bit
        qc.measure(logical_to_physical[logical_idx], logical_idx)

    result = sim.run(qc, shots=shots).result()
    counts = {int(s, 2): count for s, count in result.get_counts().items()}
    header = result.results[0].header

    t_ace = time.perf_counter()
    print(f"ace_live_seconds: {t_ace - t_trans:.4f}")

    hamming = sum(s.bit_count() * count for s, count in counts.items()) / shots

    return {
        "width":                width,
        "depth":                depth,
        "shots":                shots,
        "patches":              [len(p) for p in sim.get_patches()],
        "max_bonds":            max_bonds,
        "peak_bonds":           header["peak_bonds"],
        "truncations":          header["truncations"],
        "fidelity":             counts.get(0, 0) / shots,
        "hamming_weight":       hamming,
        "est_hamming_fidelity": 1.0 - (2 * hamming / width),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        raise RuntimeError(
            "Usage: python3 mirror_nn_ace_live.py [width] [depth] [max_bonds=4] [patch_columns=0 (auto)] [shots=8192]"
        )
    width = int(sys.argv[1])
    depth = int(sys.argv[2])
    max_bonds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    patch_cols = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) > 0 else None
    shots = int(sys.argv[5]) if len(sys.argv) > 5 else (1 << min(13, width + 2))
    result = bench_qrack(width, depth, max_bonds, patch_cols, shots)
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
