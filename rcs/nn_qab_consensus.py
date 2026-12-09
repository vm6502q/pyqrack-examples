# Nearest-neighbor RCS: Automatic circuit elision, with index-shifted-consensus
# across QrackAceBackend instances: one instance per DISTINCT torus translation
# of the qubit layout (distinct under the noise model / seam geometry, for the
# circuit's own couplers), with shots split equally over them.
#
# By Dan Strano and (Anthropic) Claude.

import math
import random
import statistics
import sys
import time

from collections import Counter

import numpy as np
from pyqrack import QrackSimulator, QrackAceBackend


def factor_width(width):
    col_len = math.floor(math.sqrt(width))
    while ((width // col_len) * col_len) != width:
        col_len -= 1
    row_len = width // col_len

    return (row_len, col_len)


def bulk_to_boundary_ratio(sim):
    """Empirically measured bulk-to-boundary ratio for an already-
    constructed QrackAceBackend, via its own _unpack() (same source of
    truth used internally, rather than re-deriving the geometry rules by
    hand). Returns float('inf') if there are zero boundary qubits (a
    valid, if edge-case, config), rather than raising on the divide.
    """
    n = sim.num_qubits()
    boundary = sum(1 for lq in range(n) if len(sim._unpack(lq)) > 1)
    bulk = n - boundary
    return bulk / boundary if boundary else float("inf")


# ---------------------------------------------------------------------------
# Gate wrappers
# ---------------------------------------------------------------------------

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


# --- swap-family gates: native (QrackAceBackend.swap(), the _correct()-
# wrapped fast/sandwiched-shadow implementation) vs. cnot (manual 3-CNOT
# decomposition, going through the ordinary _cpauli-wrapped cx() path
# instead) -- two full sets of wrappers, selected between in bench_qrack()
# based on the swap_mode argument. Each _cnot variant mirrors the actual
# QrackAceBackend.swap()/iswap()/adjiswap() class-method gate sequences
# exactly, just using 3 explicit cx() calls in place of a single swap()
# call, so the two modes differ ONLY in how the swap itself is realized,
# not in the surrounding cz/s/adjs structure of the compound gates.

def swap_native(sim, q1, q2):
    sim.swap(q1, q2)


def swap_cnot(sim, q1, q2):
    if random.getrandbits(1):
        q1, q2 = q2, q1
    sim.mcx([q1], q2)
    sim.mcx([q2], q1)
    sim.mcx([q1], q2)


def iswap_native(sim, q1, q2):
    sim.iswap(q1, q2)


def iswap_cnot(sim, q1, q2):
    swap_cnot(sim, q1, q2)
    sim.mcz([q1], q2)
    sim.s(q1)
    sim.s(q2)


def iiswap_native(sim, q1, q2):
    sim.adjiswap(q1, q2)


def iiswap_cnot(sim, q1, q2):
    sim.adjs(q2)
    sim.adjs(q1)
    sim.mcz([q1], q2)
    swap_cnot(sim, q1, q2)


def pswap_native(sim, q1, q2):
    sim.mcz([q1], q2)
    sim.swap(q1, q2)


def pswap_cnot(sim, q1, q2):
    sim.mcz([q1], q2)
    swap_cnot(sim, q1, q2)


def mswap_native(sim, q1, q2):
    sim.mcz([q1], q2)
    sim.iswap(q1, q2)


def mswap_cnot(sim, q1, q2):
    sim.mcz([q1], q2)
    iswap_cnot(sim, q1, q2)


def nswap_native(sim, q1, q2):
    sim.mcz([q1], q2)
    sim.adjiswap(q1, q2)


def nswap_cnot(sim, q1, q2):
    sim.mcz([q1], q2)
    iiswap_cnot(sim, q1, q2)


def run_circuit(sim, circ):
    for g in circ:
        g[0](sim, *g[1:])

# ---------------------------------------------------------------------------
# Index-shift consensus helpers
# ---------------------------------------------------------------------------
# ACE's own internal patch assignment is a fixed function of raw qubit
# INDEX alone (lq // row_length, lq % row_length -- verified directly
# against QrackAceBackend's source earlier in this session), independent
# of whatever topology a circuit imposes on those same indices. Shifting
# the index-to-(row,col) mapping per instance moves each instance's fixed
# patch boundaries to a different physical location relative to the SAME
# logical circuit, so the localized approximation error that concentrates
# near a boundary lands in a different place each time. This uses the
# SAME flatten convention verified against ACE's real source a few turns
# ago in nn_qab.py: b = col * row_len + row (not row * row_len + col,
# which was the OTHER script's now-known bug).

def shift_index(i, row_shift, col_shift, row_len, col_len):
    """Re-express flat index i's (row, col) position under a cumulative
    (row_shift, col_shift) offset, with modular wraparound on each
    dimension independently, then re-flatten via ACE's own convention.
    """
    row = i % row_len
    col = i // row_len
    shifted_row = (row + row_shift) % row_len
    shifted_col = (col + col_shift) % col_len
    return shifted_col * row_len + shifted_row


def build_shift_map(row_shift, col_shift, row_len, col_len, width):
    """orig_to_shifted[orig_i] = the actual physical qubit index a given
    instance should use to represent original circuit position orig_i.
    A true bijection on [0, width) for any integer shift, verified
    separately before this was written into the real script.
    """
    return [shift_index(i, row_shift, col_shift, row_len, col_len) for i in range(width)]


def unshift_sample(sample, orig_to_shifted):
    """Transform one measured outcome (bits indexed by an instance's
    SHIFTED qubit layout) back to the ORIGINAL circuit's index labeling,
    so bit position k means the same logical qubit across every instance
    and against ideal_probs, which was computed from the unshifted
    circuit.
    """
    result = 0
    for orig_i, shifted_i in enumerate(orig_to_shifted):
        bit = (sample >> shifted_i) & 1
        result |= bit << orig_i
    return result


def noise_signature(sim, shift_map, logical_pairs):
    """What the noise model (and the seam geometry behind it) can see of one
    index mapping, for this circuit: for every logical qubit, the replica
    count of the physical qubit it lands on (1 = bulk, 3 = edge seam,
    5 = corner seam, with crossbars), and for every ORDERED logical pair the
    circuit couples, the coupler geometry of its physical image: both replica
    counts, the number of simulators the two share, and whether the pair is in
    ACE's coupling map. QrackAceBackend's measured noise model is a function
    of exactly these (gate type and seam role/kind per coupler), so two
    mappings with equal signatures are equivalent under it. Simulator ids
    themselves are not part of the signature (relabelling simulators changes
    nothing).
    """
    cm = set(map(tuple, sim.get_logical_coupling_map()))

    def sims_of(q):
        return {r[0] for r in sim._unpack(q)}

    qubit_part = tuple(len(sim._unpack(shift_map[i])) for i in range(len(shift_map)))
    pair_part = []
    for a, b in logical_pairs:
        pa, pb = shift_map[a], shift_map[b]
        sa, sb = sims_of(pa), sims_of(pb)
        pair_part.append((len(sa), len(sb), len(sa & sb), (pa, pb) in cm))

    return (qubit_part, tuple(pair_part))


def distinct_mappings(sim, row_len, col_len, width, logical_pairs):
    """Every torus translation (row_shift, col_shift), deduplicated by
    noise_signature: one representative per distinct class, in order of
    first appearance (so the identity mapping comes first). Returns a list of
    (row_shift, col_shift, shift_map, class_size).
    """
    reps = {}
    order = []
    for col_shift in range(col_len):
        for row_shift in range(row_len):
            shift_map = build_shift_map(row_shift, col_shift, row_len, col_len, width)
            sig = noise_signature(sim, shift_map, logical_pairs)
            if sig in reps:
                reps[sig][3] += 1
            else:
                reps[sig] = [row_shift, col_shift, shift_map, 1]
                order.append(sig)

    return [tuple(reps[sig]) for sig in order]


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

SWAP_RATIO_THRESHOLD = 7.0

def bench_qrack(width, depth, lrc=4, lrr=4, swap_mode="auto"):
    if swap_mode not in ("auto", "swap", "cnot"):
        raise ValueError('swap_mode must be one of "auto", "swap", "cnot"')

    lcv_range    = range(width)
    all_bits     = list(lcv_range)
    n_pow        = 1 << width
    u_u          = 1.0 / n_pow
    shots        = 1 << min(13, width + 2)

    sim = QrackAceBackend(width, long_range_columns=lrc, long_range_rows=lrr, is_torus=True)
    # Use the BACKEND's grid, not one re-derived here: both the circuit's
    # nearest-neighbour couplers and the consensus index shifts below are
    # defined on it, so they line up with ACE's own qubit layout and seams.
    # (factor_width() is kept only to report a mismatch, if any.) ACE
    # flattens as index = r * row_length + c with c < row_length, which is
    # this script's index = col * row_len + row, names swapped.
    row_len, col_len = sim.get_row_length(), sim.get_column_length()
    if (row_len, col_len) != factor_width(width):
        print(f"note: using QrackAceBackend's {row_len}x{col_len} grid "
              f"(factor_width() would give {factor_width(width)[0]}x{factor_width(width)[1]})")

    ratio = bulk_to_boundary_ratio(sim)
    if swap_mode == "auto":
        resolved_swap_mode = "cnot" if ratio >= SWAP_RATIO_THRESHOLD else "swap"
    else:
        resolved_swap_mode = swap_mode

    if resolved_swap_mode == "swap":
        two_bit_gates = (
            swap_native, pswap_native, mswap_native, nswap_native,
            iswap_native, iiswap_native, cx, cy, cz, acx, acy, acz,
        )
    else:
        two_bit_gates = (
            swap_cnot, pswap_cnot, mswap_cnot, nswap_cnot,
            iswap_cnot, iiswap_cnot, cx, cy, cz, acx, acy, acz,
        )

    # -----------------------------------------------------------------------
    # Build the circuit ONCE, in terms of the ORIGINAL (unshifted) qubit
    # indices -- this is the single logical circuit every instance is
    # meant to represent, just at a different physical index layout.
    # qc_logical holds gate tuples using ORIGINAL indices; each instance's
    # actual gate list is derived from this by remapping indices through
    # that instance's shift_map at dispatch time below, rather than
    # rebuilding the circuit from scratch per instance -- this guarantees
    # every instance really is representing the SAME logical circuit
    # (same random angles, same random 2-qubit gate choices, same
    # per-layer gate ORDER), differing only in index layout, not content.
    # -----------------------------------------------------------------------
    t_circ = time.perf_counter()
    qc_logical = []

    # Nearest-neighbor couplers:
    gateSequence = [0, 3, 2, 1, 2, 1, 0, 3]

    for _ in range(depth):
        for i in lcv_range:
            ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(2))
            # Keep it Haar-random towards the poles:
            th = math.acos(random.uniform(-1, 1))
            qc_logical.append((u, i, th, ph, lm))

        gate = gateSequence.pop(0)
        gateSequence.append(gate)
        cl = []
        for row in range(1, row_len, 2):
            for col in range(col_len):
                temp_row = row
                temp_col = col
                temp_row = temp_row + (1 if (gate & 2) else -1)
                temp_col = temp_col + (1 if (gate & 1) else 0)

                if temp_row < 0:
                    temp_row = temp_row + row_len
                if temp_col < 0:
                    temp_col = temp_col + col_len
                if temp_row >= row_len:
                    temp_row = temp_row - row_len
                if temp_col >= col_len:
                    temp_col = temp_col - col_len

                b1 = col * row_len + row
                b2 = temp_col * row_len + temp_row

                if (b1 >= width) or (b2 >= width):
                    continue

                g = random.choice(two_bit_gates)
                cl.append((g, b1, b2))

        random.shuffle(cl)
        qc_logical.extend(cl)

    # -----------------------------------------------------------------------
    # Distinct mappings: every torus translation of the index layout,
    # deduplicated by what the noise model can distinguish for THIS circuit's
    # couplers (see noise_signature). Shots are split equally over the
    # distinct classes, one instance per class, total shot budget unchanged.
    # -----------------------------------------------------------------------
    logical_pairs = sorted({(g[1], g[2]) for g in qc_logical if g[0] is not u})
    mappings = distinct_mappings(sim, row_len, col_len, width, logical_pairs)
    n_inst = len(mappings)
    shots_per = max(1, shots // n_inst)
    shots = shots_per * n_inst
    print(f"distinct mappings: {n_inst} of {row_len * col_len} translations "
          f"(shots per mapping: {shots_per}; total: {shots})")
    for row_shift, col_shift, _, class_size in mappings:
        print(f"  shift (row {row_shift}, col {col_shift}) represents {class_size} equivalent translation(s)")

    # -----------------------------------------------------------------------
    # Ideal ground truth -- run directly against the ORIGINAL, unshifted
    # indices, exactly as ideal_probs' bit positions are meant to mean.
    # -----------------------------------------------------------------------
    sim_ideal = QrackSimulator(width)
    run_circuit(sim_ideal, qc_logical)
    ideal_probs = np.asarray(sim_ideal.out_probs(), dtype=np.float64)
    del sim_ideal

    t_ideal = time.perf_counter()

    print(f"qrack_circuit_seconds: {t_ideal - t_circ}")

    # -----------------------------------------------------------------------
    # Method: ACE index-shifted consensus. Each instance runs the SAME
    # logical circuit (qc_logical, unchanged), but every gate's qubit
    # index is remapped through that instance's own shift_map before
    # being applied -- so ACE's fixed, index-based patch boundaries fall
    # at a different physical location relative to the circuit's actual
    # coupling structure in each instance. Measured samples are then
    # transformed BACK to the original index labeling via unshift_sample
    # before being pooled, so every instance's counts refer to the same
    # logical qubit at each bit position and remain directly comparable
    # to ideal_probs.
    # -----------------------------------------------------------------------
    ace_counts = []
    for _, _, shift_map, _ in mappings:

        # Remap every gate's qubit indices through this instance's shift,
        # preserving gate type, angle, and relative circuit order exactly.
        instance_circuit = []
        for gate_tuple in qc_logical:
            fn = gate_tuple[0]
            if fn is u:
                _, i, th, ph, lm = gate_tuple
                instance_circuit.append((u, shift_map[i], th, ph, lm))
            else:
                _, q1, q2 = gate_tuple
                instance_circuit.append((fn, shift_map[q1], shift_map[q2]))

        sim = QrackAceBackend(width, long_range_columns=lrc, long_range_rows=lrr)
        run_circuit(sim, instance_circuit)

        raw_samples = sim.measure_shots(all_bits, shots_per)
        # Transform each measured sample back to the ORIGINAL circuit's
        # index labeling before pooling into the shared consensus counts.
        ace_counts.extend(unshift_sample(s, shift_map) for s in raw_samples)

    ace_counts = dict(Counter(ace_counts))

    xeb_ace, hog_ace = calc_stats(ideal_probs, ace_counts, shots)

    t_elapsed = time.perf_counter() - t_ideal

    return {
        "width":              width,
        "depth":              depth,
        "long_range_columns": lrc,
        "long_range_rows":    lrr,
        "bulk_to_boundary":   ratio,
        "swap_mode":          swap_mode,
        "resolved_swap_mode": resolved_swap_mode,
        "distinct_mappings":  n_inst,
        "shots_per_mapping":  shots_per,
        "xeb_ace":            xeb_ace,
        "hog_ace":            hog_ace,
    }



# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        raise RuntimeError(
            "Usage: python3 nn_qab_consensus.py [width] [depth] "
            "[long_range_columns=4] [long_range_rows=4] "
            "[swap_mode=auto|swap|cnot]"
        )
    width = int(sys.argv[1])
    depth = int(sys.argv[2])
    lrc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    lrr = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    swap_mode = sys.argv[5] if len(sys.argv) > 5 else "auto"
    result = bench_qrack(width, depth, lrc, lrr, swap_mode)
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
