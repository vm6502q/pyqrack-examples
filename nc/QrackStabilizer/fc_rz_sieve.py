"""
Amplitude-sieving XEB/HOG spoofing of fully-connected Clifford+RZ random
circuits, with the "ideal" amplitudes of sampled outcomes computed by
Qrack's own near-Clifford stabilizer hybrid (QrackSimulator with
is_near_clifford_tableau_writer=True), in place of the general-purpose
tensor-network contraction an institutional adversary would usually be
assumed to reach for.

That substitution is the joke, and also the point: the "adversary's tool"
here is a free library on a laptop. The adversary's samples come from
QrackStabilizer, which runs the same circuit with every RZ replaced by a
random Clifford (S with probability angle / (pi/2), identity otherwise):
a cheap, biased sampler. The sieve then asks the amplitude oracle for the
exact probability of each distinct sample, and builds the spoofed output
distribution from them (route_heavy_light() / calc_stats()): half its mass
on the sampled "heavy" outcomes (p > 1/N), weighted by p - 1/N, and half
spread uniformly except where the sampled "light" outcomes push it down.

A QrackSimulator state vector (the "control") is used ONLY to score that
distribution against the exact ideal one. A real attacker would not have
it, and at large n could not compute it.

=============================================================================
HOW TO READ THE OUTPUT
=============================================================================

Per depth: magic (RZ gates applied so far), distinct samples sieved, the
amplitude oracle's maximum error against the control on those samples
(should be ~0: it checks the oracle is exact, not an approximation), the
mean time per amplitude, and three scores:

  raw_hog   fraction of the raw QrackStabilizer samples whose ideal
            probability is above the median -- the unsieved baseline
            (0.5 for a sampler that knows nothing).
  hog_prob  the same heavy-output probability for the sieved distribution
            (ideal: ~(1 + ln 2) / 2 = 0.85 for Porter-Thomas outputs).
  xeb       normalized linear XEB of the sieved distribution against the
            ideal one (1.0 for the ideal distribution, 0 for uniform).

XEB is ill-conditioned at low depth / low magic, where the ideal
distribution is far from Porter-Thomas (it is "n/a" when the ideal
distribution is exactly uniform over all outcomes): trust hog_prob over
xeb there.

=============================================================================
CHANGES FROM THE PREVIOUS VERSION (each changed the printed numbers)
=============================================================================

  * exp_shots was never appended to, so duplicate samples were never
    skipped, "amplitudes_obtained" always printed k/0, and a budget stop
    would have divided by zero. Distinct samples are now tracked in a set.
  * The HOG threshold compared each CENTERED ideal probability (p - 1/N)
    against the median of the RAW probabilities, i.e. it tested
    p > 1/N + median (~1.7/N for Porter-Thomas) instead of p > median.
    It now compares raw to raw.
  * With no heavy outcomes sieved (e.g. pure-Clifford depths, where the
    magic_count guards also skipped the sieve entirely), the spoofed
    distribution carried only half its mass. The sieve now always runs,
    and the light-only distribution is renormalized.
  * The control now defaults to a CPU state vector, and is checked for
    finiteness and normalization before scoring. In the sandbox this was
    debugged in (OpenCL on the PoCL CPU driver, no GPU), the default
    QrackSimulator stack read back NaN/inf probabilities even for small
    Clifford-only states, so every score it produced was meaningless.
    Use --gpu-control to opt back in on a machine where that path is
    sound; the check will stop the run if it is not.

=============================================================================
SCOPE, AND MEASURED RESULTS
=============================================================================

Laptop scale, CPU only, in the sandbox described above (2 cores), seed 0.
Logs: run_n12.log and run_n24.log, which accompany this file.

  python fc_rz_sieve.py 12 13 30 --max-depth 8
    About 1.5 s total. oracle_err ~1e-8 (float32-exact) at every depth.
    depth   raw_hog  hog_prob   xeb
      1      1.000    0.504    0.495
      2      1.000    0.562    0.550
      3      1.000    0.531    0.516
      4      1.000    0.687    0.515
      5      0.700    0.750    1.167
      6      0.800    0.750    0.747
      7      0.667    0.750    3.971
      8      0.500    0.750    1.287

  python fc_rz_sieve.py 24 25 15 --max-depth 10 --per-amplitude-time-budget 60
    depth  magic  s/amplitude  hog_prob
      1      0       0.006      0.500
      2      1       0.108      0.502
      3      1       0.434      0.562
      4      2       0.709      0.745   (raw_hog 0.867)
      5      4     376.6        --      budget exceeded after 1/15 shots
    oracle_err stayed between ~1e-9 and ~1e-12 throughout.

Two things to read off these runs:

  * hog_prob = 0.75 is a CEILING OF THE MODEL, not an empirical signature.
    Once every sieved "heavy" outcome is truly heavy, the heavy half of
    the spoofed mass scores 1 and the uniform half scores ~0.5, so
    hog_prob -> 0.5 + 0.5 * 0.5 = 0.75. That clears the usual 2/3 HOG
    threshold but cannot reach the Porter-Thomas ideal of ~0.85 without
    changing the 50/50 split in route_heavy_light(). The raw samples
    also degrade with depth (raw_hog 1.0 -> 0.5 at n=12), which is the
    stochastic-Clifford sampler losing track of the RZ rotations; the
    sieve is what holds the score up.
  * The amplitude oracle's cost scales with the number of RZ gates, not
    with depth or n alone: the near-Clifford tableau writer adds one
    post-selected ancilla per non-Clifford RZ, and each amplitude query
    pays for those ancillae. At n=24 that cost went from under a second
    at magic 2 to ~6 minutes at magic 4 on this 2-core box. Smaller
    instances (n=12, magic 13 by depth 8) are fast; whether a given
    larger (n, magic) is practical depends on the machine and should be
    measured, not assumed. An earlier draft of this header claimed
    sub-second amplitudes through depth 10 at n=24; that was not borne
    out here.

hog_prob and xeb values move with the seed at these shot counts; xeb in
particular is ill-conditioned (and exceeds 1) while the ideal distribution
is far from Porter-Thomas. Nothing here claims results at the qubit
counts, depths and magic of published RCS/certified-randomness
experiments.
"""

import argparse
import math
import random
import statistics
import sys
import time

import numpy as np

from pyqrack import QrackSimulator, QrackStabilizer, Pauli
from qiskit import QuantumCircuit


def build_circuits(n_qubits, depth, rz_positions, gpu_control=False):
    """Build two parallel representations of the SAME circuit, up through
    the given depth: a QrackSimulator state-vector control (the exact
    reference, used ONLY for scoring -- a real attacker would not have
    this), and a Qiskit circuit (run by QrackStabilizer for the cheap
    samples, and by the amplitude oracle)."""
    control = QrackSimulator(n_qubits, is_gpu=gpu_control)
    qc = QuantumCircuit(n_qubits)

    gate_count = 0
    magic_count = 0
    for d in range(depth):
        for i in range(n_qubits):
            for _ in range(2):
                control.h(i)
                qc.h(i)
                s_count = random.randint(0, 3)
                if s_count & 1:
                    control.z(i)
                    qc.z(i)
                if s_count & 2:
                    control.s(i)
                    qc.s(i)
                if gate_count in rz_positions:
                    angle = random.uniform(0, math.pi / 2)
                    control.r(Pauli.PauliZ, angle, i)
                    qc.rz(angle, i)
                    magic_count += 1
                gate_count += 1
        bits = list(range(n_qubits))
        random.shuffle(bits)
        while len(bits) > 1:
            c = bits.pop()
            t = bits.pop()
            control.mcx([c], t)
            qc.cx(c, t)

    return control, qc, magic_count


def checked_probs(control):
    """The control's exact output distribution, refusing to score against a
    corrupted one."""
    probs = np.asarray(control.out_probs(), dtype=np.float64)
    if not np.isfinite(probs).all() or abs(probs.sum() - 1.0) > 1e-3:
        raise RuntimeError(
            "Control simulator returned a non-finite or unnormalized distribution "
            f"(sum={probs.sum()}); refusing to score against it. Try without --gpu-control.")
    return probs


def route_heavy_light(prob_dict, u_u):
    """Split sampled outcomes into heavy (p > 1/N) and light (p < 1/N), each
    weighted by its distance from 1/N, normalized. (Method-agnostic: it does
    not care how the exact probabilities were obtained.)"""
    heavy_raw, light_raw = {}, {}
    for outcome, p in prob_dict.items():
        c = p - u_u
        if c > 0:
            heavy_raw[outcome] = c
        elif c < 0:
            light_raw[outcome] = -c
    s_h = sum(heavy_raw.values())
    s_l = sum(light_raw.values())
    heavy = {k: v / s_h for k, v in heavy_raw.items()} if s_h > 0 else {}
    light = {k: v / s_l for k, v in light_raw.items()} if s_l > 0 else {}
    return heavy, light


def spoofed_distribution(n_pow, probs):
    """The sieve's output distribution over all n_pow outcomes: half its mass
    on the heavy samples, half uniform except where light samples push it
    down. (All on the light-only part, if no heavy outcome was sieved.)"""
    probs_heavy, probs_light = probs
    u_u = 1.0 / n_pow
    w_heavy = 0.5 if probs_heavy else 0.0
    n_light = n_pow / ((n_pow - len(probs_light)) + sum((1.0 - v) for v in probs_light.values()))
    dist = np.full(n_pow, (1.0 - w_heavy) * n_light * u_u)
    for k, v in probs_light.items():
        dist[k] = (1.0 - w_heavy) * n_light * u_u * (1.0 - v)
    for k, v in probs_heavy.items():
        dist[k] += w_heavy * v
    return dist


def calc_stats(ideal_probs, probs, depth, magic):
    n_pow = len(ideal_probs)
    n = int(round(math.log2(n_pow)))
    u_u = 1.0 / n_pow
    threshold = statistics.median(ideal_probs)
    dist = spoofed_distribution(n_pow, probs)
    ideal_centered = ideal_probs - u_u
    denom = float(np.dot(ideal_centered, ideal_centered))
    xeb = float(np.dot(ideal_centered, dist - u_u)) / denom if denom > 0 else float("nan")
    hog_prob = float(dist[ideal_probs > threshold].sum())
    return {"qubits": n, "depth": depth, "magic": magic, "xeb": xeb, "hog_prob": hog_prob,
            "spoof_mass": float(dist.sum())}


def amplitude_for_shot(sim, n_qubits, shot_int, time_budget_tracker):
    """Compute |amplitude|^2 for one sampled shot."""
    t0 = time.perf_counter()
    prob = sim.prob_perm(list(range(n_qubits)), [(shot_int >> i) & 1 for i in range(n_qubits)])
    dt = time.perf_counter() - t0
    time_budget_tracker.append(dt)
    return prob, dt


def run_benchmark(n_qubits, magic, shots, max_depth, per_amplitude_time_budget, seed, gpu_control):
    random.seed(seed)
    mean = 1.0 / (1 << n_qubits)

    rz_opportunities = n_qubits * n_qubits * 2
    rz_positions = []
    while len(rz_positions) < magic:
        pos = random.randint(0, rz_opportunities - 1)
        if pos not in rz_positions:
            rz_positions.append(pos)

    print(f"n_qubits={n_qubits}  target_magic={magic}  shots={shots}  seed={seed}")
    print(f"per-amplitude time budget: {per_amplitude_time_budget:.1f}s")
    print()

    for depth in range(1, max_depth + 1):
        control, qc, magic_count = build_circuits(n_qubits, depth, rz_positions, gpu_control)
        control_probs = checked_probs(control)
        threshold = statistics.median(control_probs)

        seen = set()
        raw_samples = []
        probs = {}
        amp_times = []
        oracle_err = 0.0
        i = 0
        skip = 0
        budget_exceeded = False
        t_depth_start = time.perf_counter()

        amp_sim = QrackSimulator(n_qubits, is_near_clifford_tableau_writer=True)
        amp_sim.run_qiskit_circuit(qc, shots=0)
        while i < shots:
            experiment = QrackStabilizer(n_qubits)
            experiment.run_qiskit_circuit(qc, shots=0)
            s = experiment.m_all()
            raw_samples.append(s)
            if s in seen:
                # Retry a repeated sample (up to n_qubits times in all), then count it as a shot anyway.
                if skip < n_qubits:
                    skip += 1
                else:
                    i += 1
                continue
            seen.add(s)
            p, dt = amplitude_for_shot(amp_sim, n_qubits, s, amp_times)
            probs[s] = p
            oracle_err = max(oracle_err, abs(p - control_probs[s]))
            i += 1
            if dt > per_amplitude_time_budget:
                budget_exceeded = True
                print(f"  [depth {depth}] per-amplitude time budget exceeded ({dt:.2f}s > {per_amplitude_time_budget:.1f}s) "
                      f"after {i}/{shots} shots -- stopping this depth's amplitude collection here, "
                      f"reporting on the partial set actually obtained")
                break

        t_depth_total = time.perf_counter() - t_depth_start
        stats = calc_stats(control_probs, route_heavy_light(probs, mean), depth, magic_count)
        raw_hog = sum(1 for s in raw_samples if control_probs[s] > threshold) / len(raw_samples)

        avg_amp_time = sum(amp_times) / len(amp_times) if amp_times else 0.0
        xeb = "   n/a" if math.isnan(stats["xeb"]) else f"{stats['xeb']:6.3f}"
        print(
            f"depth={depth:2d}  magic={magic_count:3d}  sieved={len(probs):4d}  oracle_err={oracle_err:.1e}  "
            f"avg_amp_time={avg_amp_time:6.3f}s  depth_wall_time={t_depth_total:6.1f}s  "
            f"raw_hog={raw_hog:.3f}  hog_prob={stats['hog_prob']:.3f}  xeb={xeb}"
            + ("  [BUDGET EXCEEDED, partial result]" if budget_exceeded else ""),
            flush=True,
        )

        if budget_exceeded:
            print(f"\nStopping: per-amplitude cost exceeded the {per_amplitude_time_budget:.1f}s budget at depth {depth}. "
                  f"This IS the honest result at this scale, not a failure to report.")
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n_qubits", type=int, nargs="?", default=12)
    p.add_argument("magic", type=int, nargs="?", default=13)
    p.add_argument("shots", type=int, nargs="?", default=30)
    p.add_argument("--max-depth", type=int, default=8)
    p.add_argument("--per-amplitude-time-budget", type=float, default=10.0,
                   help="stop collecting amplitudes at a given depth once a single amplitude exceeds this many seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-control", action="store_true",
                   help="use the default (GPU/OpenCL) QrackSimulator stack for the scoring control")
    args = p.parse_args()

    run_benchmark(args.n_qubits, args.magic, args.shots, args.max_depth,
                  args.per_amplitude_time_budget, args.seed, args.gpu_control)


if __name__ == "__main__":
    sys.exit(main() or 0)
