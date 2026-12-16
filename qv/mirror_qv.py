# Quantum volume protocol certification

import math
import random
import sys
import time
import tracemalloc

from pyqrack import QrackSimulator

from qiskit import QuantumCircuit


def bench_qrack(n, sdrp=0):
    global nvml_peak, peak_monitoring

    lcv_range = range(n)
    all_bits = list(lcv_range)
    x_op = [0, 1, 1, 0]
    shots = 100

    circ = QuantumCircuit(n)
    for d in range(n):
        # Single-qubit gates
        for i in lcv_range:
            th, ph, lm = (random.uniform(-math.pi, math.pi) for _ in range(3))
            # Keep it Haar-random towards the poles:
            th = math.asin(th / math.pi)
            circ.u(th, ph, lm, i)

        # 2-qubit couplers
        unused_bits = all_bits.copy()
        random.shuffle(unused_bits)
        while len(unused_bits) > 1:
            c = unused_bits.pop()
            t = unused_bits.pop()
            circ.cx(c, t)

    start = time.perf_counter()

    sim = QrackSimulator(n)
    if sdrp > 0:
        sim.set_sdrp(sdrp)
    # Run the experiment.
    sim.run_qiskit_circuit(circ)
    sim.run_qiskit_circuit(circ.inverse())

    terminal = sim.measure_shots(all_bits, shots)
    fidelity_exp = terminal.count(0) / shots
    fidelity_est = sim.get_unitary_fidelity()

    del sim

    interval = time.perf_counter() - start

    return (
        interval,
        fidelity_est,
        fidelity_exp,
    )


def main():
    n = 20
    sdrp = 0
    if len(sys.argv) > 1:
        n = int(sys.argv[1])
    if len(sys.argv) > 2:
        sdrp = float(sys.argv[2])
    n_pow = 1 << n

    results = bench_qrack(n, sdrp)

    interval = results[0]
    fidelity_est = results[1]
    fidelity_exp = results[2]

    print(
        {
            "qubits": n,
            "sdrp": sdrp,
            "seconds": interval,
            "fidelity_est": fidelity_est,
            "fidelity_exp": fidelity_exp,
        }
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
