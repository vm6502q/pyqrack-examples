# Random Circuit Sampling (RCS)

_Random circuit sampling (RCS)_ is studied primarily for its assumed inherent difficulty for a classical computer to execute and sample, as the basis of a number of "quantum supremacy" experiments. Recently, it has been argued that RCS can be used to [certify random number generation](https://www.quantinuum.com/press-releases/quantinuums-quantum-origin-becomes-first-software-quantum-random-number-generator-to-achieve-nist-validation). The very "patching" and "elision" concepts that Google Quantum AI used to _validate_ their RCS results in the first place, since 2019, provides a limited heuristic for unstructured ("fully-connected") or structured (like 2D chip surface layouts) generalized as an automatic feature in Qrack as _"automatic circuit elision" (ACE)._

See our [laptop-scale XEB model study](https://docs.google.com/spreadsheets/d/1_GjRjTyq5XMwyWgbyEg02-NrBNev578jvWF2G-7hwVg/edit?usp=sharing) for results. (All raw data are included.)

## Shor-seam topology (`QrackShorSeamBackend`)

`QrackShorSeamBackend` tiles patches of fully-connected "bulk" qubits in 1, 2 or 3 dimensions, joined across every seam between adjacent patches by one Shor 9-qubit code (no corner seams). Two scripts benchmark it:

- `seam_qab.py [patch_grid] [bulk_qubits] [depth] [is_torus=1] [ace_qb=28] [preparations=1] [shots]` -- **native** RCS that uses the topology's own connectivity: per layer, Haar-random U3 on every qubit, then each seam couples to a random bulk qubit of one of its two patches (alternating sides layer by layer), the remaining bulk qubits of each patch are paired at random (full intra-patch connectivity), with couplers drawn from the same 12-gate set as `nn_qab.py`.
- `seam_fc_qiskit_qab.py [patch_grid] [bulk_qubits] [depth] [is_torus=1] [ace_qb=28] [preparations=1] [shots]` -- **fully-connected** RCS (as in `fc_qiskit_qab.py`), transpiled by Qiskit onto the topology (`ShorSeamQasmSimulator` from qiskit-qrack-provider; its coupling map excludes shadow-only cross-patch couplers): a universal baseline.

`patch_grid` is written like `2`, `2x2` or `2x2x2`. Cross-patch "shadow" decisions are made once per prepared state, so `preparations > 1` re-runs the circuit and splits the shots between preparations (the default, 1, is the same protocol as the other scripts here).
