#!/usr/bin/env python3
# compress.py -- a pressure (equation-of-state) knob for the Metrix walk's
# probability fluid, separate from viscosity.
#
#   viscosity (viscous.py): W = kappa * d(rho)/dt  -> resists the RATE of
#       compression; dissipative.
#   pressure (here):        W = d(eps)/d(rho)       -> resists compression
#       ITSELF; conservative. eps(rho) is an internal energy density; the
#       fluid gets a barotropic pressure P = rho dW/drho - ... (for
#       W = g rho^(gamma-1): P = g (gamma-1)/gamma rho^gamma).
#   gamma = 2 is the Gross-Pitaevskii case W = g rho, P = g rho^2 / 2.
# W is real, so norm and local continuity stay exact. Sound speed:
#   c^2 = (rho/m_eff) dW/drho  (= g rho / m_eff for gamma = 2).
# For the 1D Dirac walk, cos(w) = cos(m) cos(k), so near k = 0
#   w ~ m + k^2 cot(m) / 2  ->  1/m_eff = cot(m).
# Densities are per-site normalized (rho_hat = L * rho, background = 1).
#
# Test: a small Gaussian bump on a uniform k = 0 (positive-branch)
# background splits into two pulses. Measured pulse speed vs c and vs the
# Bogoliubov group velocity at the bump's wavenumber.

import argparse
import math

import numpy as np

import metrix as mx


def run(g, gamma=2.0, L=3000, m=0.3, eps=0.05, width=40.0, steps=1500):
    lat = mx.Lattice((L,))
    lat.m[:] = m
    x = lat.x[0].astype(float)
    c0 = L // 2
    amp = np.sqrt(1 + eps * np.exp(-((x - c0) ** 2) / (2 * width ** 2)))
    psi = np.zeros((L, 2), complex)
    psi[:, 0] = amp / math.sqrt(2)  # k = 0 eigenvector (1, 1)/sqrt2, eigenphase -m
    psi[:, 1] = amp / math.sqrt(2)
    psi /= np.linalg.norm(psi)
    n0 = np.linalg.norm(psi)

    def rho_hat(p):
        return L * (np.abs(p) ** 2).sum(-1)

    prev = rho_hat(psi)
    snaps = {}
    for t in range(1, steps + 1):
        psi = mx.step1(lat, psi)
        r = rho_hat(psi)
        W = g * np.maximum(r, 0) ** (gamma - 1)
        psi = psi * np.exp(-1j * W)[:, None]
        if t == steps:
            snaps["end"] = 0.5 * (r + prev)  # two-step average removes sublattice flicker
        prev = r
    d = snaps["end"] - 1.0
    right = d[c0:]
    pos = int(np.argmax(right))
    v = pos / steps
    minv = 1.0 / math.tan(m)  # 1/m_eff
    c = math.sqrt(g * (gamma - 1) * minv) if g > 0 else 0.0
    kb = 1.0 / width
    # Bogoliubov: w_B^2 = c^2 k^2 + (k^2/(2 m_eff))^2 ; group velocity d w_B / dk
    wB = math.sqrt(c * c * kb * kb + (kb * kb * minv / 2) ** 2)
    vg = (c * c * kb + (kb * kb * minv / 2) * kb * minv) / wB if wB else 0.0
    return v, c, vg, abs(np.linalg.norm(psi) - n0), float(right.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs", type=str, default="0.0025,0.005,0.01,0.02,0.04")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--m", type=float, default=0.3)
    o = ap.parse_args()
    print(f"Metrix 1D walk, m={o.m}, pressure W = g rho^(gamma-1), gamma={o.gamma}; "
          f"bump on uniform background")
    print(f"{'g':>7} {'measured v':>11} {'sound c':>8} {'Bogoliubov vg':>14} {'v/vg':>6} "
          f"{'peak':>7} {'norm drift':>11}")
    for g in [float(s) for s in o.gs.split(",")]:
        v, c, vg, nd, pk = run(g, o.gamma, m=o.m)
        print(f"{g:7.4f} {v:11.4f} {c:8.4f} {vg:14.4f} {v / vg:6.3f} {pk:7.4f} {nd:11.1e}")
    v, c, vg, nd, pk = run(0.0, o.gamma, m=o.m)
    print(f"{0.0:7.4f} {v:11.4f} {'-':>8} {'-':>14} {'-':>6} {pk:7.4f} {nd:11.1e}   "
          f"(g = 0 control: no pressure, the bump just disperses)")


if __name__ == "__main__":
    main()
