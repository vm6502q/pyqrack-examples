#!/usr/bin/env python3
# viscous_walk.py -- making the viscosity knob dissipate on the Metrix walk.
#
# Diagnosis of the earlier failure (viscous.py, Parts B and C): the walk is
# Dirac-like. Its raw site density contains Zitterbewegung, interference
# between the positive- and negative-energy branches at frequency ~2m.
# Feeding d(rho)/dt back as a potential drives the negative branch, whose
# modes ANTI-diffuse under W = kappa d(rho)/dt (group velocity opposes the
# phase gradient), and the Dirac sea has no energy floor -> runaway.
#
# Fix (hydrodynamic coarse-graining): let the viscous potential respond to a
# TIME-FILTERED density, averaged over several Compton periods:
#     rho_bar_t = (1 - alpha) rho_bar_{t-1} + alpha rho_t
#     W_t       = kappa * L * (rho_bar_t - rho_bar_{t-1})
# with Compton period (pi/m) << 1/alpha << flow time scale. W then tracks
# the real compression of the (positive-branch) fluid and is blind to branch
# interference. W is real: norm is still exact, and it is still a site
# phase (local).
#
# Test regime: nonrelativistic. Smooth harmonic trap (V as a site phase), a
# positive-branch packet much wider than a Compton wavelength, squeezed so
# it breathes slowly. Near k = 0 the walk is Schrodinger-like with
# 1/m_eff = cot(m), so it should damp like the continuum case (viscous.py,
# Part A). Diagnostics: breathing amplitude early vs late, final width vs
# the trap's ground-state width, negative-branch weight, norm. The
# unfiltered variant (alpha = 1) is run as a control.

import argparse
import math

import numpy as np

import metrix as mx


def branch_vectors(L, m):
    """Positive/negative-branch eigenvectors of U(k) = S(k) C for every k."""
    ks = 2 * np.pi * np.fft.fftfreq(L)
    C = np.array([[math.cos(m), -1j * math.sin(m)], [-1j * math.sin(m), math.cos(m)]])
    w = np.arccos(np.cos(m) * np.cos(ks))
    up = np.zeros((L, 2), complex)
    dn = np.zeros((L, 2), complex)
    for i, kk in enumerate(ks):
        S = np.diag([np.exp(-1j * kk), np.exp(1j * kk)])
        ev, vec = np.linalg.eig(S @ C)
        j = int(np.argmin(np.abs(ev - np.exp(-1j * w[i]))))
        up[i] = vec[:, j] / np.linalg.norm(vec[:, j])
        dn[i] = vec[:, 1 - j] / np.linalg.norm(vec[:, 1 - j])
    return ks, w, up, dn


def neg_weight(psi, dn):
    f = np.fft.fft(psi, axis=0)
    return float((np.abs((np.conj(dn) * f).sum(-1)) ** 2).sum() / (np.abs(f) ** 2).sum())


def run(kappa, alpha, L=800, m=0.3, ktrap=1e-5, sigma=10.0, steps=8000):
    lat = mx.Lattice((L,))
    lat.m[:] = m
    c = L // 2
    x = lat.x[0].astype(float)
    lat.V[:] = 0.5 * ktrap * (x - c) ** 2
    lat.invalidate()
    ks, w, up, dn = branch_vectors(L, m)
    # positive-branch Gaussian packet at k = 0, centered at c
    env = np.exp(-(ks ** 2) * sigma ** 2) * np.exp(-1j * ks * c)
    psi = np.fft.ifft(env[:, None] * up, axis=0)
    psi /= np.linalg.norm(psi)
    n0 = np.linalg.norm(psi)
    neg0 = neg_weight(psi, dn)
    rho = (np.abs(psi) ** 2).sum(-1)
    rbar = rho.copy()
    widths = []
    for t in range(steps):
        psi = mx.step1(lat, psi)
        rho = (np.abs(psi) ** 2).sum(-1)
        new = (1 - alpha) * rbar + alpha * rho
        W = kappa * L * (new - rbar)
        rbar = new
        if kappa:
            psi = psi * np.exp(-1j * W)[:, None]
        widths.append(float(np.sqrt((rho * (x - c) ** 2).sum())))
    wd = np.array(widths)
    n = len(wd)
    early = wd[: n // 8]
    late = wd[-n // 8:]
    return dict(amp_early=float(early.max() - early.min()), amp_late=float(late.max() - late.min()),
                width_late=float(late.mean()), neg0=neg0, negT=neg_weight(psi, dn),
                norm=abs(np.linalg.norm(psi) - n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappas", type=str, default="0,0.1,0.3,1.0")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--m", type=float, default=0.3)
    ap.add_argument("--ktrap", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=8000)
    o = ap.parse_args()
    meff = math.tan(o.m)
    om = math.sqrt(o.ktrap / meff)
    sig0 = 1 / math.sqrt(2 * meff * om)  # ground-state width (std of |psi|^2)
    print(f"Metrix 1D walk, m={o.m} (1/m_eff = cot m = {1 / meff:.3f}), harmonic trap k={o.ktrap}: "
          f"omega={om:.5f}, breathing period {math.pi / om:.0f} steps, ground width {sig0:.2f} sites; "
          f"Compton period ~{math.pi / o.m:.1f} steps")
    print(f"{'kappa':>6} {'alpha':>6} {'breath amp early':>17} {'late':>8} {'late/early':>10} "
          f"{'width late':>10} {'neg-branch 0 -> T':>19} {'norm drift':>11}")
    for alpha in (o.alpha, 1.0):
        for kappa in [float(v) for v in o.kappas.split(",")]:
            if alpha == 1.0 and kappa == 0:
                continue
            r = run(kappa, alpha, m=o.m, ktrap=o.ktrap, steps=o.steps)
            tag = "" if alpha < 1 else "  (unfiltered control)"
            print(f"{kappa:6.2f} {alpha:6.2f} {r['amp_early']:17.3f} {r['amp_late']:8.3f} "
                  f"{r['amp_late'] / r['amp_early']:10.3f} {r['width_late']:10.2f} "
                  f"{r['neg0']:8.1e} -> {r['negT']:7.1e} {r['norm']:11.1e}{tag}")


if __name__ == "__main__":
    main()
