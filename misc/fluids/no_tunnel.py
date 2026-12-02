#!/usr/bin/env python3
# no_tunnel.py -- suppressing tunneling, so a single-particle wave equation
# can stand in for a classical fluid. Two methods, compared against the
# classical answer: the fraction of the packet's energy distribution that is
# above the barrier (classically allowed through).
#
# Part 1: QUANTUM-POTENTIAL REMOVAL (continuum Schrodinger, hbar = m = 1).
#   Madelung: psi = sqrt(rho) e^{iS};  dS/dt = -|grad S|^2/2 - V - Q,
#   Q = -(1/2) lap(sqrt rho)/sqrt rho. Q is the only term that lets
#   probability into V > E. Removing a fraction (1 - lam) of it means adding
#   the REAL potential W = -(1 - lam) Q[psi]: norm and local continuity stay
#   exact. lam = 1: quantum. lam -> 0: classical Hamilton-Jacobi fluid. Q ~
#   hbar^2, so lam acts as hbar_eff^2 / hbar^2 for the "quantum pressure", and
#   tunneling ~ exp(-const / sqrt(lam)) should vanish.
#   Caveat: a single-valued phase cannot hold two crossing streams, so where
#   incident and reflected flows overlap, the classical (lam -> 0) fluid is
#   only approximately represented (regularized near density nodes).
#
# Part 2: PROPAGATOR SURGERY (the Metrix walk, metrix.py): sites where the
#   potential makes the packet's reference energy classically forbidden get a
#   full-reflection coin (no hop continues into the region). Unitary, so norm
#   is exact; transmission through any barrier >= 2 sites wide is zero. The
#   limit: one reference energy per run, so it is all-or-nothing, not the
#   energy-resolved classical fraction. It removes tunneling only; ABOVE-
#   barrier wave reflection off sharp edges is a separate non-classical
#   effect, which smooth (adiabatic) barrier edges suppress.
#
# MEASURED: surgery: tunneling 0.25 -> 0.0000 (classical 0), norm exact.
#   Quantum-potential removal: does NOT suppress tunneling (~0.16 at
#   lam = 0.01 vs classical 0.017). Classical reflection is a caustic
#   (incident and reflected streams at one point, density piling up at the
#   turning point); one wavefunction has one phase, hence one velocity per
#   point, so the Q-free evolution is singular exactly where reflection must
#   happen. Multi-stream representations (several components, as in
#   "Schrodinger's Smoke") would be needed.

import argparse
import math

import numpy as np


# ----------------------------------------------------------------- Part 1

def part1(lams, N=4096, Lx=600.0, x0=-100.0, k0=1.0, sig=20.0, V0=0.55, width=3.0,
          dt=0.005, eps=1e-7):
    x = (np.arange(N) - N // 2) * (Lx / N)
    dx = Lx / N
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    V = np.where(np.abs(x) < width / 2, V0, 0.0)
    T = (abs(x0) + 3 * sig + 80) / k0
    nsteps = int(T / dt)
    psi_init = np.exp(-(x - x0) ** 2 / (4 * sig ** 2) + 1j * k0 * x)
    psi_init /= math.sqrt(np.sum(np.abs(psi_init) ** 2) * dx)

    # classical answer: fraction of |phi(k)|^2 with k^2/2 > V0 (and k > 0)
    phik = np.abs(np.fft.fft(psi_init)) ** 2
    classical = float(phik[(k > 0) & (k ** 2 / 2 > V0)].sum() / phik.sum())

    lap = -(k ** 2)

    def Q(psi):
        a = np.sqrt(np.abs(psi) ** 2 + eps ** 2)
        return -0.5 * np.real(np.fft.ifft(lap * np.fft.fft(a))) / a

    print(f"Part 1: continuum Schrodinger, packet E~{k0 ** 2 / 2:.3f} (sigma_x={sig}), "
          f"barrier V0={V0}, width={width}")
    print(f"  classical transmission (energy fraction above barrier): {classical:.4f}")
    print(f"{'lambda':>8} {'transmitted':>12} {'reflected':>10} {'norm drift':>11} {'T / classical':>14}")
    kin = np.exp(-0.5j * dt * k ** 2)
    out = []
    for lam in lams:
        psi = psi_init.copy()
        for _ in range(nsteps):
            W = -(1 - lam) * Q(psi) if lam < 1 else 0.0
            psi = psi * np.exp(-0.5j * dt * (V + W))
            psi = np.fft.ifft(kin * np.fft.fft(psi))
            W = -(1 - lam) * Q(psi) if lam < 1 else 0.0
            psi = psi * np.exp(-0.5j * dt * (V + W))
        rho = np.abs(psi) ** 2 * dx
        tr = float(rho[x > width / 2 + 5].sum())
        rf = float(rho[x < -width / 2 - 5].sum())
        nd = abs(rho.sum() - 1)
        out.append((lam, tr))
        print(f"{lam:8.3f} {tr:12.4f} {rf:10.4f} {nd:11.1e} {tr / classical:14.3f}")
    return classical, out


# ----------------------------------------------------------------- Part 2

def part2(L=600, m=0.3, k0=0.6, sig=25.0, width=6, dV=(-0.08, 0.04), shape="step", ramp=40):
    """1D Dirac walk. Dispersion: cos(w) = cos(m) cos(k), positive band
    w in [m, pi - m]. A potential V adds w -> w + V. Inside a barrier of
    height V0, a mode of energy w can propagate iff w - V0 >= m."""
    import metrix as mx

    def make_packet(lat):
        ks = 2 * np.pi * np.fft.fftfreq(L)
        w = np.arccos(np.cos(m) * np.cos(ks))
        # eigenvector of U(k) = S(k) C for the +w branch
        C = np.array([[math.cos(m), -1j * math.sin(m)], [-1j * math.sin(m), math.cos(m)]])
        amp = np.exp(-((ks - k0) ** 2) * sig ** 2) * np.exp(-1j * ks * (L // 4))
        phi = np.zeros((L, 2), complex)
        for i, kk in enumerate(ks):
            if amp[i] == 0:
                continue
            S = np.diag([np.exp(-1j * kk), np.exp(1j * kk)])
            ev, vec = np.linalg.eig(S @ C)
            j = int(np.argmin(np.abs(ev - np.exp(-1j * w[i]))))
            phi[i] = amp[i] * vec[:, j]
        psi = np.fft.ifft(phi, axis=0)
        return psi / np.linalg.norm(psi), ks, w, np.abs(amp) ** 2

    lat = mx.Lattice((L,))
    psi0, ks, w, wt = make_packet(lat)
    E_ref = float((w * wt).sum() / wt.sum())
    c = L // 2
    if shape == "smooth":
        width = width + 2 * ramp  # plateau of `width` sites plus two ramps
    print(f"\nPart 2: Metrix 1D Dirac walk, m={m}, packet energy E_ref={E_ref:.4f}, "
          f"{shape} barrier, {width} sites{f' (ramps {ramp})' if shape == 'smooth' else ''}")
    print(f"{'V0':>7} {'classical':>10} {'quantum walk':>13} {'surgery':>9} {'surgery mask':>13} {'norm drift':>11}")
    for d in dV:
        V0 = E_ref - m - d  # d > 0: E_ref - V0 > m (allowed); d < 0: forbidden at E_ref
        classical = float(wt[(ks > 0) & (w - V0 >= m)].sum() / wt.sum())
        xs = lat.x[0]
        if shape == "step":
            prof = ((xs >= c) & (xs < c + width)).astype(float)
        else:  # smooth: raised-cosine ramps up and down
            u = xs - c
            prof = np.clip(np.minimum(u, width - u) / ramp, 0, 1)
            prof = 0.5 - 0.5 * np.cos(np.pi * prof)
        barrier = prof > 0
        res = []
        for surgery in (False, True):
            lat.m[:] = m
            lat.V[:] = V0 * prof
            forbidden = barrier & (E_ref - V0 * prof < m)
            if surgery:
                lat.m[forbidden] = math.pi / 2  # full reflection: hops never continue inward
                lat.V[forbidden] = 0.0
            lat.invalidate()
            psi = psi0.copy()
            vg = math.sin(k0) * math.cos(m) / math.sin(E_ref)
            for _ in range(int((L // 4 + 4 * sig + 60) / max(vg, 0.2))):
                psi = mx.step1(lat, psi)
            rho = (np.abs(psi) ** 2).sum(-1)
            res.append((float(rho[c + width + 5:].sum()), abs(rho.sum() - 1), bool(forbidden.any())))
        (tq, nq, _), (ts, ns, fm) = res
        print(f"{V0:7.4f} {classical:10.4f} {tq:13.4f} {ts:9.4f} {('on' if fm else 'off'):>13} {max(nq, ns):11.1e}")
    print("  (surgery mask 'on' = barrier sites are forbidden at E_ref and reflect; 'off' = allowed, untouched)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=str, default="1,0.3,0.1,0.03,0.01")
    o = ap.parse_args()
    part1([float(v) for v in o.lams.split(",")])
    part2(shape="step")
    part2(shape="smooth")


if __name__ == "__main__":
    main()
