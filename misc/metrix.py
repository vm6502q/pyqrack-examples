#!/usr/bin/env python3
# metrix.py -- skeleton revival of "Metrix": relativistic lattice quantum
# mechanics on a hexagonal lattice, as fast as a classical computer can do it.
#
# Dynamics: discrete-time quantum walk (QW) on the triangular ("hexagonal",
# 6-neighbor) lattice. Each site carries 6 internal states, one per direction
# of motion. One step = site-local coin, then every direction component hops
# one site along its direction. This is the lattice path integral: an
# amplitude is a sum over hop paths weighted by coin factors (the Feynman
# checkerboard generalizes to exactly this walk; in 1D it is the Dirac QW).
# Propagation speed is exactly 1 site/step, so the light cone is exact by
# construction and nothing needs truncating.
#
# Site-local physics, through a Hermitian generator on the 6 direction states:
#     H(x) = lapse(x) * ( m(x) R + k(x) K + V(x) I )
#   R = reflect each direction to its opposite (mass-like backscatter; in 1D
#       this is the Dirac mass term)
#   K = mix each direction with its two neighbors (isotropy / transverse mass)
#   V = scalar potential (phase)
#   lapse = HOOK for a curved background (local clock rate). It scales the
#       local generator. It is not a GR solver.
# R, K and I are all circulant on the 6-cycle of directions, so they commute
# and the DFT diagonalizes them. The coin exp(-i H) is exact and cheap.
#
# Multi-particle: a full two-particle tensor psi[q1,r1,d1,q2,r2,d2] with an
# optional contact interaction U (phase when both occupy one site). Statistics
# set by symmetrizing the initial state; the dynamics preserves the symmetry.
# Non-interacting runs also have a cheap exact path: evolve single-particle
# states and symmetrize analytically. The free tensor path is checked against
# it.
#
# Everything is numpy rolls and site-local 6x6 products, so each step maps
# 1:1 onto an OpenCL kernel (one work-item per site per direction).
#
# Integer time step k (jump / kstep_stencil): advance k light-crossings at
# once. On a uniform lattice the k-step propagator is diagonal in momentum,
# so jump() is EXACT for any k at the cost of one FFT pair plus log2(k)
# batched 6x6 products. kstep_stencil() gives the same propagator in real
# space, supported on exactly the radius-k hexagon (3k^2+3k+1 sites): the
# light-cone truncation is exact, and a domain-decomposed multi-device run
# needs one width-k halo exchange per k steps. Non-uniform lattices (site-
# dependent m, k, V, lapse) fall back to k exact single steps; splitting
# off the inhomogeneous part would be an approximation and is not done.

import argparse
import math

import numpy as np

DIRS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]  # axial (q, r)
D = 6
_F = np.exp(-2j * np.pi * np.outer(np.arange(D), np.arange(D)) / D) / math.sqrt(D)
_LAM_R = np.array([(-1.0) ** j for j in range(D)])
_LAM_K = np.array([2 * math.cos(2 * math.pi * j / D) for j in range(D)])


class Lattice:
    def __init__(self, Lq, Lr, dtype=np.complex128):
        self.Lq, self.Lr, self.dtype = Lq, Lr, dtype
        self.q, self.r = np.meshgrid(np.arange(Lq), np.arange(Lr), indexing="ij")
        z = np.zeros((Lq, Lr))
        self.m, self.k, self.V, self.lapse = z.copy(), z.copy(), z.copy(), np.ones((Lq, Lr))
        self._coin = None

    def coin(self):
        if self._coin is None:
            lam = self.lapse[..., None] * (self.m[..., None] * _LAM_R + self.k[..., None] * _LAM_K
                                           + self.V[..., None])
            ph = np.exp(-1j * lam)  # (Lq, Lr, 6) eigen-phases
            self._coin = np.einsum("ij,abj,jk->abik", _F.conj().T, ph, _F).astype(self.dtype)
        return self._coin

    def invalidate(self):
        self._coin = None

    def hexdist(self, q0, r0):
        dq = (self.q - q0 + self.Lq // 2) % self.Lq - self.Lq // 2
        dr = (self.r - r0 + self.Lr // 2) % self.Lr - self.Lr // 2
        return (np.abs(dq) + np.abs(dr) + np.abs(dq + dr)) // 2


def step1(lat, psi):
    """One single-particle step. psi: (Lq, Lr, 6)."""
    psi = np.einsum("abij,abj->abi", lat.coin(), psi)
    out = np.empty_like(psi)
    for d, (dq, dr) in enumerate(DIRS):
        out[:, :, d] = np.roll(psi[:, :, d], (dq, dr), axis=(0, 1))
    return out


def step2(lat, T, U=0.0):
    """One two-particle step. T: (Lq, Lr, 6, Lq, Lr, 6)."""
    C = lat.coin()
    T = np.einsum("abij,abjcdk->abicdk", C, T)
    T = np.einsum("cdkl,abicdl->abicdk", C, T)
    out = np.empty_like(T)
    for d, (dq, dr) in enumerate(DIRS):
        out[:, :, d] = np.roll(T[:, :, d], (dq, dr), axis=(0, 1))
    T = out
    out = np.empty_like(T)
    for d, (dq, dr) in enumerate(DIRS):
        out[..., d] = np.roll(T[..., d], (dq, dr), axis=(3, 4))
    T = out
    if U:
        N = lat.Lq * lat.Lr
        T4 = T.reshape(N, D, N, D)
        idx = np.arange(N)
        T4[idx, :, idx, :] *= np.exp(-1j * U)
        T = T4.reshape(T.shape)
    return T


# ------------------------------------------------------ integer time step k

def is_uniform(lat):
    return all(np.ptp(f) == 0 for f in (lat.m, lat.k, lat.V, lat.lapse))


def momentum_step(lat):
    """6x6 one-step matrix U(p) = Shift(p) @ Coin for every wavevector of the
    torus (uniform lattice only). Shape (Lq, Lr, 6, 6)."""
    C = lat.coin()[0, 0]
    pq = np.fft.fftfreq(lat.Lq)[:, None]
    pr = np.fft.fftfreq(lat.Lr)[None, :]
    S = np.stack([np.exp(-2j * np.pi * (pq * dq + pr * dr)) for dq, dr in DIRS], axis=-1)
    return S[..., :, None] * C[None, None]


def jump(lat, psi, k):
    """Advance a single-particle state by k steps (integer time step k).
    Uniform lattice: exact in one FFT pair plus log2(k) batched 6x6 products,
    for any k. Non-uniform lattice: k exact single steps (fallback)."""
    if k <= 0:
        return psi
    if not is_uniform(lat):
        for _ in range(k):
            psi = step1(lat, psi)
        return psi
    Uk = np.linalg.matrix_power(momentum_step(lat), k)
    f = np.fft.fft2(psi, axes=(0, 1))
    f = np.einsum("abij,abj->abi", Uk, f)
    return np.fft.ifft2(f, axes=(0, 1)).astype(lat.dtype)


def kstep_stencil(lat, k):
    """Explicit light-cone-truncated k-step propagator for a uniform lattice:
    kernel[(dq, dr)] = 6x6 amplitude block, over the hexagon of radius k.
    This is the object a domain-decomposed (multi-device) kernel applies,
    with a halo of width k exchanged once per k steps."""
    assert is_uniform(lat)
    q0, r0 = lat.Lq // 2, lat.Lr // 2
    cols = []
    for j in range(D):
        e = np.zeros((lat.Lq, lat.Lr, D), lat.dtype)
        e[q0, r0, j] = 1.0
        cols.append(jump(lat, e, k))
    G = np.stack(cols, axis=-1)  # (Lq, Lr, 6 out, 6 in)
    hd = lat.hexdist(q0, r0)
    sup = np.abs(G).sum(axis=(2, 3)) > 1e-12
    kern = {}
    for q, r in zip(*np.nonzero(hd <= k)):
        kern[(int(q - q0), int(r - r0))] = G[q, r]
    return kern, int(hd[sup].max()), int(sup.sum())


def apply_stencil(lat, kern, psi):
    out = np.zeros_like(psi)
    for (dq, dr), B in kern.items():
        out += np.roll(np.einsum("ij,abj->abi", B, psi), (dq, dr), axis=(0, 1))
    return out


def packet(lat, q0, d, sigma):
    """Gaussian in q, uniform in r (a line source), moving along direction d."""
    psi = np.zeros((lat.Lq, lat.Lr, D), dtype=lat.dtype)
    dq = (lat.q - q0 + lat.Lq // 2) % lat.Lq - lat.Lq // 2
    psi[:, :, d] = np.exp(-(dq ** 2) / (4 * sigma ** 2))
    return psi / np.linalg.norm(psi)


def two_particle(phi, chi, stats):
    T = np.einsum("abi,cdk->abicdk", phi, chi)
    if stats == "boson":
        T = T + np.einsum("abi,cdk->abicdk", chi, phi)
    elif stats == "fermion":
        T = T - np.einsum("abi,cdk->abicdk", chi, phi)
    return T / np.linalg.norm(T)


def p_same_side_tensor(lat, T, c):
    P = np.abs(T) ** 2
    left = (lat.q < c)[:, :, None]
    right = (lat.q > c)[:, :, None]
    L1 = left[:, :, :, None, None, None]
    R1 = right[:, :, :, None, None, None]
    L2 = left[None, None, None]
    R2 = right[None, None, None]
    return float((P * (L1 & L2)).sum() + (P * (R1 & R2)).sum())


def p_same_side_free(lat, phi, chi, c, stats):
    """Exact for non-interacting particles, from single-particle states."""
    out = 0.0
    for mask in (lat.q < c, lat.q > c):
        M = mask[:, :, None]
        pa = float((np.abs(phi) ** 2 * M).sum())
        pb = float((np.abs(chi) ** 2 * M).sum())
        x = abs(np.vdot(phi * M, chi)) ** 2
        ov = abs(np.vdot(phi, chi)) ** 2
        if stats == "dist":
            out += pa * pb
        else:
            s = 1 if stats == "boson" else -1
            out += (2 * pa * pb + s * 2 * x) / (2 + s * 2 * ov)
    return out


# ---------------------------------------------------------------- experiments

def check_light_cone(steps=10):
    lat = Lattice(41, 41)
    lat.m[:] = 0.4
    lat.k[:] = 0.3
    lat.V[:] = 0.1 * np.sin(lat.q / 3.0)
    psi = np.zeros((41, 41, D), complex)
    psi[20, 20, :] = 1 / math.sqrt(D)
    worst = 0
    for t in range(1, steps + 1):
        psi = step1(lat, psi)
        sup = np.abs(psi).sum(axis=2) > 0
        reach = int(lat.hexdist(20, 20)[sup].max())
        worst = max(worst, reach - t)
    print(f"light cone: max(support radius - t) over {steps} steps = {worst}  (must be <= 0); "
          f"norm = {np.linalg.norm(psi):.12f}")


def hom_setup(Lq, Lr, D_gap, theta, mass_bulk=0.0):
    lat = Lattice(Lq, Lr)
    c = Lq // 2
    lat.m[:] = mass_bulk
    lat.m[c, :] = theta  # scattering strip: R-mixing coin, theta = pi/4 -> 50/50
    return lat, c


def check_tensor_vs_free(Lq=24, Lr=2, sigma=1.5, U=0.0):
    lat, c = hom_setup(Lq, Lr, 0, math.pi / 4)
    gap = 5
    phi0 = packet(lat, c - gap, 0, sigma)
    chi0 = packet(lat, c + gap, 3, sigma)
    steps = 2 * gap
    res = {}
    for st in ("dist", "boson", "fermion"):
        T = two_particle(phi0, chi0, st)
        phi, chi = phi0, chi0
        for _ in range(steps):
            T = step2(lat, T, U)
            phi, chi = step1(lat, phi), step1(lat, chi)
        pt = p_same_side_tensor(lat, T, c)
        pf = p_same_side_free(lat, phi, chi, c, st)
        same_site_same_dir = 0.0
        if st == "fermion":
            N = Lq * Lr
            T4 = T.reshape(N, D, N, D)
            idx = np.arange(N)
            same_site_same_dir = float(np.abs(T4[idx, :, idx, :][:, np.arange(D), np.arange(D)]).max())
        res[st] = (pt, pf, same_site_same_dir, float(np.linalg.norm(T)))
    return res


def hom_scan(Lq, Lr, sigma, delays, gap):
    lat, c = hom_setup(Lq, Lr, gap, math.pi / 4)
    print(f"{'delay':>5} {'overlap':>8} {'P_same dist':>12} {'boson':>8} {'fermion':>8}")
    for tau in delays:
        phi = packet(lat, c - gap - tau, 0, sigma)
        chi = packet(lat, c + gap, 3, sigma)
        steps = gap + tau + gap + int(6 * sigma)
        for _ in range(steps):
            phi, chi = step1(lat, phi), step1(lat, chi)
        # mode overlap of the parts that left on the same side
        M = (lat.q < c)[:, :, None]
        a, b = phi * M, chi * M
        ov = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300)
        row = [p_same_side_free(lat, phi, chi, c, s) for s in ("dist", "boson", "fermion")]
        print(f"{tau:>5} {ov:8.4f} {row[0]:12.4f} {row[1]:8.4f} {row[2]:8.4f}")


def check_integer_timestep():
    import time
    print("integer time step k: exact FFT jump vs k sequential steps (uniform massive lattice)")
    lat = Lattice(64, 64)
    lat.m[:] = 0.35
    lat.k[:] = 0.2
    lat.V[:] = 0.05
    rng = np.random.default_rng(1)
    psi0 = rng.normal(size=(64, 64, D)) + 1j * rng.normal(size=(64, 64, D))
    psi0 /= np.linalg.norm(psi0)
    print(f"{'k':>5} {'max|diff|':>10} {'t_seq(s)':>9} {'t_jump(s)':>9} {'speedup':>8}")
    for k in (1, 4, 16, 64, 256):
        t0 = time.perf_counter()
        a = psi0
        for _ in range(k):
            a = step1(lat, a)
        t1 = time.perf_counter()
        b = jump(lat, psi0, k)
        t2 = time.perf_counter()
        print(f"{k:>5} {np.abs(a - b).max():10.1e} {t1 - t0:9.4f} {t2 - t1:9.4f} {(t1 - t0) / (t2 - t1):8.1f}")
    lat2 = Lattice(41, 41)
    lat2.m[:] = 0.35
    lat2.k[:] = 0.2
    for k in (1, 3, 6):
        kern, radius, nsup = kstep_stencil(lat2, k)
        a = lat2_psi = rng.normal(size=(41, 41, D)) + 0j
        for _ in range(k):
            a = step1(lat2, a)
        b = apply_stencil(lat2, kern, lat2_psi)
        print(f"stencil k={k}: support radius {radius} (= k), sites {nsup} "
              f"(hexagon 3k^2+3k+1 = {3 * k * k + 3 * k + 1}), max|stencil - steps| = {np.abs(a - b).max():.1e}")
    lat3, c = hom_setup(48, 2, 0, math.pi / 4)
    print(f"non-uniform lattice (scattering strip) -> fallback to exact steps: uniform={is_uniform(lat3)}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lq", type=int, default=160)
    ap.add_argument("--Lr", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--gap", type=int, default=20)
    ap.add_argument("--delays", type=str, default="0,2,4,6,8,12,16,24")
    ap.add_argument("--U", type=float, default=1.0, help="contact interaction for the tensor check")
    o = ap.parse_args()

    check_light_cone()
    check_integer_timestep()
    for U in (0.0, o.U):
        res = check_tensor_vs_free(U=U)
        for st, (pt, pf, z, nrm) in res.items():
            extra = f"  max|psi(x,d,x,d)| = {z:.1e}" if st == "fermion" else ""
            note = "(free-path value shown for reference only)" if U else ""
            print(f"two-particle tensor U={U:.1f} {st:8s} P_same={pt:.6f}  free-path={pf:.6f}  "
                  f"norm={nrm:.10f}{extra} {note}")
    print()
    hom_scan(o.Lq, o.Lr, o.sigma, [int(x) for x in o.delays.split(",")], o.gap)


if __name__ == "__main__":
    main()
