#!/usr/bin/env python3
# viscous.py -- norm-preserving "viscosity" for a single quantum particle,
# read as a locally conserved probability fluid.
#
# Madelung: psi = sqrt(rho) exp(iS), j = Im(psi* grad psi) (hbar = m = 1).
# Add a REAL, state-dependent potential W to the Hamiltonian:
#     i dpsi/dt = (H + W[psi]) psi
# A real potential is Hermitian at every instant, so:
#   * the norm is conserved exactly, and
#   * local continuity d(rho)/dt + div j = 0 holds exactly (j picks it up).
# For any real W:  d<H>/dt = integral( W div j ).   Choosing
#     W = -kappa * div j  = +kappa * d(rho)/dt
# gives  d<H>/dt = -kappa * integral( (div j)^2 ) <= 0:
# a bulk viscosity (resistance to the RATE of compression). Energy decreases
# monotonically until d(rho)/dt = 0 everywhere, i.e. a stationary state.
# The equation becomes nonlinear (W depends on psi) but stays norm-exact.
# Close relatives in the literature: the Doebner-Goldin nonlinear
# Schrodinger family, whose terms are built from div j / rho (the
# scale-invariant variant W = -kappa div j / rho also gives
# d<H>/dt = -kappa int (div j)^2 / rho <= 0, but is singular at nodes);
# Kostin's friction equation (linear drag, not viscosity); Gisin's equation
# (norm-preserving relaxation, but via a global <H>, so it breaks LOCAL
# continuity -- probability moves without a current). The form here keeps
# local continuity exact. Caveat: W = -kappa div j is not scale-invariant
# in psi, which matters for composite systems.
#
# Part A: continuum Schrodinger, split-step Fourier, harmonic trap, a
#   squeezed Gaussian that breathes. Checks: norm drift, monotone energy,
#   the energy-rate identity, relaxation toward the ground state.
#   RESULT: works. Norm exact (~1e-12), energy never rises, identity holds to
#   ~0.2% (finite dt), relaxes to the ground state (overlap 1.0000).
#   Explicit W behaves like diffusion: needs kappa*dt/dx^2 < ~1/2 (handled).
# Part C: same W for the continuum 1D Dirac equation.
#   RESULT: fails, for a physical reason. Single-particle Dirac energy has no
#   floor (the Dirac sea), and for negative-energy modes the group velocity
#   opposes the phase gradient, so W ANTI-diffuses them. W itself populates
#   the negative-energy sector (3e-32 -> ~0.5) and the evolution runs away.
#   A relativistic version needs a floor: e.g. dissipate the positive-energy-
#   projected energy (nonlocal over ~ a Compton wavelength), or stay in the
#   nonrelativistic regime.
# Part B: the Metrix quantum walk (metrix.py), with W from the lagged site
#   density change over TWO steps, W_t = kappa * (rho_t - rho_{t-2}) / 2,
#   applied as a site phase. (All amplitude hops every step, so on bipartite
#   lattices the density flickers between sublattices; a one-step difference
#   measures that flicker, not compression. Two steps compares like with
#   like in every dimension.) Checks: norm, damping of density "activity".
#   RESULT: exploratory, does NOT dissipate reliably (it can anti-damp). The
#   walk is a Dirac-type Floquet system, so Part C's obstruction applies, and
#   a site phase only acts through interference two steps later.

import argparse
import math

import numpy as np


# ------------------------------------------------------------- Part A

def part_a(kappas, N=512, Lx=24.0, dt=0.002, T=40.0, squeeze=0.35):
    x = (np.arange(N) - N // 2) * (Lx / N)
    dx = Lx / N
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    V = 0.5 * x ** 2
    ground = np.exp(-x ** 2 / 2).astype(complex)
    ground /= math.sqrt(np.sum(np.abs(ground) ** 2) * dx)

    def deriv(f):
        return np.fft.ifft(1j * k * np.fft.fft(f))

    def current(psi):
        return np.imag(np.conj(psi) * deriv(psi))

    def energy(psi):  # continuum normalization: sum |psi|^2 dx = 1
        kin = 0.5 * np.sum(np.abs(np.fft.fft(psi)) ** 2 * k ** 2) * dx / N
        return float(kin + np.sum(V * np.abs(psi) ** 2) * dx)

    def norm(psi):
        return math.sqrt(np.sum(np.abs(psi) ** 2) * dx)

    dt0 = dt
    print(f"Part A: continuum Schrodinger, harmonic trap, squeezed Gaussian (width x{squeeze}), "
          f"dt={dt}, T={T}")
    print(f"{'kappa':>6} {'norm drift':>11} {'E(0)':>7} {'E(T)':>7} {'max dE>0':>9} "
          f"{'rate-identity err':>17} {'|<g|psi>|^2':>12} {'breathing amp (last)':>21}")
    for kappa in kappas:
        # W acts like an explicitly integrated diffusion: stability needs
        # kappa * dt / dx^2 below ~1/2 (a numerical limit, not physics)
        dt = min(dt0, 0.4 * dx * dx / kappa) if kappa else dt0
        nsteps = int(T / dt)
        psi = np.exp(-x ** 2 / (2 * squeeze ** 2)).astype(complex)
        psi /= norm(psi)
        n0 = norm(psi)
        E_prev = energy(psi)
        E0 = E_prev
        max_up = 0.0
        ident_err = []
        widths = []
        for s in range(nsteps):
            divj = np.real(deriv(current(psi))) / 1.0
            W = -kappa * divj
            psi = psi * np.exp(-0.5j * dt * (V + W))
            psi = np.fft.ifft(np.exp(-0.5j * dt * k ** 2) * np.fft.fft(psi))
            divj2 = np.real(deriv(current(psi)))
            W2 = -kappa * divj2
            psi = psi * np.exp(-0.5j * dt * (V + W2))
            E = energy(psi)
            max_up = max(max_up, E - E_prev)
            if kappa and s % max(1, nsteps // 400) == 0:
                rate = -kappa * np.sum(divj2 ** 2) * dx
                if abs(rate) > 1e-2:  # only while the dissipation is significant
                    ident_err.append(abs((E - E_prev) / dt - rate) / abs(rate))
            E_prev = E
            if s % max(1, int(0.1 / dt)) == 0:
                widths.append(float(np.sqrt(np.sum(x ** 2 * np.abs(psi) ** 2) * dx)))
        w = np.array(widths[-len(widths) // 8:])
        amp = float(w.max() - w.min())
        fid = abs(np.vdot(ground, psi) * dx) ** 2
        ie = f"{np.median(ident_err):.1e}" if ident_err else "n/a"
        print(f"{kappa:6.2f} {abs(norm(psi) - n0):11.1e} {E0:7.4f} {E_prev:7.4f} "
              f"{max_up:9.1e} {ie:>17} {fid:12.4f} {amp:21.4f}")
    print("  (ground-state energy 0.5; 'max dE>0' = largest single-step energy increase;"
          " rate-identity err = |dE/dt + kappa*int(div j)^2| / rate, median)")


# ------------------------------------------------------------- Part C
# The same identity for the continuum 1D Dirac equation (Metrix's physics
# before lattice discretization): H = -i sigma_x d/dx + m sigma_z + V(x),
# rho = psi^dag psi, j = psi^dag sigma_x psi. For a real W,
# d<H>/dt = integral(W dj/dx) exactly as before, so W = -kappa dj/dx
# dissipates. Weak harmonic V with m large keeps Klein tunneling negligible.

def negative_energy_weight(psi, k, m, Ek):
    a, b = np.fft.fft(psi[0]), np.fft.fft(psi[1])
    a2 = 0.5 * (a - (k * b + m * a) / Ek)
    b2 = 0.5 * (b - (k * a - m * b) / Ek)
    return float((np.abs(a2) ** 2 + np.abs(b2) ** 2).sum() / (np.abs(a) ** 2 + np.abs(b) ** 2).sum())


def part_c(kappas, N=1024, Lx=48.0, m=5.0, omega=0.25, T=80.0, squeeze=0.4, positive=True):
    x = (np.arange(N) - N // 2) * (Lx / N)
    dx = Lx / N
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    V = 0.5 * m * omega ** 2 * x ** 2
    Ek = np.sqrt(k ** 2 + m ** 2)
    # exp(-i (k sigma_x + m sigma_z) dt) = cos(Ek dt) - i sin(Ek dt)/Ek (k sx + m sz)

    def kin_prop(dt):
        c, s_ = np.cos(Ek * dt), np.sin(Ek * dt) / Ek
        return c, s_

    def apply_kin(psi, c, s_):
        a, b = np.fft.fft(psi[0]), np.fft.fft(psi[1])
        a2 = c * a - 1j * s_ * (k * b + m * a)
        b2 = c * b - 1j * s_ * (k * a - m * b)
        return np.array([np.fft.ifft(a2), np.fft.ifft(b2)])

    def deriv(f):
        return np.fft.ifft(1j * k * np.fft.fft(f))

    def current(psi):
        return 2 * np.real(np.conj(psi[0]) * psi[1])

    def energy(psi):
        a, b = np.fft.fft(psi[0]), np.fft.fft(psi[1])
        kin = np.sum(np.real(np.conj(a) * (k * b + m * a) + np.conj(b) * (k * a - m * b))) * dx / N
        return float(kin + np.sum(V * (np.abs(psi) ** 2).sum(0)) * dx)

    def norm(psi):
        return math.sqrt(np.sum(np.abs(psi) ** 2) * dx)

    w0 = 1.0 / math.sqrt(m * omega)  # oscillator length
    print(f"\nPart C: continuum 1D Dirac, m={m}, harmonic V (omega={omega}), squeezed packet, T={T}, "
          f"initial state {'projected to positive energy' if positive else 'upper component only'}")
    print(f"{'kappa':>6} {'norm drift':>11} {'E(0)-m':>8} {'E(T)-m':>8} {'max dE>0':>9} "
          f"{'rate-identity err':>17} {'breathing amp (last)':>21} {'neg-E weight 0 -> T':>20}")
    for kappa in kappas:
        dt = 0.01 if not kappa else min(0.01, 0.4 * dx * dx / kappa)
        nsteps = int(T / dt)
        c, s_ = kin_prop(dt)
        g = np.exp(-x ** 2 / (2 * (squeeze * w0) ** 2))
        psi = np.array([g, 0 * g], complex)
        if positive:
            # project onto positive-energy free states: P+ = (1 + (k sx + m sz)/E)/2
            a, b = np.fft.fft(psi[0]), np.fft.fft(psi[1])
            a2 = 0.5 * (a + (k * b + m * a) / Ek)
            b2 = 0.5 * (b + (k * a - m * b) / Ek)
            psi = np.array([np.fft.ifft(a2), np.fft.ifft(b2)])
        psi /= norm(psi)
        n0 = norm(psi)
        neg0 = negative_energy_weight(psi, k, m, Ek)
        E0 = E_prev = energy(psi)
        max_up, errs, widths = 0.0, [], []
        for st in range(nsteps):
            W = -kappa * np.real(deriv(current(psi)))
            psi = psi * np.exp(-0.5j * dt * (V + W))
            psi = apply_kin(psi, c, s_)
            dj = np.real(deriv(current(psi)))
            psi = psi * np.exp(-0.5j * dt * (V - kappa * dj))
            E = energy(psi)
            max_up = max(max_up, E - E_prev)
            if kappa and st % max(1, nsteps // 400) == 0:
                rate = -kappa * np.sum(dj ** 2) * dx
                if abs(rate) > 1e-2:
                    errs.append(abs((E - E_prev) / dt - rate) / abs(rate))
            E_prev = E
            if st % max(1, int(0.25 / dt)) == 0:
                widths.append(float(np.sqrt(np.sum(x ** 2 * (np.abs(psi) ** 2).sum(0)) * dx)))
        wl = np.array(widths[-len(widths) // 8:])
        ie = f"{np.median(errs):.1e}" if errs else "n/a"
        print(f"{kappa:6.2f} {abs(norm(psi) - n0):11.1e} {E0 - m:8.4f} {E_prev - m:8.4f} {max_up:9.1e} "
              f"{ie:>17} {wl.max() - wl.min():21.4f} "
              f"{neg0:9.1e} -> {negative_energy_weight(psi, k, m, Ek):7.1e}")
    print(f"  (nonrelativistic ground energy above rest mass ~ omega/2 = {omega / 2:.4f})")


# ------------------------------------------------------------- Part B

def part_b(kappas, dims, steps, mode="predict"):
    import metrix as mx
    shape = {1: (200,), 2: (48, 48)}[dims]
    lat = mx.Lattice(shape)
    # hard-walled box: full-reflection coin (m = pi/2) near the edges, light
    # mass inside so the walk is Dirac-like rather than free streaming
    inside = np.ones(shape, bool)
    for a, L in enumerate(shape):
        inside &= (lat.x[a] > 4) & (lat.x[a] < L - 5)
    lat.m[:] = np.where(inside, 0.25, math.pi / 2)
    lat.k[:] = 0.15 if dims > 1 else 0.0
    c = tuple(L // 2 for L in shape)
    psi0 = np.zeros(shape + (lat.D,), complex)
    r2 = sum((lat.x[a] - c[a]) ** 2 for a in range(dims))
    env = np.exp(-r2 / (2 * 2.0 ** 2))
    for d in range(lat.D):
        psi0[..., d] = env
    psi0 /= np.linalg.norm(psi0)
    print(f"\nPart B: Metrix walk, {dims}D box {shape}, compressed packet released at center, W mode={mode}")
    print(f"{'kappa':>6} {'norm drift':>11} {'activity early':>15} {'activity late':>14} {'late/early':>10}")
    for kappa in kappas:
        psi = psi0.copy()
        r0 = (np.abs(psi) ** 2).sum(-1)
        hist = [r0, r0]
        act = []
        for t in range(steps):
            rho_now = (np.abs(psi) ** 2).sum(-1)
            if kappa and mode == "predict":
                # a site phase cannot change the NEXT density (each arriving
                # amplitude comes from one site), only the one after, through
                # interference: so look ahead two free steps
                ahead = mx.step1(lat, mx.step1(lat, psi))
                drho_w = 0.5 * ((np.abs(ahead) ** 2).sum(-1) - rho_now)
            else:
                drho_w = 0.5 * (rho_now - hist[-2])
            W = kappa * drho_w * np.prod(shape)  # scale-free: per-site density
            psi = psi * np.exp(-1j * W)[..., None]
            psi = mx.step1(lat, psi)
            rho = (np.abs(psi) ** 2).sum(-1)
            drho = 0.5 * (rho - hist[-1])
            act.append(float(np.abs(drho).sum()))
            hist = [hist[-1], rho]
        a = np.array(act)
        early = a[: steps // 10].mean()
        late = a[-steps // 10:].mean()
        print(f"{kappa:6.2f} {abs(np.linalg.norm(psi) - 1):11.1e} {early:15.4e} {late:14.4e} {late / early:10.4f}")
    print("  (activity = sum over sites of |rho_t - rho_{t-2}|/2; viscosity should drive it down)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappas", type=str, default="0,0.5,2")
    ap.add_argument("--walk-kappas", type=str, default="0,0.05,0.2")
    ap.add_argument("--dims", type=int, default=1, choices=[1, 2])
    ap.add_argument("--walk-steps", type=int, default=4000)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--dirac-kappas", type=str, default="0,0.5,2")
    ap.add_argument("--walk-mode", choices=["predict", "lag"], default="predict")
    o = ap.parse_args()
    part_a([float(x) for x in o.kappas.split(",")], T=o.T)
    part_c([float(x) for x in o.dirac_kappas.split(",")], positive=False)
    part_c([float(x) for x in o.dirac_kappas.split(",")], positive=True)
    part_b([float(x) for x in o.walk_kappas.split(",")], o.dims, o.walk_steps, o.walk_mode)


if __name__ == "__main__":
    main()
