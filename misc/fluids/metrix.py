#!/usr/bin/env python3
# metrix.py -- skeleton revival of "Metrix": relativistic lattice quantum
# mechanics on close-packed ("hexagonal") lattices in 1, 2 or 3 spatial
# dimensions, as fast as a classical computer can do it.
#
#   dims=1: chain                         2 directions
#   dims=2: triangular (6-neighbor hex)   6 directions
#   dims=3: face-centered cubic (FCC)    12 directions (3D close packing)
# Coordinates are primitive-basis integers on a torus. Real-space basis
# vectors are used only to decide which directions are 60 degrees apart.
#
# Dynamics: discrete-time quantum walk. Each site carries one internal state
# per direction of motion. One step = site-local coin, then every direction
# component hops one site along its direction. This is the lattice path
# integral: an amplitude is a sum over hop paths weighted by coin factors (in
# 1D it is exactly the Feynman checkerboard / Dirac QW). Speed is exactly one
# site per step, so the light cone is exact by construction.
#
# Site-local physics, through a Hermitian generator on the direction states:
#     H(x) = lapse(x) * ( m(x) R + k(x) K + V(x) I )
#   R = reflect each direction to its opposite (Dirac-type mass/backscatter)
#   K = mix each direction with those 60 degrees away (2 in 2D, 4 in FCC,
#       none in 1D)
#   V = scalar potential (phase)
#   lapse = HOOK for a curved background (local clock rate). It scales the
#       local generator. It is not a GR solver.
# R and K commute in every dimension (both respect v -> -v), so one fixed
# basis diagonalizes them. The coin exp(-i H) is exact and cheap.
#
# Multi-particle: a full two-particle tensor psi[x1, d1, x2, d2] with an
# optional contact interaction U. Statistics set by symmetrizing the initial
# state; the dynamics preserves the symmetry. Non-interacting runs also have
# a cheap exact path: evolve single-particle states and symmetrize
# analytically. The free tensor path is checked against it.
#
# Integer time step k (jump / kstep_stencil): advance k light-crossings at
# once. On a uniform lattice the k-step propagator is diagonal in momentum,
# so jump() is EXACT for any k at the cost of one FFT pair plus log2(k)
# batched DxD products. kstep_stencil() gives the same propagator in real
# space, supported inside the lattice ball of radius k: the light-cone
# truncation is exact, and a domain-decomposed multi-device run needs one
# width-k halo exchange per k steps. Non-uniform lattices fall back to k
# exact single steps; splitting off the inhomogeneous part would be an
# approximation and is not done.
#
# Everything is numpy rolls and site-local DxD products, so each step maps
# 1:1 onto an OpenCL kernel (one work-item per site per direction).
#
# Sparse grids (Culler): tile-based culling updates only tiles holding
# amplitude plus their neighbors. The exact light cone makes this EXACT at
# threshold 0 (bitwise equal to the dense step); compute scales with the
# occupied region, not the grid. An optional threshold drops negligible
# tiles and records the discarded norm. Note jump() (FFT) fills the grid
# with roundoff, so after a jump use a small threshold to re-sparsify.
#
# Sparse STORAGE (SparseWalk): tile pool + small tile table + free list (the
# NanoVDB/SPGrid layout), coin computed on the fly from field functions, so
# memory and compute are both O(occupied tiles) and the grid can be far
# larger than RAM would allow densely. Exact at threshold 0.
# SparseWalk also carries the fluid knobs as site-local terms: pressure
# (W = g (s rho)^(gamma-1)), viscosity (W = kappa s d(rho_bar), with the
# time-filtered density rho_bar as a second tile channel), and tunneling
# surgery (a forbidden-site mask -> full-reflection coin). Each reproduces
# its standalone script (compress.py, viscous_walk.py, no_tunnel.py).
# Surgery is a toggle (tunneling_surgery, default on): off, the mask is
# ignored and masked sites keep their fields, so a barrier given as V is a
# finite one the fluid can quantum mechanically tunnel through.
# Active tiles come from an occupied-tile list maintained from each step's
# output (dilated by the 3^d neighbor offsets and deduplicated), so per-step
# cost scales with the fluid's extent, not the grid. Tile -> slot lookups go
# through a vectorized open-addressing hash table (TileHash), so memory
# scales with the fluid too: nothing in SparseWalk is sized by the grid.

import argparse
import math
import time

import numpy as np

DEFAULT_DTYPE = np.complex64  # 32-bit real and imaginary parts; pass np.complex128 for reference runs


def _real_dtype(cdtype):
    return np.float32 if np.dtype(cdtype) == np.complex64 else np.float64


_GEOM = {
    1: dict(basis=np.array([[1.0]]), half=[(1,)]),
    2: dict(basis=np.array([[1.0, 0.0], [0.5, math.sqrt(3) / 2]]),
            half=[(1, 0), (0, 1), (-1, 1)]),
    3: dict(basis=np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
            half=[(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 1, 0), (0, -1, 1), (-1, 0, 1)]),
}


class Geometry:
    def __init__(self, dims):
        g = _GEOM[dims]
        self.dims = dims
        half = g["half"]
        self.dirs = list(half) + [tuple(-x for x in v) for v in half]
        self.D = len(self.dirs)
        self.opp = [(i + self.D // 2) % self.D for i in range(self.D)]
        vec = np.array(self.dirs, float) @ g["basis"]
        n2 = (vec[0] @ vec[0])
        # real-space unit hop directions, and the primitive -> real map in
        # nearest-neighbor distances (the walk's velocity units)
        self.unit = vec / math.sqrt(n2)
        self.basis_nn = g["basis"] / math.sqrt(n2)
        R = np.zeros((self.D, self.D))
        K = np.zeros((self.D, self.D))
        for i in range(self.D):
            R[i, self.opp[i]] = 1.0
            for j in range(self.D):
                if i != j and abs(vec[i] @ vec[j] - n2 / 2) < 1e-9:
                    K[i, j] = 1.0
        assert np.allclose(R @ K, K @ R)
        # common eigenbasis: a generic combination splits all joint degeneracies
        _, Q = np.linalg.eigh(R + math.sqrt(2) * K + math.pi / 7 * np.eye(self.D) * 0)
        lr = np.einsum("ji,jk,ki->i", Q, R, Q)
        lk = np.einsum("ji,jk,ki->i", Q, K, Q)
        assert np.allclose(Q.T @ R @ Q, np.diag(lr)) and np.allclose(Q.T @ K @ Q, np.diag(lk))
        self.R, self.K, self.Q, self.lam_R, self.lam_K = R, K, Q, lr, lk


class Lattice:
    def __init__(self, shape, dtype=None):
        dtype = dtype or DEFAULT_DTYPE
        self.shape = tuple(shape)
        self.dims = len(self.shape)
        self.geo = Geometry(self.dims)
        self.D = self.geo.D
        self.N = int(np.prod(self.shape))
        self.dtype = dtype
        self.x = np.meshgrid(*[np.arange(L) for L in self.shape], indexing="ij")
        z = np.zeros(self.shape)
        self.m, self.k, self.V, self.lapse = z.copy(), z.copy(), z.copy(), np.ones(self.shape)
        self._coin = None
        self.axes = tuple(range(self.dims))

    def coin(self):
        if self._coin is None:
            g = self.geo
            lam = self.lapse[..., None] * (self.m[..., None] * g.lam_R + self.k[..., None] * g.lam_K
                                           + self.V[..., None])
            ph = np.exp(-1j * lam)
            self._coin = np.einsum("ij,...j,kj->...ik", g.Q, ph, g.Q).astype(self.dtype)
        return self._coin

    def invalidate(self):
        self._coin = None

    def ball(self, center, radius):
        """Graph distance from center (BFS over the direction set, on the torus)."""
        dist = np.full(self.shape, -1)
        front = np.zeros(self.shape, bool)
        front[tuple(center)] = True
        dist[front] = 0
        for t in range(1, radius + 1):
            nxt = np.zeros(self.shape, bool)
            for v in self.geo.dirs:
                nxt |= np.roll(front, v, axis=self.axes)
            nxt &= dist < 0
            dist[nxt] = t
            front = nxt
        return dist  # -1 = farther than radius


def step1(lat, psi):
    """One single-particle step. psi: shape + (D,)."""
    psi = np.einsum("...ij,...j->...i", lat.coin(), psi)
    out = np.empty_like(psi)
    for d, v in enumerate(lat.geo.dirs):
        out[..., d] = np.roll(psi[..., d], v, axis=lat.axes)
    return out


def step2(lat, T, U=0.0):
    """One two-particle step. T: shape + (D,) + shape + (D,)."""
    n, D, s = lat.N, lat.D, lat.dims
    C = lat.coin().reshape(n, D, D)
    full = T.shape
    T = np.einsum("aij,ajm->aim", C, T.reshape(n, D, n * D))
    T = np.einsum("bij,mbj->mbi", C, T.reshape(n * D, n, D)).reshape(full)
    out = np.empty_like(T)
    for d, v in enumerate(lat.geo.dirs):
        out[(slice(None),) * s + (d,)] = np.roll(T[(slice(None),) * s + (d,)], v, axis=tuple(range(s)))
    T = out
    out = np.empty_like(T)
    ax2 = tuple(range(s + 1, 2 * s + 1))
    for d, v in enumerate(lat.geo.dirs):
        out[..., d] = np.roll(T[..., d], v, axis=ax2)
    T = out
    if U:
        T4 = T.reshape(n, D, n, D)
        idx = np.arange(n)
        T4[idx, :, idx, :] *= np.exp(-1j * U)
        T = T4.reshape(full)
    return T


# ------------------------------------------------------ integer time step k

def is_uniform(lat):
    return all(np.ptp(f) == 0 for f in (lat.m, lat.k, lat.V, lat.lapse))


def momentum_step(lat):
    """DxD one-step matrix U(p) = Shift(p) @ Coin for every wavevector of the
    torus (uniform lattice only). Shape: shape + (D, D). Always built in
    complex128 (it is a precomputed kernel), whatever the state precision."""
    g = lat.geo
    o = (0,) * lat.dims
    lam = lat.lapse[o] * (lat.m[o] * g.lam_R + lat.k[o] * g.lam_K + lat.V[o])
    C = np.einsum("ij,j,kj->ik", g.Q, np.exp(-1j * lam), g.Q)
    ps = np.meshgrid(*[np.fft.fftfreq(L) for L in lat.shape], indexing="ij")
    S = np.stack([np.exp(-2j * np.pi * sum(p * c for p, c in zip(ps, v))) for v in lat.geo.dirs], axis=-1)
    return S[..., :, None] * C


def jump(lat, psi, k, out_dtype=None):
    """Advance a single-particle state by k steps (integer time step k).
    Uniform lattice: exact, one FFT pair plus log2(k) batched DxD products,
    for any k. Non-uniform lattice: k exact single steps (fallback)."""
    if k <= 0:
        return psi
    if not is_uniform(lat):
        for _ in range(k):
            psi = step1(lat, psi)
        return psi
    Uk = np.linalg.matrix_power(momentum_step(lat), k)
    f = np.fft.fftn(psi, axes=lat.axes)
    f = np.einsum("...ij,...j->...i", Uk, f)
    return np.fft.ifftn(f, axes=lat.axes).astype(out_dtype or lat.dtype)


def kstep_stencil(lat, k):
    """Explicit light-cone-truncated k-step propagator for a uniform lattice:
    kernel[offset] = DxD amplitude block, over the lattice ball of radius k.
    This is what a domain-decomposed (multi-device) kernel applies, with a
    halo of width k exchanged once per k steps."""
    assert is_uniform(lat)
    c = tuple(L // 2 for L in lat.shape)
    cols = []
    for j in range(lat.D):
        e = np.zeros(lat.shape + (lat.D,), np.complex128)
        e[c + (j,)] = 1.0
        cols.append(jump(lat, e, k, out_dtype=np.complex128))
    G = np.stack(cols, axis=-1)
    dist = lat.ball(c, k + 1)
    sup = np.abs(G).sum(axis=(-2, -1)) > 1e-12
    assert not (sup & ((dist < 0) | (dist > k))).any(), "support outside the light cone"
    kern = {tuple(int(i - ci) for i, ci in zip(idx, c)): G[idx].astype(lat.dtype)
            for idx in zip(*np.nonzero((dist >= 0) & (dist <= k)))}
    return kern, int(dist[sup].max()), int(sup.sum()), int(((dist >= 0) & (dist <= k)).sum())


def apply_stencil(lat, kern, psi):
    out = np.zeros_like(psi)
    for off, B in kern.items():
        out += np.roll(np.einsum("ij,...j->...i", B, psi), off, axis=lat.axes)
    return out


# ------------------------------------------------------- sparse-grid culling

class Culler:
    """Tile-based culling for single-particle steps on large, sparse grids.

    The grid is split into tiles of B sites per axis (each grid dimension
    must be a multiple of B). A step updates only ACTIVE tiles: tiles holding
    any amplitude, dilated by one tile in every direction. Because the walk
    moves content at most one site per step and B >= 1, nothing can reach a
    non-active tile in one step, so with threshold = 0 the result is EXACT
    (bitwise equal to the dense step). Each active tile is gathered with a
    1-site halo (periodic), coined, shifted, and its interior written back
    in place. Compute is O(active sites), not O(grid).

    threshold > 0 additionally drops tiles whose max site probability is at
    or below it (useful after an FFT jump, which leaves ~1e-30 roundoff
    everywhere); the discarded probability is accumulated in self.discarded.
    Memory is still a dense array; tile-dictionary storage would also make
    memory O(active), and is the natural next step."""

    def __init__(self, lat, B=16, threshold=0.0):
        for L in lat.shape:
            assert L % B == 0, f"grid dimension {L} is not a multiple of tile size {B}"
        self.lat, self.B, self.threshold = lat, B, threshold
        self.nt = tuple(L // B for L in lat.shape)
        self.discarded = 0.0
        self.active_history = []
        d = lat.dims
        self._offs = [o for o in np.ndindex(*([3] * d))]

    def _tile_view(self, a):
        # (L0, L1, ...) -> (nt0, B, nt1, B, ...)
        shp = []
        for n in self.nt:
            shp += [n, self.B]
        return a.reshape(shp)

    def _scan(self, psi):
        """One full-grid occupancy scan (first step only)."""
        d = self.lat.dims
        p = (np.abs(psi) ** 2).sum(-1)
        tmax = self._tile_view(p).max(axis=tuple(range(1, 2 * d, 2)))
        if self.threshold > 0:
            for t in np.argwhere((tmax > 0) & (tmax <= self.threshold)):
                sl = tuple(slice(i * self.B, (i + 1) * self.B) for i in t)
                self.discarded += float((np.abs(psi[sl]) ** 2).sum())
                psi[sl] = 0
        return tmax > self.threshold

    def step(self, psi):
        """One culled step, in place. After the first call, occupancy is
        tracked from the tiles just written (only they can hold amplitude),
        so no operation touches the whole grid."""
        lat, B = self.lat, self.B
        d = lat.dims
        if getattr(self, "_occ", None) is None or getattr(self, "_psi_id", None) != id(psi):
            self._occ = self._scan(psi)
            self._psi_id = id(psi)
        act = np.zeros_like(self._occ)
        for o in self._offs:
            act |= np.roll(self._occ, tuple(x - 1 for x in o), axis=tuple(range(d)))
        tiles = np.argwhere(act)
        n = len(tiles)
        self.active_history.append(n / int(np.prod(self.nt)))
        if n == 0:
            return psi
        ar = np.arange(B + 2)
        idx = []
        for a in range(d):
            base = tiles[:, a] * B - 1
            ia = (base[:, None] + ar[None, :]) % lat.shape[a]
            idx.append(ia.reshape((n,) + tuple(B + 2 if i == a else 1 for i in range(d))))
        idx = tuple(idx)
        patch = psi[idx]                          # (n, B+2, ..., D)
        coin = lat.coin()[idx]                    # (n, B+2, ..., D, D)
        patch = np.einsum("...ij,...j->...i", coin, patch)
        out = np.empty((n,) + (B,) * d + (lat.D,), dtype=psi.dtype)
        for k, v in enumerate(lat.geo.dirs):
            src = (slice(None),) + tuple(slice(1 - va, 1 - va + B) for va in v) + (k,)
            out[(Ellipsis, k)] = patch[src]
        prob = (np.abs(out) ** 2).sum(-1)
        tmax = prob.reshape(n, -1).max(axis=1)
        if self.threshold > 0:
            drop = (tmax > 0) & (tmax <= self.threshold)
            if drop.any():
                self.discarded += float(prob[drop].sum())
                out[drop] = 0
                tmax[drop] = 0
        ib = np.arange(B)
        widx = []
        for a in range(d):
            ia = tiles[:, a][:, None] * B + ib[None, :]
            widx.append(ia.reshape((n,) + tuple(B if i == a else 1 for i in range(d))))
        psi[tuple(widx)] = out
        occ = np.zeros_like(self._occ)
        keep = tiles[tmax > 0]
        occ[tuple(keep.T)] = True
        self._occ = occ
        return psi



class TileHash:
    """Open-addressing hash table (linear probing), tile key -> pool slot,
    with every operation vectorized over a batch of keys. Memory O(occupied
    tiles); the standard GPU hash-table design (cuCollections / slab-hash
    style). Keys are linearized tile coordinates (int64). Missing keys look up
    as slot 0 (the sentinel). Load factor kept <= 1/2; deletions leave
    tombstones, cleared on the next rehash."""
    EMPTY, DEAD = -1, -2
    _MUL = np.uint64(0x9E3779B97F4A7C15)  # Fibonacci hashing

    def __init__(self, cap=64):
        self._alloc(cap)

    def _alloc(self, cap):
        cap = 1 << max(4, int(cap - 1).bit_length())
        self.keys = np.full(cap, self.EMPTY, np.int64)
        self.vals = np.zeros(cap, np.int64)
        self.count = 0
        self.dead = 0
        self._shift = np.uint64(64 - (cap.bit_length() - 1))
        self._mask = cap - 1

    def _h(self, k):
        with np.errstate(over="ignore"):
            return ((k.astype(np.uint64) * self._MUL) >> self._shift).astype(np.int64)

    def get(self, q):
        q = np.asarray(q, np.int64).ravel()
        out = np.zeros(len(q), np.int64)
        idx = np.arange(len(q))
        pos = self._h(q)
        while len(idx):
            k = self.keys[pos]
            hit = k == q[idx]
            out[idx[hit]] = self.vals[pos[hit]]
            cont = ~hit & (k != self.EMPTY)
            idx, pos = idx[cont], (pos[cont] + 1) & self._mask
        return out

    def put(self, ks, vs):
        """Insert keys that are NOT already present (and unique)."""
        ks = np.asarray(ks, np.int64).ravel()
        vs = np.asarray(vs, np.int64).ravel()
        if len(ks) == 0:
            return
        if 2 * (self.count + self.dead + len(ks)) > len(self.keys):
            self._rehash(4 * (self.count + len(ks)))
        idx = np.arange(len(ks))
        pos = self._h(ks)
        while len(idx):
            k = self.keys[pos]
            fi = np.nonzero((k == self.EMPTY) | (k == self.DEAD))[0]
            done = np.zeros(len(idx), bool)
            if len(fi):
                _, first = np.unique(pos[fi], return_index=True)  # one winner per free cell
                win = fi[first]
                tgt = pos[win]
                self.dead -= int((self.keys[tgt] == self.DEAD).sum())
                self.keys[tgt] = ks[idx[win]]
                self.vals[tgt] = vs[idx[win]]
                self.count += len(win)
                done[win] = True
            idx, pos = idx[~done], (pos[~done] + 1) & self._mask

    def delete(self, ks):
        ks = np.asarray(ks, np.int64).ravel()
        idx = np.arange(len(ks))
        pos = self._h(ks)
        while len(idx):
            k = self.keys[pos]
            hit = k == ks[idx]
            self.keys[pos[hit]] = self.DEAD
            nh = int(hit.sum())
            self.count -= nh
            self.dead += nh
            cont = ~hit & (k != self.EMPTY)
            idx, pos = idx[cont], (pos[cont] + 1) & self._mask

    def items(self):
        live = self.keys >= 0
        return self.keys[live], self.vals[live]

    def _rehash(self, cap):
        k, v = self.items()
        self._alloc(max(cap, 16))
        self.put(k, v)

    @property
    def nbytes(self):
        return self.keys.nbytes + self.vals.nbytes


class SparseWalk:
    """Single-particle walk with SPARSE TILE STORAGE (memory and compute both
    O(occupied tiles), independent of the grid size).

    GPU-friendly layout (the NanoVDB / SPGrid pattern):
      pool[slot, (B,)*d, D]    amplitudes of occupied tiles; slot 0 is a
                               permanent all-zeros sentinel
      fpool[slot, (B,)*d, 4]   CACHED fields (m, k, V, lapse) per site, with
                               the reflect mask folded in; evaluated once when
                               a tile is allocated (absent if all fields are
                               constant)
      rbar[slot, (B,)*d]       filtered density (viscosity only)
      table                    TileHash: linearized tile coords -> slot
                               (missing = 0); memory O(occupied tiles)
      free                     stack of reusable slots
    One step: per active tile (occupied tiles dilated by one), assemble the
    tile plus a 1-site halo from 3^d contiguous neighbor SLABS through the table
    (empty -> sentinel zeros; halo fields in empty tiles never matter since
    their amplitude is zero), apply the coin as two dense matmuls
    ((psi Q) * phases) Q^T, shift, add the pressure/viscosity phase, write
    back. On a GPU: one work-group per active tile, halo slabs into local
    memory, phases computed per site from the cached fields.

    Precision: complex64 by default (DEFAULT_DTYPE); every intermediate is
    kept in the matching real precision. Exact light-cone culling at
    threshold 0."""

    def __init__(self, shape, B=8, m=0.0, k=0.0, V=0.0, lapse=1.0, threshold=0.0,
                 dtype=None, pressure=None, viscosity=None, reflect=None, tunneling_surgery=True):
        """pressure  = dict(g, gamma=2, scale): W += g * (scale*rho)**(gamma-1)
                       (conservative equation of state, see compress.py)
        viscosity = dict(kappa, alpha=0.05, scale): W += kappa*scale*(rbar_new - rbar_old),
                       rbar = time-filtered density (see viscous_walk.py)
        reflect   = callable(*coords) -> bool mask of classically forbidden
                       sites: full-reflection coin there (see no_tunnel.py)
        tunneling_surgery = apply the reflect mask (default True). False
                       ignores the mask: masked sites keep their fields, so a
                       barrier given in V is finite and the fluid can tunnel
                       through it (the uncut quantum walk). A mask with no V
                       there is then transparent.
        Fields m, k, V, lapse: constants or vectorized callables(*coords).
        rho is the per-site probability |psi|^2; `scale` converts it to the
        density units the knob is calibrated in (e.g. number of sites)."""
        self.shape = tuple(shape)
        self.dims = len(self.shape)
        for L in self.shape:
            assert L % B == 0, f"grid dimension {L} is not a multiple of tile size {B}"
        self.geo = Geometry(self.dims)
        self.D = self.geo.D
        self.dtype = np.dtype(dtype or DEFAULT_DTYPE)
        self.rdtype = _real_dtype(self.dtype)
        self.B, self.threshold = B, threshold
        self.nt = tuple(L // B for L in self.shape)
        self.fields = dict(m=m, k=k, V=V, lapse=lapse)
        self.pressure, self.viscosity = pressure, viscosity
        self.tunneling_surgery = bool(tunneling_surgery)
        self.reflect = reflect if self.tunneling_surgery else None  # surgery off: mask unused
        self.uniform = all(not callable(f) for f in self.fields.values()) and self.reflect is None
        assert float(np.prod([float(n) for n in self.nt])) < 2.0 ** 62, "tile key space exceeds int64"
        self.table = TileHash()
        tile = (B,) * self.dims
        self.pool = np.zeros((1,) + tile + (self.D,), self.dtype)
        self.fpool = None if self.uniform else np.zeros((1,) + tile + (4,), self.rdtype)
        self.rbar = np.zeros((1,) + tile, self.rdtype) if viscosity else None
        self.free = []
        self.discarded = 0.0
        self.active_history = []
        self._offs = [tuple(x - 1 for x in o) for o in np.ndindex(*([3] * self.dims))]
        self._center = self._offs.index((0,) * self.dims)
        self._off_arr = np.array(self._offs, dtype=np.int64)          # (3^d, d)
        self._nt_arr = np.array(self.nt, dtype=np.int64)
        # ACTIVE-TILE LIST: coordinates of occupied tiles (tiles holding a
        # slot), maintained from each step's output, so finding the active
        # set never scans the tile table
        self.occ = np.zeros((0, self.dims), dtype=np.int64)
        g = self.geo
        self.Q = g.Q.astype(self.rdtype)
        self.QT = np.ascontiguousarray(self.Q.T)
        self.lamR = g.lam_R.astype(self.rdtype)
        self.lamK = g.lam_K.astype(self.rdtype)
        if self.uniform:
            f = self.fields
            lam = (f["lapse"] * (f["m"] * g.lam_R + f["k"] * g.lam_K + f["V"])).astype(self.rdtype)
            self._ph = self._cis(lam)

    # -- helpers
    def _cis(self, lam):
        """exp(-i lam) in the working complex precision (no float64 detour)."""
        out = np.empty(lam.shape, self.dtype)
        out.real = np.cos(lam)
        out.imag = -np.sin(lam)
        return out

    def _alloc(self, count):
        need = count - len(self.free)
        if need > 0:
            start = self.pool.shape[0]
            grow = max(need, start)  # amortized doubling
            self.pool = np.concatenate([self.pool, np.zeros((grow,) + self.pool.shape[1:], self.dtype)])
            if self.fpool is not None:
                self.fpool = np.concatenate([self.fpool, np.zeros((grow,) + self.fpool.shape[1:], self.rdtype)])
            if self.rbar is not None:
                self.rbar = np.concatenate([self.rbar, np.zeros((grow,) + self.rbar.shape[1:], self.rdtype)])
            self.free.extend(range(start + grow - 1, start - 1, -1))
        return np.array([self.free.pop() for _ in range(count)], dtype=np.int64)

    def _init_fields(self, slots, tiles):
        """Evaluate the (static) fields once for newly allocated tiles."""
        if self.fpool is None or len(slots) == 0:
            return
        B, d, n = self.B, self.dims, len(slots)
        X = []
        for a in range(d):
            xa = tiles[:, a, None] * B + np.arange(B)[None, :]
            X.append(xa.reshape((n,) + tuple(B if i == a else 1 for i in range(d))))
        X = np.broadcast_arrays(*X)
        vals = [np.broadcast_to(self._field(f, X), X[0].shape).astype(np.float64)
                for f in ("m", "k", "V", "lapse")]
        if self.reflect is not None:
            mask = np.broadcast_to(self.reflect(*X), X[0].shape)
            vals[0] = np.where(mask, math.pi / 2, vals[0])  # coin = -i R: full reflection
            vals[1] = np.where(mask, 0.0, vals[1])
            vals[2] = np.where(mask, 0.0, vals[2])
            vals[3] = np.where(mask, 1.0, vals[3])
        self.fpool[slots] = np.stack(vals, -1).astype(self.rdtype)

    def _field(self, name, X):
        f = self.fields[name]
        return f(*X) if callable(f) else f

    def _key(self, tiles):
        """Linearize tile coordinates, shape (..., d) -> (...)."""
        return np.ravel_multi_index(tuple(np.moveaxis(np.asarray(tiles, np.int64), -1, 0)), self.nt)

    def slot_of(self, tiles):
        tiles = np.asarray(tiles, np.int64)
        return self.table.get(self._key(tiles)).reshape(tiles.shape[:-1])

    def tiles_and_slots(self):
        k, v = self.table.items()
        return np.stack(np.unravel_index(k, self.nt), axis=1).astype(np.int64), v

    def _rebuild_occ(self):
        """Cold path (set_region / from_dense / pruning): read the table."""
        self.occ = self.tiles_and_slots()[0]

    def _active_tiles(self):
        """Occupied tiles dilated by one tile, deduplicated, in row-major
        order. Cost O(occupied * 3^d * log), independent of the grid size."""
        if len(self.occ) == 0:
            return self.occ
        cand = (self.occ[:, None, :] + self._off_arr[None, :, :]) % self._nt_arr
        lin = np.ravel_multi_index(tuple(cand.reshape(-1, self.dims).T), self.nt)
        lin = np.unique(lin)
        return np.stack(np.unravel_index(lin, self.nt), axis=1).astype(np.int64)

    def _neighbor_slots(self, tiles):
        nb = (tiles[None, :, :] + self._off_arr[:, None, :]) % self._nt_arr   # (3^d, n, d)
        sl = self.table.get(self._key(nb)).reshape(len(self._offs), len(tiles))
        return list(sl)

    def _gather(self, pool, nslots):
        """Tile + 1-site halo from 3^d contiguous neighbor slabs."""
        B, d = self.B, self.dims
        n = len(nslots[0])
        patch = np.empty((n,) + (B + 2,) * d + pool.shape[1 + d:], pool.dtype)
        for o, sl in zip(self._offs, nslots):
            src = tuple(slice(B - 1, B) if oa < 0 else (slice(0, B) if oa == 0 else slice(0, 1)) for oa in o)
            dst = tuple(slice(0, 1) if oa < 0 else (slice(1, B + 1) if oa == 0 else slice(B + 1, B + 2)) for oa in o)
            patch[(slice(None),) + dst] = pool[(sl,) + src]
        return patch

    # -- storage API
    def nbytes(self):
        used = self.pool.shape[0] - len(self.free)
        extra = sum(a.nbytes for a in (self.fpool, self.rbar) if a is not None)
        return dict(pool_bytes=self.pool.nbytes, aux_bytes=extra, used_tiles=used - 1,
                    table_bytes=self.table.nbytes,
                    dense_equivalent=int(np.prod(self.shape)) * self.D * self.dtype.itemsize)

    def set_region(self, lo, values):
        """Write a box of values (shape box + (D,)) with lower corner lo."""
        values = np.asarray(values)
        box = values.shape[:-1]
        coords = np.meshgrid(*[(lo[a] + np.arange(box[a])) % self.shape[a] for a in range(self.dims)],
                             indexing="ij")
        t = tuple(c // self.B for c in coords)
        l = tuple(c % self.B for c in coords)
        tiles = np.unique(np.stack([x.ravel() for x in t], 1), axis=0)
        new = tiles[self.slot_of(tiles) == 0]
        if len(new):
            slots = self._alloc(len(new))
            self.pool[slots] = 0
            if self.rbar is not None:
                self.rbar[slots] = 0
            self.table.put(self._key(new), slots)
            self._init_fields(slots, new)
        site_slot = self.slot_of(np.stack(t, -1))
        self.pool[(site_slot,) + l] = values.astype(self.dtype)
        if self.rbar is not None:
            self.rbar[(site_slot,) + l] = (np.abs(values) ** 2).sum(-1)
        self._rebuild_occ()

    def from_dense(self, psi):
        self.set_region((0,) * self.dims, psi)
        self._prune_all()
        return self

    def current_dense(self):
        """Probability current j = sum_d e_d |psi_d|^2, shape (*shape, dims),
        real-space axes, nearest-neighbor distances per step (e_d = geo.unit).
        Each component hops exactly one site per step, so j summed over the
        grid is exactly the last step's center-of-mass displacement, and
        j / rho is the local fluid velocity (|j| <= rho). Instantaneous j
        trembles at the Compton frequency (Zitterbewegung) wherever there is
        negative-branch content; time-filter it for a smooth flow field."""
        psi = self.to_dense()
        return (np.abs(psi) ** 2) @ self.geo.unit

    def to_dense(self):
        out = np.zeros(self.shape + (self.D,), self.dtype)
        tiles, slots = self.tiles_and_slots()
        for t, s_ in zip(tiles, slots):
            sl = tuple(slice(i * self.B, (i + 1) * self.B) for i in t)
            out[sl] = self.pool[s_]
        return out

    def _prune_all(self):
        tiles, slots = self.tiles_and_slots()
        dead = [i for i, s_ in enumerate(slots)
                if not np.any(self.pool[s_]) and (self.rbar is None or not np.any(self.rbar[s_]))]
        if dead:
            self.table.delete(self._key(tiles[dead]))
            self.free.extend(int(slots[i]) for i in dead)
        self._rebuild_occ()

    def norm(self):
        used = self.table.items()[1]
        return float(np.sqrt((np.abs(self.pool[used].astype(np.complex128)) ** 2).sum()))

    # -- one step
    def step(self):
        B, d, D, g = self.B, self.dims, self.D, self.geo
        tiles = self._active_tiles()
        n = len(tiles)
        self.active_history.append(n / int(np.prod(self.nt)))
        if n == 0:
            return
        nslots = self._neighbor_slots(tiles)
        cur = nslots[self._center].copy()
        patch = self._gather(self.pool, nslots)            # (n, B+2, ..., D)
        if self.uniform:
            ph = self._ph                                  # (D,)
        else:
            F = self._gather(self.fpool, nslots)           # (n, B+2, ..., 4)
            lam = F[..., 3:4] * (F[..., 0:1] * self.lamR + F[..., 1:2] * self.lamK + F[..., 2:3])
            ph = self._cis(lam).reshape(-1, D)
        flat = patch.reshape(-1, D)
        flat = ((flat @ self.Q) * ph) @ self.QT            # coin: Q diag(ph) Q^T, as two matmuls
        patch = flat.reshape(patch.shape)
        out = np.empty((n,) + (B,) * d + (D,), self.dtype)
        for kk, v in enumerate(g.dirs):
            src = (slice(None),) + tuple(slice(1 - va, 1 - va + B) for va in v) + (kk,)
            out[(Ellipsis, kk)] = patch[src]
        site_p = (out.real ** 2 + out.imag ** 2).sum(-1)    # (n, B, ..., B), real precision
        rb_new = None
        if self.pressure or self.viscosity:
            W = np.zeros(site_p.shape, self.rdtype)
            if self.pressure:
                pr = self.pressure
                W += self.rdtype(pr["g"]) * (self.rdtype(pr.get("scale", 1.0)) * site_p) ** \
                    self.rdtype(pr.get("gamma", 2.0) - 1)
            if self.viscosity:
                vi = self.viscosity
                a = self.rdtype(vi.get("alpha", 0.05))
                rb_old = self.rbar[cur]                      # empty tiles -> sentinel zeros
                rb_new = (1 - a) * rb_old + a * site_p
                W += self.rdtype(vi["kappa"] * vi.get("scale", 1.0)) * (rb_new - rb_old)
            out *= self._cis(W)[..., None]
        prob = site_p.reshape(n, -1)
        tmax = prob.max(axis=1)
        if self.threshold > 0:
            drop = (tmax > 0) & (tmax <= self.threshold)
            self.discarded += float(prob[drop].sum())
            out[drop] = 0
            tmax[drop] = 0
        keep = tmax > 0
        if rb_new is not None:  # a tile also lives while its filtered density does
            keep |= rb_new.reshape(n, -1).max(axis=1) > 1e-30
        gone = (~keep) & (cur > 0)
        if gone.any():
            gslots = cur[gone]
            self.pool[gslots] = 0
            if self.rbar is not None:
                self.rbar[gslots] = 0
            self.free.extend(int(s_) for s_ in gslots)
            self.table.delete(self._key(tiles[gone]))
        newt = keep & (cur == 0)
        if newt.any():
            ns = self._alloc(int(newt.sum()))
            cur[newt] = ns
            self.table.put(self._key(tiles[newt]), ns)
            self._init_fields(ns, tiles[newt])
        self.pool[cur[keep]] = out[keep]
        if rb_new is not None:
            self.rbar[cur[keep]] = rb_new[keep]
        self.occ = tiles[keep]   # the new occupied set is exactly the kept tiles


def check_sparse(big=False):
    rng = np.random.default_rng(5)
    for dims, shape, steps in ((1, (256,), 80), (2, (64, 64), 30), (3, (32, 32, 32), 14)):
        fm = lambda *X: 0.3 + 0.1 * np.sin(X[0] / 4.0)
        fV = lambda *X: 0.05 * np.cos(sum(X) / 6.0)
        lat = Lattice(shape, dtype=np.complex128)
        lat.m[:] = fm(*lat.x)
        lat.k[:] = 0.2
        lat.V[:] = fV(*lat.x)
        c = tuple(L // 2 for L in shape)
        psi = np.zeros(shape + (lat.D,), complex)
        psi[c] = rng.normal(size=lat.D) + 1j * rng.normal(size=lat.D)
        psi /= np.linalg.norm(psi)
        a = psi.copy()
        for _ in range(steps):
            a = step1(lat, a)
        for dt_ in (np.complex128, np.complex64):
            sw = SparseWalk(shape, B=8, m=fm, k=0.2, V=fV, dtype=dt_).from_dense(psi)
            for _ in range(steps):
                sw.step()
            print(f"  sparse {dims}D {shape}, {steps} steps, site-dependent m and V, "
                  f"{np.dtype(dt_).name:>10}: max|sparse - dense(c128)| = "
                  f"{np.abs(sw.to_dense() - a).max():.1e}, norm drift {abs(sw.norm() - 1):.1e}")
    if not big:
        return
    for shape, B, steps, label in (((1 << 24,), 64, 300, "1D 16.8M sites"),
                                   ((16384, 16384), 16, 60, "2D 16384^2"),
                                   ((512, 512, 512), 8, 20, "3D 512^3")):
        dims = len(shape)
        sw = SparseWalk(shape, B=B, m=0.35, k=0.2)  # default precision (complex64)
        c = tuple(L // 2 for L in shape)
        sw.set_region(c, np.full((1,) * dims + (sw.D,), 1 / math.sqrt(sw.D)))
        t0 = time.perf_counter()
        for _ in range(steps):
            sw.step()
        dt = time.perf_counter() - t0
        nb = sw.nbytes()
        print(f"  sparse {label} ({steps} steps from a point): {dt:.2f}s, "
              f"storage {nb['pool_bytes'] / 2**20:.1f} MiB pool + {nb['table_bytes'] / 2**20:.1f} MiB table "
              f"vs {nb['dense_equivalent'] / 2**30:.1f} GiB dense ({sw.dtype.name}); "
              f"norm drift {abs(sw.norm() - 1):.1e}")


def check_sparse_physics(big=False, dtype=np.complex128):
    """SparseWalk with pressure, viscosity and surgery vs dense references
    that follow compress.py, viscous_walk.py and no_tunnel.py step for step."""
    # pressure: bump on a uniform k = 0 background (compress.py)
    L, m, g = 3000, 0.3, 0.01
    lat = Lattice((L,), dtype=np.complex128)
    lat.m[:] = m
    x = lat.x[0].astype(float)
    amp = np.sqrt(1 + 0.05 * np.exp(-((x - L // 2) ** 2) / (2 * 40.0 ** 2)))
    psi = np.stack([amp, amp], -1).astype(complex) / math.sqrt(2)
    psi /= np.linalg.norm(psi)
    sw = SparseWalk((L,), B=8, m=m, pressure=dict(g=g, gamma=2.0, scale=L), dtype=dtype).from_dense(psi)
    a = psi.copy()
    for _ in range(400):
        a = step1(lat, a)
        a *= np.exp(-1j * g * L * (np.abs(a) ** 2).sum(-1))[:, None]
        sw.step()
    tag = np.dtype(dtype).name
    print(f"  [{tag}] pressure  (vs compress.py loop, 400 steps): max|sparse - dense(c128)| = "
          f"{np.abs(sw.to_dense() - a).max():.1e}, norm drift {abs(sw.norm() - 1):.1e}")

    # viscosity: breathing packet in a harmonic trap (viscous_walk.py)
    L, kappa, alpha, ktrap = 800, 0.1, 0.05, 1e-5
    lat = Lattice((L,), dtype=np.complex128)
    lat.m[:] = m
    x = lat.x[0].astype(float)
    Vt = lambda X: 0.5 * ktrap * (X - L // 2) ** 2
    lat.V[:] = Vt(x)
    import viscous_walk as vw
    ks, w, up, dn = vw.branch_vectors(L, m)
    env = np.exp(-(ks ** 2) * 100.0) * np.exp(-1j * ks * (L // 2))
    psi = np.fft.ifft(env[:, None] * up, axis=0)
    psi /= np.linalg.norm(psi)
    sw = SparseWalk((L,), B=8, m=m, V=Vt, viscosity=dict(kappa=kappa, alpha=alpha, scale=L),
                    dtype=dtype).from_dense(psi)
    a = psi.copy()
    rbar = (np.abs(a) ** 2).sum(-1)
    for _ in range(3000):
        a = step1(lat, a)
        r = (np.abs(a) ** 2).sum(-1)
        new = (1 - alpha) * rbar + alpha * r
        a *= np.exp(-1j * kappa * L * (new - rbar))[:, None]
        rbar = new
        sw.step()
    wid = lambda p: float(np.sqrt(((np.abs(p) ** 2).sum(-1) * (x - L // 2) ** 2).sum()))
    print(f"  [{tag}] viscosity (vs viscous_walk.py loop, 3000 steps): max|sparse - dense(c128)| = "
          f"{np.abs(sw.to_dense() - a).max():.1e}, width {wid(sw.to_dense()):.2f} (dense {wid(a):.2f})")

    # surgery: step barrier forbidden at the packet energy (no_tunnel.py)
    import no_tunnel as nt  # noqa: F401  (same construction as Part 2 there)
    L, width, V0 = 600, 6, 0.4425
    c = L // 2
    lat = Lattice((L,), dtype=np.complex128)
    bar = (lat.x[0] >= c) & (lat.x[0] < c + width)
    lat.m[:] = np.where(bar, math.pi / 2, m)
    lat.V[:] = 0.0
    ks, w, up, dn = vw.branch_vectors(L, m)
    env = np.exp(-((ks - 0.6) ** 2) * 625.0) * np.exp(-1j * ks * (L // 4))
    psi = np.fft.ifft(env[:, None] * up, axis=0)
    psi /= np.linalg.norm(psi)
    sw = SparseWalk((L,), B=8, m=m, V=lambda X: np.where((X >= c) & (X < c + width), V0, 0.0),
                    reflect=lambda X: (X >= c) & (X < c + width), dtype=dtype).from_dense(psi)
    a = psi.copy()
    nsteps = 300  # long enough to hit the barrier, short enough not to wrap the ring
    for _ in range(nsteps):
        a = step1(lat, a)
        sw.step()
    d_ = sw.to_dense()
    lat_q = Lattice((L,), dtype=np.complex128)  # quantum control: same barrier as a potential, no surgery
    lat_q.m[:] = m
    lat_q.V[:] = np.where(bar, V0, 0.0)
    # surgery toggled off: same mask and V, so it must reproduce the quantum control
    sw_q = SparseWalk((L,), B=8, m=m, V=lambda X: np.where((X >= c) & (X < c + width), V0, 0.0),
                      reflect=lambda X: (X >= c) & (X < c + width), tunneling_surgery=False,
                      dtype=dtype).from_dense(psi)
    q = psi.copy()
    for _ in range(nsteps):
        q = step1(lat_q, q)
        sw_q.step()
    dq = sw_q.to_dense()
    tr = lambda p_: float((np.abs(p_[c + width + 5:c + width + 200]) ** 2).sum())
    print(f"  [{tag}] surgery   (vs no_tunnel.py construction, {nsteps} steps): max|sparse - dense(c128)| = "
          f"{np.abs(d_ - a).max():.1e}, transmitted {tr(d_):.1e}")
    print(f"  [{tag}] surgery off (tunneling_surgery=False, vs dense quantum walk): max|sparse - dense(c128)| = "
          f"{np.abs(dq - q).max():.1e}, transmitted {tr(dq):.4f} (dense {tr(q):.4f})")

    # current readout: sum of j == center-of-mass step, exactly (2D, all knobs on)
    N2 = 64
    g2 = Geometry(2)
    pos = np.stack(np.meshgrid(np.arange(N2), np.arange(N2), indexing="ij"), -1).astype(float) @ g2.basis_nn
    sw = SparseWalk((N2, N2), B=8, m=0.3, k=0.15, V=lambda X, Y: 0.05 * np.cos((X + Y) / 6.0),
                    pressure=dict(g=0.02, gamma=2.0, scale=float(N2 * N2)),
                    viscosity=dict(kappa=0.05, alpha=0.05, scale=float(N2 * N2)), dtype=dtype)
    X, Y = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    blob = (np.exp(-((X - 12) ** 2 + (Y - 12) ** 2) / 18.0)[..., None]
            * np.exp(1j * (0.4 * X[..., None] + 0.7 * np.arange(6))))
    blob /= np.linalg.norm(blob)
    sw.set_region((20, 20), blob)  # box [20, 44) + 16-step light cone stays off the torus seam
    com = lambda: ((np.abs(sw.to_dense()) ** 2).sum(-1)[..., None] * pos).sum((0, 1))
    prev, err = com(), 0.0
    for _ in range(16):
        sw.step()
        x_ = com()
        err = max(err, float(np.abs((x_ - prev) - sw.current_dense().sum((0, 1))).max()))
        prev = x_
    print(f"  [{tag}] current   (sum of j vs center-of-mass step, 16 steps, all knobs): max error {err:.1e} sites")

    if not big:
        return
    # all three at once on a large sparse 2D grid
    N = 4096
    R, ctr = 60, (N // 2 + 160, N // 2)
    wall = lambda X, Y: (X - ctr[0]) ** 2 + (Y - ctr[1]) ** 2 < R * R  # forbidden disk
    sw = SparseWalk((N, N), B=16, m=0.3, k=0.15, reflect=wall,
                    pressure=dict(g=0.002, gamma=2.0, scale=4096.0),
                    viscosity=dict(kappa=0.05, alpha=0.05, scale=4096.0), dtype=dtype)
    box = 64
    X, Y = np.meshgrid(np.arange(box), np.arange(box), indexing="ij")
    env = np.exp(-((X - box / 2) ** 2 + (Y - box / 2) ** 2) / (2 * 10.0 ** 2))
    blob = np.zeros((box, box, 6), complex)
    blob[..., 0] = env  # moving along +x toward the disk
    blob /= np.linalg.norm(blob)
    sw.set_region((N // 2 - box // 2, N // 2 - box // 2), blob)
    t0 = time.perf_counter()
    steps = 300
    for _ in range(steps):
        sw.step()
    dt = time.perf_counter() - t0
    dd = np.zeros((1,))
    inside = 0.0
    for t, slot in zip(*sw.tiles_and_slots()):
        xs = t[0] * 16 + np.arange(16)
        ys = t[1] * 16 + np.arange(16)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        msk = (XX - ctr[0]) ** 2 + (YY - ctr[1]) ** 2 < (R - 2) ** 2
        inside += float((np.abs(sw.pool[slot]) ** 2).sum(-1)[msk].sum())
    nb = sw.nbytes()
    print(f"  [{tag}] combined 2D {N}^2 (pressure + viscosity + reflecting disk, {steps} steps): {dt:.1f}s, "
          f"norm drift {abs(sw.norm() - 1):.1e}, probability >1 site inside the disk {inside:.1e}, "
          f"storage {(nb['pool_bytes'] + nb['aux_bytes']) / 2**20:.1f} MiB vs "
          f"{nb['dense_equivalent'] / 2**30:.1f} GiB dense")


def check_culling(dims, quick=True):
    """Exactness vs the dense step, then speed on a large sparse grid."""
    rng = np.random.default_rng(3)
    shape = {1: (256,), 2: (64, 64), 3: (32, 32, 32)}[dims]
    lat = Lattice(shape)
    lat.m[:] = 0.35
    lat.k[:] = 0.2
    lat.V[:] = 0.05 * np.cos(lat.x[0] / 5.0)
    c = tuple(L // 2 for L in shape)
    psi = np.zeros(shape + (lat.D,), complex)
    psi[c] = rng.normal(size=lat.D) + 1j * rng.normal(size=lat.D)
    psi /= np.linalg.norm(psi)
    a = psi.copy()
    cul = Culler(lat, B=8)
    b = psi.copy()
    steps = {1: 100, 2: 40, 3: 20}[dims]
    for _ in range(steps):
        a = step1(lat, a)
        b = cul.step(b)
    print(f"  culling exactness ({shape}, {steps} steps from a point): max|culled - dense| = "
          f"{np.abs(a - b).max():.1e}, final active fraction {cul.active_history[-1]:.3f}")
    if quick:
        return
    big = {1: (1 << 16,), 2: (512, 512), 3: (64, 64, 64)}[dims]
    lat = Lattice(big)
    lat.m[:] = 0.35
    lat.k[:] = 0.2
    c = tuple(L // 2 for L in big)
    psi0 = np.zeros(big + (lat.D,), complex)
    psi0[c] = 1 / math.sqrt(lat.D)
    steps = {1: 400, 2: 60, 3: 12}[dims]
    t0 = time.perf_counter()
    a = psi0.copy()
    for _ in range(steps):
        a = step1(lat, a)
    t1 = time.perf_counter()
    cul = Culler(lat, B=16 if dims < 3 else 8)
    b = psi0.copy()
    for _ in range(steps):
        b = cul.step(b)
    t2 = time.perf_counter()
    print(f"  culling speed ({big}, {steps} steps from a point): dense {t1 - t0:.2f}s, culled {t2 - t1:.2f}s, "
          f"speedup {(t1 - t0) / (t2 - t1):.1f}x, active fraction {cul.active_history[0]:.4f} -> "
          f"{cul.active_history[-1]:.4f}, max|diff| {np.abs(a - b).max():.1e}")


# ----------------------------------------------------- states and statistics

def packet(lat, x0, d, sigma):
    """Gaussian along axis 0, uniform across the others (a line/sheet source),
    moving along direction d."""
    psi = np.zeros(lat.shape + (lat.D,), dtype=lat.dtype)
    L0 = lat.shape[0]
    dx = (lat.x[0] - x0 + L0 // 2) % L0 - L0 // 2
    psi[..., d] = np.exp(-(dx ** 2) / (4 * sigma ** 2))
    return psi / np.linalg.norm(psi)


def two_particle(phi, chi, stats):
    T = np.multiply.outer(phi, chi)
    if stats == "boson":
        T = T + np.multiply.outer(chi, phi)
    elif stats == "fermion":
        T = T - np.multiply.outer(chi, phi)
    return T / np.linalg.norm(T)


def p_same_side_tensor(lat, T, c):
    P = np.abs(T) ** 2
    tot = 0.0
    for mask in (lat.x[0] < c, lat.x[0] > c):
        m = np.broadcast_to(mask[..., None], lat.shape + (lat.D,))
        tot += float((P * np.multiply.outer(m, m)).sum())
    return tot


def p_same_side_free(lat, phi, chi, c, stats):
    """Exact for non-interacting particles, from single-particle states."""
    out = 0.0
    ov = abs(np.vdot(phi, chi)) ** 2
    for mask in (lat.x[0] < c, lat.x[0] > c):
        M = mask[..., None]
        pa = float((np.abs(phi) ** 2 * M).sum())
        pb = float((np.abs(chi) ** 2 * M).sum())
        x = abs(np.vdot(phi * M, chi)) ** 2
        if stats == "dist":
            out += pa * pb
        else:
            s = 1 if stats == "boson" else -1
            out += (2 * pa * pb + s * 2 * x) / (2 + s * 2 * ov)
    return out


# ---------------------------------------------------------------- experiments

def check_light_cone(dims, steps):
    shape = {1: (61,), 2: (41, 41), 3: (21, 21, 21)}[dims]
    lat = Lattice(shape)
    lat.m[:] = 0.4
    lat.k[:] = 0.3
    lat.V[:] = 0.1 * np.sin(lat.x[0] / 3.0)
    c = tuple(L // 2 for L in shape)
    psi = np.zeros(shape + (lat.D,), complex)
    psi[c] = 1 / math.sqrt(lat.D)
    dist = lat.ball(c, steps + 1)
    worst = -steps
    for t in range(1, steps + 1):
        psi = step1(lat, psi)
        sup = np.abs(psi).sum(axis=-1) > 0
        outside = (sup & ((dist < 0) | (dist > t))).any()
        worst = max(worst, int(dist[sup].max()) - t + (10**6 if outside else 0))
    print(f"  light cone: max(support radius - t) over {steps} steps = {worst} (must be <= 0); "
          f"norm = {np.linalg.norm(psi):.12f}")


def check_integer_timestep(dims):
    shape = {1: (2048,), 2: (64, 64), 3: (16, 16, 16)}[dims]
    lat = Lattice(shape)
    lat.m[:] = 0.35
    lat.k[:] = 0.2
    lat.V[:] = 0.05
    rng = np.random.default_rng(1)
    psi0 = rng.normal(size=shape + (lat.D,)) + 1j * rng.normal(size=shape + (lat.D,))
    psi0 /= np.linalg.norm(psi0)
    print(f"  integer time step on {shape}: {'k':>4} {'max|diff|':>9} {'t_seq':>8} {'t_jump':>8} {'speedup':>7}")
    for k in (16, 64, 256):
        t0 = time.perf_counter()
        a = psi0
        for _ in range(k):
            a = step1(lat, a)
        t1 = time.perf_counter()
        b = jump(lat, psi0, k)
        t2 = time.perf_counter()
        print(f"  {'':>27}{k:>4} {np.abs(a - b).max():9.1e} {t1 - t0:8.4f} {t2 - t1:8.4f} {(t1 - t0) / (t2 - t1):7.1f}")
    sshape = {1: (41,), 2: (41, 41), 3: (17, 17, 17)}[dims]
    lat2 = Lattice(sshape)
    lat2.m[:] = 0.35
    lat2.k[:] = 0.2
    for k in (1, 2, 3):
        kern, radius, nsup, nball = kstep_stencil(lat2, k)
        p = rng.normal(size=sshape + (lat2.D,)) + 0j
        a = p
        for _ in range(k):
            a = step1(lat2, a)
        b = apply_stencil(lat2, kern, p)
        print(f"  stencil k={k}: support radius {radius}, {nsup} of {nball} ball sites, "
              f"max|stencil - steps| = {np.abs(a - b).max():.1e}")


def hom_setup(shape, theta):
    lat = Lattice(shape)
    c = shape[0] // 2
    lat.m[c] = theta  # scattering sheet at x0 = c: R-mixing coin, pi/4 -> 50/50
    return lat, c


def check_tensor_vs_free(dims, U):
    shape = {1: (24,), 2: (24, 2), 3: (20, 2, 2)}[dims]
    lat, c = hom_setup(shape, math.pi / 4)
    gap = 5
    phi0 = packet(lat, c - gap, 0, 1.5)
    chi0 = packet(lat, c + gap, lat.geo.opp[0], 1.5)
    out = {}
    for st in ("dist", "boson", "fermion"):
        T = two_particle(phi0, chi0, st)
        phi, chi = phi0, chi0
        for _ in range(2 * gap):
            T = step2(lat, T, U)
            phi, chi = step1(lat, phi), step1(lat, chi)
        z = 0.0
        if st == "fermion":
            T4 = T.reshape(lat.N, lat.D, lat.N, lat.D)
            idx = np.arange(lat.N)
            z = float(np.abs(T4[idx, :, idx, :][:, np.arange(lat.D), np.arange(lat.D)]).max())
        out[st] = (p_same_side_tensor(lat, T, c), p_same_side_free(lat, phi, chi, c, st), z,
                   float(np.linalg.norm(T)))
    return out


def hom_scan(dims, sigma, gap, delays):
    shape = {1: (160,), 2: (160, 4), 3: (160, 2, 2)}[dims]
    lat, c = hom_setup(shape, math.pi / 4)
    print(f"  HOM vs delay on {shape}: {'delay':>5} {'overlap':>8} {'dist':>7} {'boson':>7} {'fermion':>7}")
    for tau in delays:
        phi = packet(lat, c - gap - tau, 0, sigma)
        chi = packet(lat, c + gap, lat.geo.opp[0], sigma)
        steps = 2 * gap + tau + int(6 * sigma)
        phi, chi = jump(lat, phi, steps), jump(lat, chi, steps)
        M = (lat.x[0] < c)[..., None]
        a, b = phi * M, chi * M
        ov = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300)
        row = [p_same_side_free(lat, phi, chi, c, s) for s in ("dist", "boson", "fermion")]
        print(f"  {'':>24}{tau:>5} {ov:8.4f} {row[0]:7.4f} {row[1]:7.4f} {row[2]:7.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=str, default="1,2,3", help="spatial dimensions to run: 1, 2 and/or 3")
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--gap", type=int, default=20)
    ap.add_argument("--delays", type=str, default="0,4,8,16,24")
    ap.add_argument("--U", type=float, default=1.0, help="contact interaction for the tensor check")
    ap.add_argument("--cull-bench", action="store_true", help="also time culled vs dense on large sparse grids")
    ap.add_argument("--sparse-bench", action="store_true",
                    help="also run SparseWalk on grids far too large to store densely")
    o = ap.parse_args()

    for dims in [int(x) for x in o.dims.split(",")]:
        g = Geometry(dims)
        print(f"=== {dims}D: {['', 'chain', 'triangular', 'FCC'][dims]} lattice, {g.D} directions, "
              f"{int(g.K[0].sum())} at 60 degrees per direction")
        check_light_cone(dims, {1: 12, 2: 10, 3: 6}[dims])
        check_integer_timestep(dims)
        check_culling(dims, quick=not o.cull_bench)
        for U in (0.0, o.U):
            res = check_tensor_vs_free(dims, U)
            for st, (pt, pf, z, nrm) in res.items():
                extra = f"  max|psi(x,d,x,d)|={z:.1e}" if st == "fermion" else ""
                ref = " (free value: reference only)" if U else ""
                print(f"  tensor U={U:.1f} {st:8s} P_same={pt:.6f} free={pf:.6f} norm={nrm:.10f}{extra}{ref}")
        hom_scan(dims, o.sigma, o.gap, [int(x) for x in o.delays.split(",")])
        print()
    print("=== sparse tile storage (SparseWalk)")
    check_sparse(big=o.sparse_bench)
    print("=== SparseWalk physics knobs: pressure, viscosity, tunneling surgery")
    for dt_ in (np.complex128, np.complex64):
        check_sparse_physics(big=o.sparse_bench, dtype=dt_)


if __name__ == "__main__":
    main()
