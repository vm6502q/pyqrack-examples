import math, time, sys, importlib
import numpy as np

def blob2d(D, box=64):
    X, Y = np.meshgrid(np.arange(box), np.arange(box), indexing="ij")
    env = np.exp(-((X - box / 2) ** 2 + (Y - box / 2) ** 2) / (2 * 10.0 ** 2))
    b = np.zeros((box, box, D), complex); b[..., 0] = env
    return b / np.linalg.norm(b)

def combined(mod, dtype, steps=100):
    N = 4096; R = 60; ctr = (N // 2 + 160, N // 2)
    wall = lambda X, Y: (X - ctr[0]) ** 2 + (Y - ctr[1]) ** 2 < R * R
    kw = dict(m=0.3, k=0.15, reflect=wall, pressure=dict(g=0.002, gamma=2.0, scale=4096.0),
              viscosity=dict(kappa=0.05, alpha=0.05, scale=4096.0))
    if dtype is not None: kw["dtype"] = dtype
    sw = mod.SparseWalk((N, N), B=16, **kw)
    sw.set_region((N // 2 - 32, N // 2 - 32), blob2d(6))
    t0 = time.perf_counter()
    for _ in range(steps): sw.step()
    return time.perf_counter() - t0, sw

def uniform(mod, dtype, shape, B, steps):
    kw = dict(m=0.35, k=0.2)
    if dtype is not None: kw["dtype"] = dtype
    sw = mod.SparseWalk(shape, B=B, **kw)
    c = tuple(L // 2 for L in shape)
    sw.set_region(c, np.full((1,) * len(shape) + (sw.D,), 1 / math.sqrt(sw.D)))
    t0 = time.perf_counter()
    for _ in range(steps): sw.step()
    return time.perf_counter() - t0, sw

if __name__ == "__main__":  # helpers only when imported
    old = importlib.import_module("metrix_v6")
    new = importlib.import_module("metrix")
    rows = []
    for label, fn in (("combined 2D 4096^2, 100 steps (fields+mask+pressure+viscosity)", lambda mod, dt: combined(mod, dt)),
                      ("uniform 2D 16384^2, 60 steps", lambda mod, dt: uniform(mod, dt, (16384, 16384), 16, 60)),
                      ("uniform 3D 512^3, 20 steps", lambda mod, dt: uniform(mod, dt, (512, 512, 512), 8, 20))):
        t_old, s_old = fn(old, None)
        t128, s128 = fn(new, np.complex128)
        t64, s64 = fn(new, np.complex64)
        d = np.abs(s128.to_dense().astype(np.complex128) - s_old.to_dense()).max() if label.startswith("combined") else float("nan")
        mem = lambda s: (s.pool.nbytes + sum(a.nbytes for a in (getattr(s, "fpool", None), getattr(s, "rbar", None)) if a is not None)) / 2**20
        print(f"{label}\n  previous (c128): {t_old:6.2f}s  {mem(s_old):7.1f} MiB | new c128: {t128:6.2f}s ({t_old / t128:4.1f}x)  "
              f"{mem(s128):7.1f} MiB | new c64: {t64:6.2f}s ({t_old / t64:4.1f}x)  {mem(s64):7.1f} MiB"
              + (f" | new c128 vs previous: max|diff| {d:.1e}" if d == d else ""))
