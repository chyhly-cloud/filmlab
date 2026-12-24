"""T55q step 3: code-vs-density local slope at different block sizes, RPL B&W (prep2 registration).
Block OLS slope of scan code C on copy density D (both Gaussian-smoothed by sig), blocks T x T, step T/2, block D std >= dstd.
Per frame, per code bin (block mean code): median slope (>= MIN blocks). Ratios small/40 per frame, then median over frames.
Variants: reg = new (dense warp) | old (T55n map); data = real | sim (C = scan, D = copy-degraded g(C): constant true slope at all scales).
usage: python3 -I slopes.py PREP_DIR OUT.json [sim]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

prep = Path(sys.argv[1])
EDGES = np.array([100, 150, 170, 190, 200, 210, 216, 222, 228, 234, 240, 250])
BLOCKS = (40, 24, 12, 8)
MIN = 5


def block_slopes(C, D, ok, T, dstd=0.04):
    """returns arrays (mean code, slope, std D) for blocks of size T (step T/2) fully inside ok."""
    k = T
    m = lambda a: uniform_filter(a, k, mode="constant")
    mc, md = m(C), m(D)
    cov = m(C * D) - mc * md
    var = m(D * D) - md * md
    okf = m(ok.astype(float)) > 0.999
    st = T // 2
    c0 = T // 2
    sl = np.s_[c0:C.shape[0] - c0:st, c0:C.shape[1] - c0:st]
    v, cv, c, o = var[sl], cov[sl], mc[sl], okf[sl]
    sd = np.sqrt(np.maximum(v, 0))
    sel = o & (sd >= dstd)
    return c[sel], (cv[sel] / v[sel]), sd[sel]


def frame_bins(C, D, ok, sig, dstd):
    Cs, Ds = gaussian_filter(C, sig), gaussian_filter(D, sig)
    res = {}
    for T in BLOCKS:
        c, b, sd = block_slopes(Cs, Ds, ok, T, dstd)
        row = []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            s = b[(c >= lo) & (c < hi)]
            row.append(float(np.median(s)) if len(s) >= MIN else None)
        res[T] = dict(med=row, n=[int(((c >= lo) & (c < hi)).sum()) for lo, hi in zip(EDGES[:-1], EDGES[1:])])
    return res


# ---------------------------------------------------------------- simulation of the copy chain
def tone_g(C, D, ok):
    """level-based large-scale inverse tone: per frame, median D in code bins (smoothed sigma 4) -> monotone g(C)."""
    Cs, Ds = gaussian_filter(C, 4.0), gaussian_filter(D, 4.0)
    cb = np.arange(0, 256, 4.0)
    xs, ys = [], []
    for lo in cb:
        msk = ok & (Cs >= lo) & (Cs < lo + 4)
        if msk.sum() > 400:
            xs.append(np.median(Cs[msk])); ys.append(np.median(Ds[msk]))
    xs, ys = np.array(xs), np.maximum.accumulate(np.array(ys))
    p = np.polyfit(xs, ys, 5)
    xg = np.linspace(xs.min(), xs.max(), 512)
    yg = np.maximum.accumulate(np.polyval(p, xg))
    return lambda c: np.interp(c, xg, yg), (xs, ys)


_NOISE = {}


def copy_noise(negD, N):
    """copy-pixel D noise vs D: 6x6 copy-px patches, plane-detrended, flat (T45-type 2x2 test), median std per D bin."""
    k = id(negD)
    if k in _NOISE:
        return _NOISE[k]
    h, w = negD.shape
    hh, ww = (h - 40) // 6, (w - 40) // 6
    t = negD[20:20 + hh * 6, 20:20 + ww * 6].reshape(hh, 6, ww, 6).transpose(0, 2, 1, 3).reshape(-1, 36)
    yy, xx = np.mgrid[:6, :6]
    A = np.stack([np.ones(36), yy.ravel(), xx.ravel()], 1)
    P = A @ np.linalg.pinv(A)
    r = t - t @ P.T
    b2 = r.reshape(-1, 3, 2, 3, 2).mean((2, 4)).reshape(-1, 9)
    flat = b2.var(1) <= 1.6 * r.var(1) / 4
    m = t.mean(1)[flat]; s = r.std(1)[flat] * np.sqrt(36 / 33)
    bins = np.arange(-0.1, 2.6, 0.1)
    Dc, sc = [], []
    for lo in bins:
        v = s[(m >= lo) & (m < lo + 0.1)]
        if len(v) >= 20:
            Dc.append(lo + 0.05); sc.append(np.median(v))
    _NOISE[k] = (np.array(Dc), np.array(sc))
    return _NOISE[k]


def simulate(z, sigb, seed=0, noise_scale=1.0):
    Y = z["Y"]; D = z["D"]; ok = z["ok"]
    negD = z["negD"]; Ty, Tx = z["Ty"], z["Tx"]
    s, dy0, dx0 = z["warp"]
    g, _ = tone_g(Y, D, ok)
    Dtrue = g(Y)                                    # density implied by the scan (scan resolution, incl. grain)
    Dtb = gaussian_filter(Dtrue, sigb) if sigb > 0 else Dtrue
    h, w = negD.shape
    py, px = np.mgrid[0:h, 0:w].astype(float)
    # invert the map: copy (py,px) -> scan (y,x): y = (py-dy0)/s + Ty(y) (fixed point, 3 iterations)
    y = (py - dy0) / s; x = (px - dx0) / s
    for _ in range(3):
        ty = map_coordinates(Ty, [np.clip(y, 0, Y.shape[0] - 1), np.clip(x, 0, Y.shape[1] - 1)], order=1, mode="nearest")
        tx = map_coordinates(Tx, [np.clip(y, 0, Y.shape[0] - 1), np.clip(x, 0, Y.shape[1] - 1)], order=1, mode="nearest")
        y = (py - dy0) / s + ty; x = (px - dx0) / s + tx
    # area-sample the blurred true density at copy pixel centres (box of 1/s scan px is inside sigb budget)
    Dc = map_coordinates(Dtb, [y, x], order=1, mode="nearest")
    Dn, sn = copy_noise(negD, None)
    rng = np.random.default_rng(seed)
    Dc = Dc + noise_scale * rng.standard_normal(Dc.shape) * np.interp(Dc, Dn, sn)
    nd = gaussian_filter(Dc, 0.5)
    yy, xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]].astype(float)
    Dsim = map_coordinates(nd, [s * (yy - Ty) + dy0, s * (xx - Tx) + dx0], order=1, mode="nearest")
    return Y, Dsim, ok, g, (Dn, sn)


def fit_sigb(z, cands=(1.5, 2.25, 3.0, 3.75, 4.5)):
    """copy blur: maximise band-pass correlation of simulated (noise-free) vs real copy D on code 120-200."""
    Y = z["Y"]; D = z["D"]; ok = z["ok"]
    m = ok & (gaussian_filter(Y, 4) > 120) & (gaussian_filter(Y, 4) < 200)
    bp = lambda a: gaussian_filter(a, 1.0) - gaussian_filter(a, 8.0)
    best = None
    out = []
    for sb in cands:
        _, Ds, _, _, _ = simulate(z, sb, noise_scale=0.0)
        r = float(np.corrcoef(bp(Ds)[m], bp(D)[m])[0, 1])
        pr = float(bp(Ds)[m].std() / bp(D)[m].std())
        out.append((sb, r, pr))
        if best is None or r > best[1]:
            best = (sb, r, pr)
    return best, out


def main():
    dst = sys.argv[2]
    sim = len(sys.argv) > 3 and sys.argv[3] == "sim"
    res = {}
    for f in sorted(prep.glob("*.npz")):
        key = f.stem
        zz = np.load(f)
        z = {k: (zz[k].astype(float) if zz[k].dtype == np.float32 else zz[k]) for k in zz.files}
        Y = z["Y"]; ok = z["ok"]
        r = {}
        for sig in (4.0, 2.0):
            r[f"new_s{sig:g}"] = frame_bins(Y, z["D"], ok, sig, 0.04)
            if not sim:
                r[f"old_s{sig:g}"] = frame_bins(Y, z["Dold"], ok, sig, 0.04)
        if sim:
            (sb, rr, pr), cand = fit_sigb(z)
            r["sigb"] = dict(best=sb, corr=rr, power_ratio=pr, cands=cand)
            for ns in (1.0, 2.0):
                Ys, Dsim, oks, g, (Dn, sn) = simulate(z, sb, seed=1, noise_scale=ns)
                for sig in (4.0, 2.0):
                    r[f"sim_n{ns:g}_s{sig:g}"] = frame_bins(Ys, Dsim, oks, sig, 0.04)
            r["copy_noise"] = dict(D=Dn.tolist(), sigma=sn.tolist())
            # true slope in sim, per bin: 1/g'(C) evaluated at bin centres
            cc = 0.5 * (EDGES[:-1] + EDGES[1:])
            dg = (g(cc + 1) - g(cc - 1)) / 2
            r["sim_true_slope"] = (1.0 / np.maximum(dg, 1e-6)).tolist()
            print(key, "sigb", sb, "corr %.3f pr %.2f" % (rr, pr), flush=True)
        res[key] = r
        print(key, "done", flush=True)
    json.dump(dict(edges=EDGES.tolist(), blocks=list(BLOCKS), frames=res), open(dst, "w"))


main()
