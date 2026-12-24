"""T55q step 3 prep v2: RPL B&W scan <-> negative-copy registration with a dense local warp.
T55n's map (scale s + translation, tools/eval/t55n/shoulder_real.json.gz) leaves position-dependent misregistration of
several scan px (copy rotation / anisotropic scale / lens distortion; prep.py v1 hit its +-8 px search limit).
Here: 3 stages of window shift measurement (256 px windows, step 128, band-passed NCC via FFT, parabolic sub-px peak):
  stage 1: search +-28 scan px, fit cubic polynomial warp (10 terms, robust);
  stage 2: search +-8 px on the warped copy, cubic correction;
  stage 3: search +-4 px, Gaussian-weighted local smoothing of window residuals (sigma 200 px) added as a dense field.
Saves per frame: Y (scan luma), D (copy density on scan grid, T55n base surface, Gaussian 0.5 copy px, bilinear), ok mask,
Dold (T55n map), residual stats.  usage: python3 -I prep2.py RPL_ROOT OUT_DIR REPO"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

root, out, repo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(repo / "tools" / "eval"))
from t55n_shoulder import base_surface  # noqa: E402
from t51b_bw_level import srgb_lin      # noqa: E402
from PIL import Image                   # noqa: E402

T55N = json.load(gzip.open(repo / "tools/eval/t55n/shoulder_real.json.gz", "rt"))["bw_slope"]["frames"]
BW = (("6_KODAK400TX", "TRIX-Neg Sequence"), ("7_ILFORDHP5PLUS", "Hp5-Neg Sequence"))
WIN = 256


def bandpass(a, s1=1.5, s2=6.0):
    return gaussian_filter(a, s1) - gaussian_filter(a, s2)


def poly(y, x, H, W):
    u, v = y / H - 0.5, x / W - 0.5
    return np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, u ** 3, v ** 3, u * u * v, u * v * v], 1)


def window_shifts(Yb, Db, ok, maxlag):
    """shift t (scan px) per window such that scan a(x) ~ copy b(x - t)."""
    H, W = Yb.shape
    rows = []
    for y0 in range(32, H - WIN - 32, WIN // 2):
        for x0 in range(32, W - WIN - 32, WIN // 2):
            sl = np.s_[y0:y0 + WIN, x0:x0 + WIN]
            if ok[sl].mean() < 0.98:
                continue
            a = Yb[sl]; b = Db[sl]
            if a.std() < 1.0 or b.std() < 1e-3:
                continue
            a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
            wn = np.outer(np.hanning(WIN), np.hanning(WIN))
            cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a * wn) * np.conj(np.fft.fft2(b * wn))))) / (wn ** 2).sum()
            c0 = WIN // 2
            sub = cc[c0 - maxlag:c0 + maxlag + 1, c0 - maxlag:c0 + maxlag + 1]
            iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            n = 2 * maxlag
            if 0 < iy < n and 0 < ix < n:
                fy = 0.5 * (sub[iy - 1, ix] - sub[iy + 1, ix]) / (sub[iy - 1, ix] - 2 * sub[iy, ix] + sub[iy + 1, ix])
                fx = 0.5 * (sub[iy, ix - 1] - sub[iy, ix + 1]) / (sub[iy, ix - 1] - 2 * sub[iy, ix] + sub[iy, ix + 1])
                edge = False
            else:
                fy = fx = 0.0; edge = True
            rows.append((y0 + WIN / 2, x0 + WIN / 2, float(sub[iy, ix]), iy - maxlag + fy, ix - maxlag + fx, edge))
    return np.array(rows, float)


def robust_poly(R, H, W, thr_corr):
    good = (R[:, 2] > thr_corr) & (R[:, 5] == 0)
    keep = good.copy()
    A = poly(R[:, 0], R[:, 1], H, W)
    for _ in range(5):
        cy, *_ = np.linalg.lstsq(A[keep], R[keep, 3], rcond=None)
        cx, *_ = np.linalg.lstsq(A[keep], R[keep, 4], rcond=None)
        rr = np.hypot(R[:, 3] - A @ cy, R[:, 4] - A @ cx)
        keep = good & (rr < max(3 * np.median(rr[keep]), 0.5))
    return cy, cx, keep, rr


def main():
    summary = {}
    for film, negdir in BW:
        for f in sorted((root / film).glob("*.jpg")):
            key = f"{film}/{f.name}"
            nf = root / film / negdir / f"{f.name.split('-')[0]}.jpg"
            Y = np.asarray(Image.open(f).convert("L"), float)
            N = np.asarray(Image.open(nf).convert("L"), float)
            Tb, _ = base_surface(N)
            negD = -np.log10(np.clip(srgb_lin(N), 1e-4, None) / Tb)
            nd = gaussian_filter(negD, 0.5)
            reg, rf = T55N[key]["reg"], T55N[key]["refine"]
            s, dy0, dx0 = rf[1], reg[2] + rf[2], reg[3] + rf[3]
            H, W = Y.shape
            yy, xx = np.mgrid[0:H, 0:W].astype(float)
            Yb = bandpass(Y)
            Ty = np.zeros((H, W)); Tx = np.zeros((H, W))      # warp in scan px: D sampled at scan (y - Ty, x - Tx)
            A_full = None
            stats = []

            def mapped():
                py, px = s * (yy - Ty) + dy0, s * (xx - Tx) + dx0
                ok = (py >= 1) & (py < negD.shape[0] - 2) & (px >= 1) & (px < negD.shape[1] - 2)
                return map_coordinates(nd, [py, px], order=1, mode="nearest"), ok

            D0, ok0 = mapped()
            for stage, maxlag in ((1, 28), (2, 8), (3, 4)):
                D, ok = mapped()
                R = window_shifts(Yb, bandpass(D), ok, maxlag)
                if stage < 3:
                    cy, cx, keep, rr = robust_poly(R, H, W, 0.25)
                    if A_full is None:
                        A_full = poly(yy.ravel(), xx.ravel(), H, W)
                    Ty += (A_full @ cy).reshape(H, W); Tx += (A_full @ cx).reshape(H, W)
                else:
                    good = (R[:, 2] > 0.25) & (R[:, 5] == 0)
                    med = np.median(np.hypot(R[good, 3], R[good, 4]))
                    keep = good & (np.hypot(R[:, 3], R[:, 4]) < max(4 * med, 1.0))
                    rr = np.hypot(R[:, 3], R[:, 4])
                    # Gaussian-weighted smoothing of residual shifts onto a coarse grid, then upsample
                    gy, gx = np.mgrid[0:H:32, 0:W:32].astype(float)
                    wsum = np.zeros(gy.shape); sy = np.zeros(gy.shape); sx = np.zeros(gy.shape)
                    for (cy_, cx_, c, ty, tx, e), k in zip(R, keep):
                        if not k:
                            continue
                        w = np.exp(-((gy - cy_) ** 2 + (gx - cx_) ** 2) / (2 * 200.0 ** 2)) * c
                        wsum += w; sy += w * ty; sx += w * tx
                    fy = map_coordinates(sy / np.maximum(wsum, 1e-9), [yy / 32, xx / 32], order=1, mode="nearest")
                    fx = map_coordinates(sx / np.maximum(wsum, 1e-9), [yy / 32, xx / 32], order=1, mode="nearest")
                    Ty += fy; Tx += fx
                stats.append(dict(stage=stage, n=int(len(R)), n_keep=int(keep.sum()), edge=int(R[:, 5].sum()),
                                  shift_med=float(np.median(np.hypot(R[keep, 3], R[keep, 4]))),
                                  shift_max=float(np.max(np.hypot(R[keep, 3], R[keep, 4]))),
                                  corr_med=float(np.median(R[keep, 2]))))
            D, ok = mapped()
            Rf = window_shifts(Yb, bandpass(D), ok, 4)
            gf = (Rf[:, 2] > 0.25) & (Rf[:, 5] == 0)
            resid = np.hypot(Rf[gf, 3], Rf[gf, 4])

            def corr(Dm, m):
                return float(np.corrcoef(Yb[m], bandpass(Dm)[m])[0, 1])
            st = dict(scale=s, stages=stats, corr_t55n=corr(D0, ok0 & ok), corr_final=corr(D, ok0 & ok),
                      resid_scanpx_med=float(np.median(resid)), resid_scanpx_p90=float(np.percentile(resid, 90)),
                      warp_scanpx_med=float(np.median(np.hypot(Ty, Tx)[ok])), warp_scanpx_max=float(np.hypot(Ty, Tx)[ok].max()),
                      final_rows=np.round(Rf, 3).tolist())
            summary[key] = st
            np.savez_compressed(out / (key.replace("/", "__") + ".npz"), Y=Y.astype(np.float32), D=D.astype(np.float32), ok=ok,
                                Dold=D0.astype(np.float32), Ty=Ty.astype(np.float32), Tx=Tx.astype(np.float32),
                                N=N.astype(np.uint8), negD=negD.astype(np.float32), warp=np.array([s, dy0, dx0]))
            print(key, "corr %.3f -> %.3f" % (st["corr_t55n"], st["corr_final"]), "warp med/max %.1f/%.1f scan px" %
                  (st["warp_scanpx_med"], st["warp_scanpx_max"]), "resid med/p90 %.2f/%.2f" % (st["resid_scanpx_med"], st["resid_scanpx_p90"]),
                  [(x["stage"], x["n_keep"], x["edge"], round(x["shift_med"], 2), round(x["shift_max"], 1)) for x in stats], flush=True)
    json.dump(summary, open(out / "prep_summary.json", "w"))


main()
