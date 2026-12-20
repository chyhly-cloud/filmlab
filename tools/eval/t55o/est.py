"""T55o: shared tile estimators (real RPL frames and model patches use exactly the same code).

Tiles: 32 x 32 px on a grid starting at `border` (multiple of 8 -> aligned with the JPEG 8x8 block grid).
Per tile: detrended residual r (plane fit), var_px, var of 2x2 box mean, s_hp (minus sigma-1 Gaussian), T45 flatness flag,
Hann-windowed 2D periodogram (normalised so that its mean = var of the windowed residual), raw 8x8 orthonormal DCTs of the
16 blocks (JPEG block grid; level shift 128).
"""
import numpy as np
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter

T = 32
_yy, _xx = np.mgrid[:T, :T]
_A = np.stack([np.ones(T * T), _yy.ravel(), _xx.ravel()], 1)
_PINV = np.linalg.pinv(_A)
_HANN = np.hanning(T)[:, None] * np.hanning(T)[None, :]
_HANN = _HANN / np.sqrt((_HANN ** 2).mean())
fr32 = np.hypot(np.fft.fftfreq(T)[:, None], np.fft.fftfreq(T)[None, :])
EDGES = np.linspace(0, 0.5, 17)
FC = 0.5 * (EDGES[1:] + EDGES[:-1])
RMASK = [(fr32 >= EDGES[i]) & (fr32 < EDGES[i + 1]) & (fr32 > 0) for i in range(16)]


def detrend(t):
    c = _PINV @ t.ravel()
    return t - (_A @ c).reshape(T, T)


def boxmean(a, b):
    h, w = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))


def grid(H, W, border=8):
    return [(y, x) for y in range(border, H - T + 1 - border, T) for x in range(border, W - T + 1 - border, T)]


def tile(t, want_p2=True, want_dct=False):
    t = np.asarray(t, float)
    r = detrend(t)
    b2 = boxmean(r, 2); b4 = boxmean(r, 4)
    flat = bool(b4.var() <= 1.6 * b2.var() / 4.0)
    s_hp = float((r - gaussian_filter(r, 1.0, mode="reflect"))[2:-2, 2:-2].std())
    rec = dict(mean=float(t.mean()), tmin=float(t.min()), tmax=float(t.max()),
               frac0=float(np.mean(t <= 0.5)), frac255=float(np.mean(t >= 254.5)),
               var_px=float(r.var()), var_b2=float(b2.var()), s_hp=s_hp, flat=flat,
               m3=float(np.mean(r ** 3)), m4=float(np.mean(r ** 4)))
    out = [rec]
    if want_p2:
        F = np.fft.fft2(r * _HANN) / T
        out.append((np.abs(F) ** 2).astype(np.float32))
    if want_dct:
        B = (t - 128.0).reshape(4, 8, 4, 8).transpose(0, 2, 1, 3).reshape(16, 8, 8)
        out.append(dctn(B, axes=(1, 2), norm="ortho").reshape(16, 64).astype(np.float32))
    return out


def radial(P2):
    """(..., 32, 32) periodogram -> (..., 16) radial mean."""
    return np.stack([P2[..., m].mean(-1) for m in RMASK], -1)


def frame_tiles(Y, border=8, want_dct=False, lo=12, hi=250):
    """All tiles of an image plane Y (float codes): list of records, P2 stack, DCT stack (only range-valid tiles kept)."""
    recs, P2, D = [], [], []
    H, W = Y.shape
    for (y, x) in grid(H, W, border):
        t = Y[y:y + T, x:x + T]
        m = t.mean()
        if not lo <= m <= hi:
            continue
        o = tile(t, True, want_dct)
        o[0].update(y=y, x=x)
        recs.append(o[0]); P2.append(o[1])
        if want_dct:
            D.append(o[2])
    return recs, (np.stack(P2) if P2 else np.zeros((0, T, T), np.float32)), (np.stack(D) if D else None)
