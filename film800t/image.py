"""T73: 整张照片走一遍物理模拟。三个感色层的曝光 (现行链 S1 之前的直接光) → 每类晶体各自的直接光与返回光 (光子追踪的径向分布)
→ 每个像素里各类晶体的可显影个数 (泊松) → 反应–扩散显影 (抑制剂在画面方向也扩散) → 三种染料的净密度。

颗粒不是另加的: 它就是每个像素里晶体个数的起伏。没有从真实 800T 扫描取任何数。"""
from functools import lru_cache

import numpy as np

from . import develop as V, optics as O, recipe as R

SIZE_X, SIZE_W = np.polynomial.hermite_e.hermegauss(15); SIZE_W = SIZE_W / SIZE_W.sum()


def quantum_silver(c, lam, sig_q=0.0, qe=V.QE):
    """可显影晶体的"有效个体" (µm³): 每像素显影银的方差 ÷ (均值 × 平均显影比例), 即 <v²s²p><vp> / <vsp>², s = 该尺寸的还原速率 (∝ 1 / 同体积球直径)。lam: 平均每颗吸收的光子数"""
    s = R.SIG_D if c.t else .15; d = c.D * np.exp(s * SIZE_X) if c.t else c.D * np.exp(s * SIZE_X - 1.5 * s * s); a = d ** 2 / (c.D ** 2 * (np.exp(2 * s * s) if c.t else np.exp(-s * s))); v = np.pi / 4 * d ** 2 * c.t if c.t else np.pi / 6 * d ** 3; g = v ** (-1 / 3)
    x = np.linspace(-12, 14, 261); q = np.exp(sig_q * V.Z_); p = (V.W_ * V.gammainc(V.R_PHOTONS, qe * np.exp(x)[:, None, None] * a[:, None] * q)).sum(-1); e = lambda y: (SIZE_W * y * p).sum(1); lim = lambda y: (SIZE_W * y).sum()
    y = np.where(e(v) > 1e-25, e(v * v * g * g) * e(v) / np.maximum(e(v * g), 1e-300) ** 2, lim(v * v * g * g) * lim(v) / lim(v * g) ** 2); return np.interp(np.log(np.maximum(lam, 1e-12)), x, y)


def packing(film):
    """晶体排布的压缩率 S(0): 平板当作随机取向的薄圆盘 (Onsager 第二维里系数), 三维晶体当作硬球; 数密度取湿涂层的 (干厚 × SHRINK)。没有自由参数。→ (类,)"""
    out = []
    for i, c in film.classes:
        w = film.layers[i].um * R.SHRINK; s = 0.0
        for o in film.layers[i].crystals:
            n = R.number_density(o) / w; s += n * (np.pi ** 2 / 16 * c.D * o.D * (c.D + o.D) if c.t and o.t else 4 * np.pi / 3 * ((R_(c) + R_(o)) ** 3))
        out.append(1 / (1 + s))
    return np.array(out)


def R_(c): return .5 * V.eq_diameter(c)


def silver(film, H, px_um, rng=None):
    """H: dict 晶体名 → 曝光图 (lx·s)。→ (…, 类) 可显影的银 mmol/m² (float32); rng 给出时按晶体个数的起伏抽样 (泊松, 再按排布压缩)"""
    out = []; pk = packing(film)
    for j, (_, c) in enumerate(film.classes):
        lam = film.absorbed[c.name] * np.asarray(H[c.name], float); tot = c.ag / R.M_AG * 1e3; P = V.developable(c, lam, film.sig_q, film.qe); s = tot * P
        if rng is not None and tot > 0: g = quantum_silver(c, lam, film.sig_q, film.qe) * R.RHO_AGBR / R.M_AGBR * 1e3 / px_um ** 2 * (1 - P * (1 - pk[j])); s = rng.poisson(np.maximum(s, 0) / g) * g                     # 一个有效个体在一个像素里等于多少 mmol/m²
        out.append(s.astype(np.float32))
    return np.stack(out, -1)


def _tile(a):
    i0, i1, j0, j1 = a; g = _JOB; S = g["S"]; o = g["pad"]; h, w = S.shape[:2]; a0, a1, b0, b1 = max(i0 - o, 0), min(i1 + o, h), max(j0 - o, 0), min(j1 + o, w)
    d = V.develop(g["film"], S[a0:a1, b0:b1], g["k"], g["process"], px_um=g["px"])["dye"]; return a, d[:, i0 - a0:i1 - a0, j0 - b0:j1 - b0]


def develop_image(film, k, S, px_um, process=V.ECN2, tile=384, procs=4):
    """可显影的银 (h, w, 类) → 净密度 (h, w, C M Y)。分块并行, 块间重叠 5 倍抑制剂扩散长度"""
    from multiprocessing import get_context
    global _JOB
    h, w = S.shape[:2]; pad = int(np.ceil(5 * np.sqrt(2 * k.d_i * process.seconds) / px_um)); _JOB = dict(film=film, k=k, S=S, px=px_um, process=process, pad=pad); jobs = [(i, min(i + tile, h), j, min(j + tile, w)) for i in range(0, h, tile) for j in range(0, w, tile)]; out = np.empty((h, w, 3), np.float32)
    dark = V.density(V.develop(film, film.silver({n: np.full(1, 1e-9) for n in film.absorbed}), k, process))[0]; put = lambda a, d: out.__setitem__((slice(a[0], a[1]), slice(a[2], a[3])), np.stack([d[i] * 1e-4 * V.EPS[q] for i, q in enumerate("CMY")], -1) - dark)
    if procs > 1 and len(jobs) > 1:
        with get_context("fork").Pool(procs) as p: [put(*r) for r in p.imap_unordered(_tile, jobs)]
    else: [put(*_tile(j)) for j in jobs]
    return out


@lru_cache(8)
def _freq(h, w, px_um): return np.hypot(np.fft.fftfreq(h, px_um / 1000)[:, None], np.fft.rfftfreq(w, px_um / 1000)[None])          # c/mm


def transfer(hist, direct_total, f):
    """径向吸收分布 (环) → 频率 f 处的传递函数, 归一到直接吸收 = 1"""
    t = np.r_[1e-3, np.geomspace(.02, max(f.max(), 1), 400)]; return np.interp(f, t, O.mtf(hist, t) * hist.sum() / direct_total) if hist.sum() > 0 else np.zeros_like(f)


def expose(Hrec, sol, film, px_um, spectrum, halo=True):
    """三层的直接曝光 (h, w, R G B; lx·s) → 每类晶体的曝光。spectrum: sol["wl"] 上的光子谱 (决定返回光的多少与远近)"""
    from scipy.fft import irfft2, next_fast_len, rfft2
    h, w = Hrec.shape[:2]; m = int(3000 / px_um); hh, ww = next_fast_len(h + m), next_fast_len(w + m, real=True); f = _freq(hh, ww, px_um); F = [rfft2(np.asarray(Hrec[..., c], np.float32), (hh, ww), workers=4) for c in range(3)]; hist = np.einsum("l,lcdr->cdr", spectrum, sol["hist"]); n = list(sol["names"]); out = {}
    for _, c in film.classes:
        q = hist[n.index(c.name)]; d = q[0].sum(); t = transfer(q[0], d, f) + (transfer(q[1], d, f) if halo else 0); out[c.name] = np.maximum(irfft2(F["RGB".index(c.record)] * t.astype(np.float32), (hh, ww), workers=4)[:h, :w], 0)
    return out
