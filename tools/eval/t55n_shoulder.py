"""T55n: 冲印店影调的高光段 (码值 ~200–250) 与近纸白的真实颗粒 —— RPL Noritsu 扫描 (只读图像, 只存测量)。

一、黑白影调斜率 (Tri-X 7 帧 + HP5+ 7 帧; T51b 的配准, 加两处细化):
  · 翻拍的片基不均 (灯箱): 在翻拍左 / 右 / 上的片边带上拟合 T_片基(x, y) (y 二次、x 一次, 2.5σ 剔除), D = −log10(T / T_片基)。
  · 亚像素配准: T51b 的整数平移 / 比例网格后, 在 4× 抽样的梯度幅度上搜索 ±0.75 翻拍像素 (步长 0.25) 与比例 ±0.002。
  · 局部斜率 (颗粒只看局部斜率): 扫描与重采样的翻拍密度同样高斯平滑 (σ = 4 扫描像素), 40 × 40 像素块 (步长 20) 内
    码值对密度的最小二乘斜率 (块内密度标准差 ≥ 0.04), 按块的码值中位分档取中位。这样各区域之间的偏移 (翻拍的眩光、
    扫描的局部差异: 同一帧上下两部分同密度相差 ~10 码值) 不进入斜率。对照: 边缘处梯度投影 (∇C·∇D / |∇D|²; 配准误差使它偏低)。
  · 每帧每档的块斜率 → 帧间中位 (帧数记录)。
二、扫描侧的颗粒 (不用翻拍): 所有 RPL 帧的均匀块 (32 × 32, 去平面, T45 平坦判据), 平均码值 ≥ 200: σ_px (扣 1/12),
  偏度, 0.5% 下 / 上尾 (均值 − p0.5, p99.5 − 均值), 低于 240 的像素比例, 等于 255 的比例; 黑白取亮度, 彩色逐通道。
用法: python3 -I tools/eval/t55n_shoulder.py RPL目录 tools/eval/t55n/shoulder_real.json"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t51b_bw_level import register, srgb_lin          # noqa: E402

SIG = 4.0
CODE_EDGES = np.array([150, 170, 190, 200, 210, 216, 222, 228, 234, 240, 245, 250, 256])
GRAIN_EDGES = np.array([200, 210, 220, 225, 230, 235, 240, 245, 250, 256])
BW = (("6_KODAK400TX", "TRIX-Neg Sequence"), ("7_ILFORDHP5PLUS", "Hp5-Neg Sequence"))
COLOUR = ("2_KODAKPORTRA400", "4_KODAKPORTRA160", "3_KODAKPORTRA800", "5_KODAKEKTAR100", "1_FUJIPRO400H")


def base_surface(N):
    h, w = N.shape; L = srgb_lin(N)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    P = np.concatenate([np.stack([yy[sl].ravel(), xx[sl].ravel(), L[sl].ravel()], 1)
                        for sl in (np.s_[:, 3:13], np.s_[:, w - 13:w - 3], np.s_[3:13, :])])
    P = P[P[:, 2] > 0.8 * np.median(P[:, 2])]
    A = lambda y, x: np.stack([np.ones_like(y), y / h, (y / h) ** 2, x / w], 1)
    keep = np.ones(len(P), bool)
    for _ in range(5):
        c, *_ = np.linalg.lstsq(A(P[keep, 0], P[keep, 1]), P[keep, 2], rcond=None)
        r = P[:, 2] - A(P[:, 0], P[:, 1]) @ c; keep = np.abs(r) < 2.5 * r[keep].std()
    return (A(yy.ravel(), xx.ravel()) @ c).reshape(h, w), c


def refine(Ys, negD, reg):
    sc = Ys[::4, ::4]; best = None
    gm = lambda a: np.hypot(*np.gradient(a))
    Gs = gm(sc); Gs = (Gs - Gs.mean()) / Gs.std()
    _, s0, dy, dx = reg
    yy, xx = np.mgrid[0:sc.shape[0], 0:sc.shape[1]].astype(float) * 4
    for ds in np.arange(-0.002, 0.0021, 0.001):
        for oy in np.arange(-0.75, 0.76, 0.25):
            for ox in np.arange(-0.75, 0.76, 0.25):
                Dn = map_coordinates(negD, [(s0 + ds) * yy + dy + oy, (s0 + ds) * xx + dx + ox], order=1, mode="nearest")
                Gd = gm(gaussian_filter(Dn, SIG / 4)); Gd = (Gd - Gd.mean()) / Gd.std()
                c = float(np.mean(Gs * Gd))
                if best is None or c > best[0]:
                    best = (c, float(s0 + ds), float(oy), float(ox))
    return best


def local_slopes(C, D, ok, T=40):
    gy_c, gx_c = np.gradient(C); gy_d, gx_d = np.gradient(D)
    g2 = gx_d ** 2 + gy_d ** 2
    e = ok & (g2 >= np.percentile(g2[ok], 90))
    proj = gx_c * gx_d + gy_c * gy_d
    rows = []
    H, W = C.shape
    for y in range(0, H - T + 1, T // 2):
        for x in range(0, W - T + 1, T // 2):
            if ok[y:y + T, x:x + T].mean() < 0.99:
                continue
            c = C[y:y + T, x:x + T].ravel(); d = D[y:y + T, x:x + T].ravel()
            if d.std() >= 0.04:
                rows.append((float(np.median(c)), float(np.polyfit(d, c, 1)[0])))
    rows = np.array(rows).reshape(-1, 2)
    out = []
    for lo, hi in zip(CODE_EDGES[:-1], CODE_EDGES[1:]):
        b = e & (C >= lo) & (C < hi)
        t = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
        out.append(dict(lo=int(lo), hi=int(hi), n_tile=int(len(t)), slope_tile=float(np.median(t[:, 1])) if len(t) >= 5 else None,
                        n_edge=int(b.sum()), slope_grad=float(proj[b].sum() / g2[b].sum()) if b.sum() >= 200 else None))
    return out


def tone_bw(root):
    from PIL import Image
    res = {}
    for film, negdir in BW:
        for f in sorted((root / film).glob("*.jpg")):
            nf = root / film / negdir / f"{f.name.split('-')[0]}.jpg"
            Y = np.asarray(Image.open(f).convert("L"), float)
            N = np.asarray(Image.open(nf).convert("L"), float)
            Tb, cb = base_surface(N)
            negD = -np.log10(np.clip(srgb_lin(N), 1e-4, None) / Tb)
            reg = register(Y, negD)
            Ys = gaussian_filter(Y, SIG); nd = gaussian_filter(negD, 0.5)
            rf = refine(Ys, nd, reg)
            yy, xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]].astype(float)
            py, px = rf[1] * yy + reg[2] + rf[2], rf[1] * xx + reg[3] + rf[3]
            ok = (py >= 1) & (py < negD.shape[0] - 2) & (px >= 1) & (px < negD.shape[1] - 2)
            D = gaussian_filter(map_coordinates(nd, [py, px], order=1, mode="nearest"), SIG)
            res[f"{film}/{f.name}"] = dict(reg=list(reg), refine=list(rf), base_coef=np.round(cb, 5).tolist(), bins=local_slopes(Ys, D, ok))
            print(film, f.name, "corr %.3f" % rf[0], flush=True)
    return res


def pool(res):
    out = []
    for lo, hi in zip(CODE_EDGES[:-1], CODE_EDGES[1:]):
        v = {k: b["slope_tile"] for k, x in res.items() for b in x["bins"] if b["lo"] == lo and b["slope_tile"] is not None}
        g = [b["slope_grad"] for x in res.values() for b in x["bins"] if b["lo"] == lo and b["slope_grad"] is not None]
        s = np.array(list(v.values()))
        out.append(dict(lo=int(lo), hi=int(hi), n_frames=len(s), slope_median=float(np.median(s)) if len(s) else None,
                        slope_q25=float(np.percentile(s, 25)) if len(s) else None, slope_q75=float(np.percentile(s, 75)) if len(s) else None,
                        grad_median=float(np.median(g)) if g else None, n_frames_grad=len(g)))
    return out


def grain_tiles(Y, T=32, flat=1.6, lo=200, border=8):
    def detrend(t):
        h, w = t.shape; yy, xx = np.mgrid[:h, :w]
        A = np.stack([np.ones(h * w), yy.ravel(), xx.ravel()], 1)
        c, *_ = np.linalg.lstsq(A, t.ravel(), rcond=None)
        return t - (A @ c).reshape(h, w)
    def boxmean(a, b):
        h, w = (a.shape[0] // b) * b, (a.shape[1] // b) * b
        return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
    out = []
    H, W = Y.shape
    for y in range(border, H - T + 1 - border, T):
        for x in range(border, W - T + 1 - border, T):
            t = Y[y:y + T, x:x + T]
            if t.mean() < lo:
                continue
            r = detrend(t)
            if boxmean(r, 4).var() > flat * boxmean(r, 2).var() / 4.0:
                continue
            v = r.ravel(); s = v.std()
            p05, p995 = np.percentile(v, [0.5, 99.5])
            out.append((float(t.mean()), float(np.sqrt(max(s * s - 1 / 12, 0))), float(np.mean(v ** 3) / s ** 3) if s > 0 else 0.0,
                        float(-p05), float(p995), float(np.mean(t < 240)), float(np.mean(t >= 254.5))))
    return np.array(out).reshape(-1, 7)


def grain_bins(a, min_n=3):
    res = []
    for lo, hi in zip(GRAIN_EDGES[:-1], GRAIN_EDGES[1:]):
        b = a[(a[:, 0] >= lo) & (a[:, 0] < hi)]
        r = dict(lo=int(lo), hi=int(hi), n=int(len(b)))
        if len(b) >= min_n:
            r.update(code=float(np.median(b[:, 0])), s_px=float(np.median(b[:, 1])), skew=float(np.median(b[:, 2])),
                     tail_lo=float(np.median(b[:, 3])), tail_hi=float(np.median(b[:, 4])),
                     frac_below_240=float(np.mean(b[:, 5])), frac_255=float(np.mean(b[:, 6])))
        res.append(r)
    return res


def grain_real(root):
    from PIL import Image
    out = {}
    for film, _ in BW:
        a = np.concatenate([grain_tiles(np.asarray(Image.open(f).convert("L"), float)) for f in sorted((root / film).glob("*.jpg"))])
        out[f"{film}/Y"] = grain_bins(a)
    for film in COLOUR:
        frames = [np.asarray(Image.open(f).convert("RGB"), float) for f in sorted((root / film).glob("*.jpg"))]
        for c, ch in enumerate("RGB"):
            out[f"{film}/{ch}"] = grain_bins(np.concatenate([grain_tiles(fr[..., c]) for fr in frames]))
        print(film, flush=True)
    # 整帧: 等于 255 的像素比例 (亮度 / 每通道)
    whole = {}
    for film in [b[0] for b in BW] + list(COLOUR):
        for f in sorted((root / film).glob("*.jpg")):
            a = np.asarray(Image.open(f).convert("RGB")); Y = np.asarray(Image.open(f).convert("L"), float)
            whole[f"{film}/{f.name}"] = dict(p999=float(np.percentile(Y, 99.9)), frac_ge250=float(np.mean(Y >= 250)),
                                             frac255_rgb=[float(np.mean(a[..., c] == 255)) for c in range(3)])
    return out, whole


def main(root, dst):
    root = Path(root)
    bw = tone_bw(root)
    grain, whole = grain_real(root)
    src = json.load(open(HERE / "t51" / "sources.json"))["rpl"]
    out = dict(_note="T55n 测量 (只存数字; 图像不进仓库)。tools/eval/t55n_shoulder.py。", zip=src["zip"], page=src["page"],
               bw_slope=dict(frames=bw, pooled=pool(bw), units="dCode/dD (翻拍漫射当量的银密度; 与 lab_tone.json 黑白同单位)"),
               grain=grain, whole_frame=whole)
    with gzip.open(dst, "wt", encoding="utf-8") as fh:
        json.dump(out, fh)
    for b in out["bw_slope"]["pooled"]:
        print(b)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
