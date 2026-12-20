"""T55n: 冲印店影调的高光段 (肩部) 与近纸白的颗粒 —— 真实 RPL 读数对模型 grain 模式 (只比较, 不拟合)。

真实 (data/t55n_highlight_reference.json; filmlab tools/eval/t55n_shoulder.py): 平均码值 ≥ 200 的均匀块的 σ_px、偏度、
低于 240 / 等于 255 的比例, 按块平均码值分档; 黑白影调的局部斜率 (扫描 ↔ 翻拍配准, 40 像素块) 各档的帧间中位。
模型: 均匀照片 (码值 205–254), grain 模式, RPL 像素间距 20 µm, Noritsu 空间传递, 固定定光, 8 位取整, 同一块统计;
冲印店影调 "rpl_noritsu" (T55n 肩部) 与 "rpl_noritsu_t55b" (216 以上直线外推)。
判据 (形状, 与量级无关): 真实 / 模型 的 σ_px 比在码值 215–247 之间的变化 (最大 / 最小) ≤ 1.5 (容差 TOL["sigma_shape"])。"""
import numpy as np

from .refdata import load

PX = 20.0
N = 192
CODES = (205, 215, 222, 227, 232, 237, 242, 245, 247, 250, 252, 254)
TOL = dict(sigma_shape=1.5)
CASES = (("kodak_trix_400", "xtol", "6_KODAK400TX/Y"), ("ilford_hp5_plus", "d76", "7_ILFORDHP5PLUS/Y"),
         ("kodak_portra_400", None, "2_KODAKPORTRA400/R"))


def _tile_stats(Y, T=32, border=8):
    out = []
    H, W = Y.shape
    yy, xx = np.mgrid[:T, :T]
    A = np.stack([np.ones(T * T), yy.ravel(), xx.ravel()], 1)
    for y in range(border, H - T + 1 - border, T):
        for x in range(border, W - T + 1 - border, T):
            t = Y[y:y + T, x:x + T]
            c, *_ = np.linalg.lstsq(A, t.ravel(), rcond=None)
            v = t.ravel() - A @ c; s = v.std()
            out.append((t.mean(), np.sqrt(max(s * s - 1 / 12, 0)), np.mean(v ** 3) / s ** 3 if s > 0 else 0.0,
                        np.mean(t < 240), np.mean(t >= 254.5)))
    a = np.array(out)
    return dict(code=float(np.median(a[:, 0])), s_px=float(np.median(a[:, 1])), skew=float(np.median(a[:, 2])),
                frac_below_240=float(a[:, 3].mean()), frac_255=float(a[:, 4].mean()))


def model_rows(film, dev, lab, channel):
    import silvergrain as sg
    from ..image import srgb_encode
    from . import measure as M
    rows = []
    for code in CODES:
        v = ((code / 255 + 0.055) / 1.055) ** 2.4
        r = sg.apply_to_image(np.full((N, N, 3), v), film, dev, format=N * PX / 1000.0, mode="grain", scanner="noritsu_rpl", seed=1,
                              method="auto", film_gauge="120", timing="fixed", lab=lab)
        Y = M.to_code(r.linear) if channel == "Y" else 255 * srgb_encode(np.clip(r.linear[..., "RGB".index(channel)], 0, 1))
        rows.append(dict(photo_code=code, **_tile_stats(np.round(Y))))
    return rows


def _at(rows, code, q):
    c = np.array([r["code"] for r in rows]); v = np.array([r[q] for r in rows]); o = np.argsort(c)
    return float(np.interp(code, c[o], v[o]))


def run(log=print):
    ref = load("t55n_highlight_reference.json")
    out = dict(tolerance=TOL, bw_slope_pooled=ref["bw_slope_pooled"], whole_frame_max=ref["whole_frame_max"], cases={})
    for film, dev, key in CASES:
        real = [b for b in ref["grain"][key] if "s_px" in b]
        ch = key.split("/")[1]
        res = dict(real=real)
        for lab in ("rpl_noritsu", "rpl_noritsu_t55b"):
            rows = model_rows(film, dev, lab, ch)
            cmp = [dict(code=b["code"], real_s_px=b["s_px"], model_s_px=_at(rows, b["code"], "s_px"),
                        ratio=b["s_px"] / _at(rows, b["code"], "s_px"), real_skew=b["skew"], model_skew=_at(rows, b["code"], "skew"),
                        real_below_240=b["frac_below_240"], model_below_240=_at(rows, b["code"], "frac_below_240"),
                        real_255=b["frac_255"], model_255=_at(rows, b["code"], "frac_255"))
                   for b in real if 212 <= b["code"] <= 248]
            r = np.array([c["ratio"] for c in cmp])
            res[lab] = dict(rows=rows, compare=cmp, ratio_spread=float(r.max() / r.min()), passed=bool(r.max() / r.min() <= TOL["sigma_shape"]))
            log(f"  t55n {film} {lab}: σ 真实/模型 " + ", ".join(f"{c['code']:.0f}: {c['ratio']:.2f}" for c in cmp)
                + f"; 变化 {r.max() / r.min():.2f}")
        out["cases"][f"{film}@{dev}"] = res
    return out
