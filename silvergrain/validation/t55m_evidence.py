"""T55m: 截断像素的印片位置 (grain 模式) 与四项独立证据的检验。证据只有读数与 URL (data/t55m_evidence.json); 不拟合任何量。

0. clipped: 合成画面上被截断的白 (照片码值 255) 的颗粒。HDR 区 (线性 4.0, 照片截到 1) 与 LDR 区 (线性正好 1.0) 分开,
   比较 image.CLIP_ANCHOR = "off" (T55j–T55l) / "photo" (T55m 默认) / "lab" (负责人原话的锚: 冲印店定光) 下截断像素低于码值 240
   的比例、最暗码值, 以及 "lab" 锚随定光 (auto / fixed) 的变化。
1. hp5: HP5+ (EI 1600 推冲) 的 σ_D(D) 形状 (每 6.35 µm 像素, grainifier) 对模型 HP5+。扫描仪密度含片基 + 灰雾、非漫射, 没有标定:
   D_扫描 = D0 + q·D_净 (D0 0–0.15, q 1.0–1.4 为不确定带; 名义 D0 0.05, q 1.2)。形状 = σ(D)/σ(D_扫描 1.0)。模型: 数据库曲线 (D-76 档案,
   产品), RPL 翻拍曲线 (γ ≈ 0.84, T55h) 与 数据库曲线 × 1.4 (推冲的反差代用) —— 显影液模型没有推冲 (T50 结论 3)。
   另比较 σ(D_净 1.5)/σ(0.7) (T55g / T55h 的 RPL 留出量)。Double-X 不在数据库 (没有特性曲线), 比值只报告数据。
2. rodinal: Rodinal / D-76 的 48 µm RMS 倍数 (总密度 1), 模型 (产品路径, 宏观 Callier) 对 Schmidt 6 片。注意: T50 用同一张表定了 Rodinal 的
   成团参数, 这是复查, 不是独立证据。
3. colour_toe: 彩负每层 σ_48(D) 的趾部形状 (σ(Dmin)/峰值、峰值在 Dmin 之上的位置、平台/峰值), 模型 Portra 160 / 400 与按 Verita 200D 的
   数据册曲线 (5 点读数) 推导的 "Verita 式 200D" (T46 通用推导: EI 200, D55, T 颗粒 0.12 µm, ECN-2) 对 Verita 200D 三层与 Shafer & DeCaro 1999。
4. fuji: Fuji 2005 的 RMS (Dmin 之上 1.0, 48 µm)。这些是 T46 的训练行, 只报告 T46 留一预测 / 公布值 (data/t46_loo_reference.json)。
"""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
TOL = dict(hp5_shape=0.15, rodinal=0.20, toe_ratio=0.10, toe_position=0.10, fuji=0.25)
SIDE48 = 48.0 * np.sqrt(np.pi) / 2


def evidence():
    return json.loads((DATA / "t55m_evidence.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 0. 截断像素
def clipped(n=96):
    import silvergrain as sg
    from .. import image as I
    img = np.full((2 * n, 3 * n, 3), 0.18)
    img[:n, :n] = 4.0                      # HDR: 照片截到 1, 该片的曝光是 4.0 (高于白 4.5 档以上)
    img[:n, n:2 * n] = 1.0                 # LDR: 照片 = 1.0 (8 位 255), 该片的曝光也是 1.0
    img[:n, 2 * n:] = 0.5
    regions = dict(hdr=(slice(4, n - 4), slice(4, n - 4)), ldr=(slice(4, n - 4), slice(n + 4, 2 * n - 4)))
    out = {}
    old = I.CLIP_ANCHOR
    try:
        for film in ("kodak_trix_400", "kodak_portra_400"):
            res = {}
            for anchor, timing in (("off", "auto"), ("photo", "auto"), ("photo", "fixed"), ("lab", "auto"), ("lab", "fixed")):
                I.CLIP_ANCHOR = anchor
                r = sg.apply_to_image(img, film, format=3 * n * 6.0 / 1000, seed=5, timing=timing)
                e = r.encoded * 255
                row = dict(clipped=r.info.get("clipped"), anchor_D=(r.info.get("clip_anchor") or {}).get("D"))
                for k, (ys, xs) in regions.items():
                    v = e[ys, xs]
                    v = v @ np.array([0.2126, 0.7152, 0.0722]) if film == "kodak_trix_400" else v.reshape(-1, 3)
                    row[k] = dict(below_240=float(np.mean(v < 240)), darkest=float(v.min()), mean=float(v.mean()))
                res[f"{anchor}_{timing}"] = row
            out[film] = res
    finally:
        I.CLIP_ANCHOR = old
    return out


# ------------------------------------------------------------------ 1. HP5+ 形状
def _sigma_net(spec, nets, side, psf=0.0):
    from .. import silver
    lh = np.linspace(-6, 3, 1801)
    D = silver.silver_curve(spec, lh); f = float(silver.silver_density(spec, 0.0))
    Dm = np.maximum.accumulate(D - f + 1e-12 * np.arange(len(D)))
    return np.array([float(silver.silver_granularity(spec, 10 ** np.interp(n, Dm, lh), [side], psf_um=psf, adjacent=False)[0]) for n in nets])


def hp5_specs():
    from ..emulsion import _film, derive
    from .t55h_ilford import curve_from_gamma, spec_with_curve
    f = _film("ilford_hp5_plus"); c = f.curve()
    g = json.loads((DATA / "ilford_3d_evidence.json").read_text(encoding="utf-8"))["rpl_negative_gamma"]["7_ILFORDHP5PLUS"]["gamma_by_D"]
    lh0 = np.log10(0.8 / f.ei) + np.asarray(c["x"])
    return {"database_d76": derive("ilford_hp5_plus", "d76").spec,
            "rpl_curve_gamma084": spec_with_curve("ilford_hp5_plus", *curve_from_gamma(g, f.ei)),
            "database_x1.4": spec_with_curve("ilford_hp5_plus", lh0, 1.4 * np.asarray(c["net"]))}


def hp5():
    ev = evidence()["hp5_grainifier"]
    Ds = np.asarray(ev["density_scanner"]); sh = np.asarray(ev["sigma_px_hp5"])
    dx = np.array([np.nan if v is None else v for v in ev["sigma_px_double_x"]])
    ok = Ds <= ev["reliable_max_D"]
    s1 = float(np.interp(1.0, Ds, sh))
    data_shape = {f"{d:.2f}": float(s / s1) for d, s in zip(Ds[ok], sh[ok])}
    ratio = {f"{d:.2f}": float(a / b) for d, a, b in zip(Ds, sh, dx) if np.isfinite(b) and d <= ev["reliable_max_D"]}
    nets = np.linspace(0.0, 2.3, 47)
    test_D = [0.35, 0.55, 0.75, 1.35, 1.55, 1.75, 1.95]
    out = dict(data_shape=data_shape, data_ratio_hp5_over_double_x=ratio,
               data_ratio_median=float(np.median(list(ratio.values()))), models={})
    for name, sp in hp5_specs().items():
        s6 = _sigma_net(sp, nets, 6.35)
        s48 = _sigma_net(sp, np.array([0.7, 1.0, 1.5]), SIDE48)
        m = dict(s48_15_over_07=float(s48[2] / s48[0]), s6_15_over_07=float(np.interp(1.5, nets, s6) / np.interp(0.7, nets, s6)),
                 s48_at_1=float(s48[1] * 1e3), band={})
        for D0 in (0.0, 0.05, 0.15):
            for q in (1.0, 1.2, 1.4):
                f = lambda d: float(np.interp((d - D0) / q, nets, s6))
                rel = {f"{d:.2f}": f(d) / f(1.0) / data_shape[f"{d:.2f}"] for d in test_D}
                m["band"][f"D0={D0},q={q}"] = dict(model_over_data=rel, max_abs_log=float(max(abs(np.log(v)) for v in rel.values())),
                                                   max_abs_log_le_155=float(max(abs(np.log(v)) for k, v in rel.items() if float(k) <= 1.55)))
        nom = m["band"]["D0=0.05,q=1.2"]
        m["nominal"] = nom
        m["pass_nominal"] = bool(nom["max_abs_log"] <= np.log(1 + TOL["hp5_shape"]))
        m["pass_nominal_le_155"] = bool(nom["max_abs_log_le_155"] <= np.log(1 + TOL["hp5_shape"]))
        m["pass_any_mapping"] = bool(min(b["max_abs_log"] for b in m["band"].values()) <= np.log(1 + TOL["hp5_shape"]))
        out["models"][name] = m
    # RPL 留出量 σ(1.5)/σ(0.7) (净 D) 在 grainifier 上的对应: 扫描仪 D = D0 + q·D_净
    gr = {}
    for D0 in (0.0, 0.05, 0.15):
        for q in (1.0, 1.2, 1.4):
            a, b = D0 + q * 0.7, D0 + q * 1.5
            gr[f"D0={D0},q={q}"] = float(np.interp(b, Ds, sh) / np.interp(a, Ds, sh))
    fs = json.loads((DATA / "realscan_rpl_filmside.json").read_text(encoding="utf-8"))["film_side"]["7_ILFORDHP5PLUS"]
    rpl = {r["D"]: r["s48"] for r in fs}
    out["growth_15_07"] = dict(grainifier=gr, grainifier_range=[min(gr.values()), max(gr.values())], rpl_real=rpl[1.5] / rpl[0.7],
                               model={k: v["s48_15_over_07"] for k, v in out["models"].items()})
    return out


# ------------------------------------------------------------------ 2. Rodinal / D-76
def rodinal():
    from ..emulsion import derive
    from ..render import granularity
    ev = evidence()["rodinal_d76_schmidt"]
    rows = {}
    for k, d in ev["films"].items():
        meas = d["ratio"] if "ratio" in d else d["rodinal"] / d["d76"]
        s = {}
        for dev in ("d76", "rodinal"):
            em = derive(d["db"], dev)
            s[dev] = 1e3 * float(granularity(em, 1.0 - em.base_density, net=False))     # 总密度 1 (Schmidt 的口径)
        r = s["rodinal"] / s["d76"]
        rows[k] = dict(model_d76=s["d76"], model_rodinal=s["rodinal"], model_ratio=r, measured_ratio=meas, model_over_measured=r / meas,
                       dilution=d["dilution"], pass_tol=bool(abs(np.log(r / meas)) <= np.log(1 + TOL["rodinal"])))
    gm = lambda xs: float(np.exp(np.mean(np.log(xs))))
    mr = [v["model_ratio"] for v in rows.values()]; me = [v["measured_ratio"] for v in rows.values()]
    q = [v["model_over_measured"] for v in rows.values()]
    return dict(rows=rows, geomean_model=gm(mr), geomean_measured=gm(me), geomean_model_over_measured=gm(q),
                n_under=int(sum(x < 1 for x in q)), n_pass=int(sum(v["pass_tol"] for v in rows.values())), n=len(rows),
                tolerance=TOL["rodinal"])


# ------------------------------------------------------------------ 3. 彩负趾部
def _toe_metrics(D, s, plateau=(1.0, 2.0)):
    """D: 净密度 (Dmin = 0), s: σ。返回 σ(Dmin)/峰值, 峰值位置, 平台/峰值 (平台 = 净 D 在 plateau 内的平均)。"""
    D = np.asarray(D, float); s = np.asarray(s, float)
    i = int(np.argmax(s)); pk = float(s[i])
    m = (D >= plateau[0]) & (D <= plateau[1])
    if m.sum() < 2:
        grid = np.linspace(plateau[0], plateau[1], 11); j = np.argsort(D)
        pl = float(np.mean(np.interp(grid, D[j], s[j])))
    else:
        pl = float(np.mean(s[m]))
    return dict(dmin_over_peak=float(s[np.argmin(D)] / pk), peak_above_dmin=float(D[i]), plateau_over_peak=pl / pk, peak=pk)


def verita_curve():
    """Verita 200D 数据册的 5 点读数 → 每层净密度曲线 (R, G, B 列; 线性插值, 横轴 0.05 步长)。"""
    from ..films import Curve
    v = evidence()["colour_toe"]["verita_200d"]
    lx = np.asarray(v["density_logH"]); x = np.arange(lx[0], lx[-1] + 1e-9, 0.05)
    D = np.stack([np.interp(x, lx, np.asarray(v["density"][c]) - v["density"][c][0]) for c in "RGB"], -1)
    return Curve(x, D, "negative")


def colour_toe():
    from .. import dye
    from ..emulsion import derive, process_params, universal
    ev = evidence()["colour_toe"]
    data = {}
    v = ev["verita_200d"]
    lx = np.asarray(v["density_logH"])
    for c in "BGR":
        Dn = np.interp(v["logH"], lx, np.asarray(v["density"][c]) - v["density"][c][0])
        Dp = float(np.interp(v["sigma_peak_logH"][c], lx, np.asarray(v["density"][c]) - v["density"][c][0]))
        mt = _toe_metrics(Dn, v["sigma"][c])
        mt["peak_above_dmin"] = Dp
        mt["dmin_over_peak"] = v["sigma"][c][0] / v["sigma_peak"][c]
        data[f"verita_{c}"] = mt
    sd = ev["shafer_decaro_1999"]
    D = np.asarray(sd["D"]) - min(sd["D"]); s = np.asarray(sd["sigma"])
    mt = _toe_metrics(D, s, plateau=(0.5, 1.9)); mt["dmin_over_peak"] = float(np.mean(s[D == 0]) / s.max())
    data["shafer_decaro"] = mt
    keys = ("dmin_over_peak", "peak_above_dmin", "plateau_over_peak")
    band = {k: [min(x[k] for x in data.values()), max(x[k] for x in data.values())] for k in keys}
    tol = {"dmin_over_peak": TOL["toe_ratio"], "peak_above_dmin": TOL["toe_position"], "plateau_over_peak": TOL["toe_ratio"]}
    models = {}

    def layers(sp, curve, ei):
        Hx = dye.exposure_axis(curve, ei)
        res = {}
        for c in range(3):
            Dm, sg = dye.layer_curves(sp, c, Hx[:, c])
            Dm = Dm - Dm.min(); j = np.argsort(Dm)
            res["RGB"[c]] = _toe_metrics(Dm[j], sg[j])
            res["RGB"[c]]["rows"] = [dict(D=float(d), s48=float(np.interp(d, Dm[j], sg[j]) * 1e3)) for d in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0, 1.5, 2.0)
                                     if d <= Dm.max()]
        return res
    for key in ("kodak_portra_160", "kodak_portra_400"):
        em = derive(key)
        models[key] = layers(em.spec, em.curve, em.film.ei)
    cv = verita_curve()
    sp = dye.derive_spec(cv, float(v["ei"]), v["illuminant"], universal(), kind="dye", thickness_um=0.12, process=process_params(v["process"]))
    models["verita_like_200d"] = layers(sp, cv, float(v["ei"]))
    lead = {"dmin_over_peak": [0.55, 0.65], "peak_above_dmin": [0.2, 0.4], "plateau_over_peak": [0.5, 0.75]}
    for mk, res in models.items():
        for ch, x in res.items():
            x["pass"] = {k: bool(band[k][0] - tol[k] <= x[k] <= band[k][1] + tol[k]) for k in keys}
            x["inside_data_range"] = {k: bool(band[k][0] <= x[k] <= band[k][1]) for k in keys}
            x["inside_lead_pattern"] = {k: bool(lead[k][0] <= x[k] <= lead[k][1]) for k in keys}
    return dict(data=data, band=band, tolerance=tol, lead_pattern=lead, models=models,
                verita_like_note="Verita 200D 数据册 p. 3 的 5 点密度读数 (±15%) 线性插值为每层曲线, 其余为 T46 通用推导 (EI 200, D55, T 颗粒 0.12 µm, ECN-2); 趾部只有 logH −3 与 −2 两点, 峰值位置分辨不了")


# ------------------------------------------------------------------ 4. Fuji 2005
def fuji():
    ev = evidence()["fuji_2005"]
    ref = json.loads((DATA / "t46_loo_reference.json").read_text(encoding="utf-8"))["loo"]
    rows = {}
    for k, name in (("pro400h", "Pro 400H"), ("xtra400", "Superia X-TRA 400")):
        r = ref[k]["ratio"]
        rows[k] = dict(film=name, official=ev["rms"][name], loo_model_over_official=r, db=ev["db_films"][name],
                       pass_tol=bool(abs(np.log(r)) <= np.log(1 + TOL["fuji"])))
    proxy = {k: dict(loo_model_over_official=ref[k]["ratio"], curve=v) for k, v in ev["proxy_rows"].items()}
    return dict(rows=rows, proxy_rows=proxy, tolerance=TOL["fuji"], independence=ev["independence"])


def run(log=print):
    out = dict(tolerance=TOL)
    out["clipped"] = clipped(); log("  t55m clipped")
    out["hp5"] = hp5(); log("  t55m hp5")
    out["rodinal"] = rodinal(); log("  t55m rodinal")
    out["colour_toe"] = colour_toe(); log("  t55m colour_toe")
    out["fuji"] = fuji(); log("  t55m fuji")
    return out
