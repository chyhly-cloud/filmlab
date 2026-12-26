"""T60 实时预览: 把参考引擎 (develop.py 的默认管线) 的每一级烘焙成查找表, 供 realtime/index.html 的 WebGL 着色器使用。
没有拟合: 每张表都是直接调用引擎对应的那一级得到的。说明见 docs/tasks/T60_REALTIME.md。
用法: python3 tools/realtime/bake.py [realtime/data] [胶片…]

每种胶片 (JSON, 数组为 base64 的 float16 / float32 小端):
  expose[光源]  反射率表: (色度 x, 色度 y, 亮度) → 三层直接曝光 / 亮度, 以及光晕源 / 亮度 (已含测光常数)
  halo          每层光晕核的径向密度 (每 µm², 0–6000 µm) 与总量
  push[档]      显影: 一次显影量曲线 S/cap、抑制矩阵 A、"抑制后有效曝光 → 最终染料 (黑白: 银) 量" 曲线、扫描定光 K
  scan          染料量 → 归一化底片密度 (负片) 或成片线性 sRGB (反转片)
  grain         像素 / 粗细 q (µm) × 染料量 → 标准差与相邻像素相关
公用 paper.json: 数字相纸曲线与相纸密度 → 线性 sRGB (彩色负片)。"""
import base64, json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R0))
from filmlab import chemistry, film, generation, grain, lights, spectral            # noqa: E402
from filmlab import engine as E                                                      # noqa: E402
from filmlab.develop import BW_CHAIN, COLOUR_CHAIN, METER_BIAS_EV, _balance, _silver_names   # noqa: E402
from filmlab.recipes import recipe                                                   # noqa: E402

FILMS = [("cinestill_800t", "CineStill 800T"), ("kodak_portra_400", "Kodak Portra 400"), ("kodak_portra_160", "Kodak Portra 160"),
         ("kodak_ektar_100", "Kodak Ektar 100"), ("kodak_gold_200", "Kodak Gold 200"), ("kodak_ultramax_400", "Kodak UltraMax 400"),
         ("fujifilm_pro_400h", "Fujifilm Pro 400H"), ("fujifilm_c200", "Fujifilm C200"), ("fujifilm_velvia_100", "Fujifilm Velvia 100"),
         ("fujifilm_provia_100f", "Fujifilm Provia 100F"), ("kodak_ektachrome_100", "Kodak Ektachrome E100"),
         ("kodak_trix_400", "Kodak Tri-X 400"), ("kodak_tmax_100", "Kodak T-Max 100"), ("ilford_hp5_plus", "Ilford HP5 Plus"), ("fuji_acros_100", "Fujifilm Acros 100"),
         ("kodak_trix_400@rodinal", "Kodak Tri-X 400 (Rodinal)")]
OVER, PUSH = [-2, -1, 0, 1, 2, 3], [0, 1, 2]
# 曝光表就取参考光谱表自己的结点 (xy 色度 × 对数亮度), 所以这一级没有插值误差; 色度裁到 Display P3 能到的范围
XS, YS, Y_AX = spectral.upsampling_table()[:3]
IX, IY = np.arange(8, 45), np.arange(2, 47)
Q_UM = [3.0, 4.5, 6.5, 9.0, 13.0, 18.0, 26.0, 40.0, 72.0]
X_LOG = np.linspace(-4.5, 5.0, 512)


def f16(a): return base64.b64encode(np.asarray(a, "<f2").tobytes()).decode()
def f32(a): return base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()


def make(key, bw, light=None, over=0.0, push=0, **k):
    generation.use(BW_CHAIN if bw else COLOUR_CHAIN); kw = recipe(key)
    kw.update(scene_lights=None, scene_illuminant=light or _balance(kw), timing="gray" if bw else "frame", roll=None, **k)
    if push: kw["push"] = push
    kw["exposure_ev"] = kw.get("exposure_ev", 0.0) + over - push
    return E.Engine(E.Params(**kw))


def expose_table(eng):
    """参考实现: 反射率 = 输入 (光源颜色先乘后除), 层曝光 / 亮度只与反射率的色度、亮度有关 (T62: 与曝光补偿无关)。"""
    Y, y, x = np.meshgrid(Y_AX, YS[IY], XS[IX], indexing="ij"); xyz = np.stack([x / y * Y, Y, (1 - x - y) / y * Y], -1)
    ill = lights.light_rgb(spectral.illuminant(eng.p.scene_illuminant)); k = 10.0 ** (eng.log_k - eng.e.speed_loss + eng.layer_cal)
    rgb = xyz @ np.linalg.inv(spectral._SRGB_TO_XYZ).T * ill
    d = film.expose(rgb, eng.M) * k / Y[..., None]
    h = eng.halo(rgb) * k / Y[..., None] if eng.halo is not None else np.zeros_like(d)
    return np.clip(d, 0, None).astype(np.float32), np.clip(h, 0, None).astype(np.float32)       # (Y, y, x, 层)


def kernels(eng):
    if eng.halo is None: return None
    e, v = eng.e, eng.v; rho = film.bounce_retention(e.stock, v); d, w = eng._halo_oblique_densities(), eng._halo_oblique_ws(); g, pl = eng._halo_extra()
    out, tot = np.zeros((3, 601)), []
    for c in range(3):
        k = film.layer_halation_kernel(10.0, v, rho[c], d[c], w[c], g[c], pl, eng._plate_diffuse()); n = k.shape[0] // 2
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]; r = np.rint(np.hypot(yy, xx)).astype(int).ravel()
        p = np.bincount(r, k.ravel(), 601)[:601] / np.maximum(np.bincount(r, minlength=601)[:601], 1)
        out[c] = p / 100.0; tot.append(float(k.sum()))
    return out, tot


def develop(eng):
    """→ (first 曲线, A, u 轴, 最终染料 / 银曲线)。first = 一次显影量 / cap; u = logH − first·A; 之后各层独立。"""
    got = {}; f0 = chemistry.develop_image

    def spy(e, logH, tau, inhib, blur, kind="color", cross=None):
        got.update(S=chemistry.kinetic_curve(e.S_nom if cross is None else chemistry.layer_response(e.S_nom, e.log_exposure, *cross), tau, e.log_exposure, kind), inhib=inhib); return f0(e, logH, tau, inhib, blur, kind, cross)
    chemistry.develop_image = spy
    try: st = eng._develop(np.repeat(X_LOG[:, None], 3, 1))
    finally: chemistry.develop_image = f0
    e = eng.e; first = np.stack([np.interp(X_LOG, e.log_exposure, got["S"][:, c]) for c in range(3)], 1) / e.halide_cap
    A = chemistry._dir_matrix(got["inhib"], e.design == "negative") if got["inhib"] > 0 else np.zeros((3, 3))
    if e.design == "bw": A = np.diag(np.diag(A))
    u = X_LOG[:, None] - first @ A; y = st.silver if e.design == "bw" else st.dye
    assert np.allclose(st.halide, 0) and (e.design == "bw" or np.allclose(st.silver, 0))
    res = np.empty_like(u)
    for c in range(3):
        o = np.argsort(u[:, c], kind="stable"); res[:, c] = np.interp(X_LOG, u[o, c], y[o, c])
    return first, A, res


def state(eng, y):
    z = np.zeros_like(y); bw = eng.e.design == "bw"
    return chemistry.FilmState(latent=None, halide=z, silver=y if bw else z, dye=z if bw else y, coupler=None, remjet=False,
                               dye_agent=eng._gray_state().dye_agent)


def grain_table(eng, ymax, levels):
    """均匀片上直接跑引擎的颗粒级 → 标准差、相邻相关。q = 像素 / 粗细: 粗细 k 与像素 p 只以 p / k 出现 (投影截面守恒)。"""
    bw = eng.e.design == "bw"; n = 160; sd, rho = [], []
    for q in Q_UM:
        s, r = [], []
        for t in levels:
            y = np.full((n, n, 3), 0.0) + t * ymax; st = state(eng, y); st.image_silver = y; eng.px_um = q
            grain.SILVER_METHOD = "closed_form"
            eng._grain_silver(st); a = st.silver if bw else st.dye
            a = a - a.mean((0, 1)); v = (a ** 2).mean((0, 1)); s.append(np.sqrt(v))
            r.append(0.5 * ((a[1:] * a[:-1]).mean((0, 1)) + (a[:, 1:] * a[:, :-1]).mean((0, 1))) / np.maximum(v, 1e-12))
        sd.append(s); rho.append(np.median(np.array(r)[len(levels) // 4:], 0))
    grain.SILVER_METHOD = "explicit"
    return np.array(sd), np.array(rho)


def bake(key, name):
    base = key.split("@")[0]; bw = base in _silver_names(); eng = make(key, bw); e = eng.e
    pol = "bw" if bw else ("negative" if eng.scanner is not None else "positive")
    acut = max([getattr(chemistry.DEVELOPERS.get(getattr(d, "developer", None)), "acutance", 0.0) for d in eng.proc.steps])
    assert "emulsion_mtf" not in eng.p.corrections        # 乳剂散射 = 高斯 4 µm (common.scatter_um)
    o = dict(key=key, name=name, kind=pol, balance=str(eng.p.scene_illuminant), xy=dict(x0=float(XS[IX[0]]), x1=float(XS[IX[-1]]), nx=len(IX), y0=float(YS[IY[0]]), y1=float(YS[IY[-1]]), ny=len(IY)), yaxis=Y_AX.tolist(), x=[X_LOG[0], X_LOG[-1], len(X_LOG)],
             blur_um=12.0 * (1 + 2 * acut), meter_bias=METER_BIAS_EV.get(base, 0.0), ev0=float(eng.p.exposure_ev), over=OVER, expose={}, push={})
    for L in dict.fromkeys(["D55", str(eng.p.scene_illuminant)]):
        d, h = expose_table(make(key, bw, L)); o["expose"][L] = dict(direct=f16(d), halo=f16(h))
    hk = kernels(eng); o["halo"] = None if hk is None else dict(step_um=10.0, density=f32(hk[0]), total=hk[1])
    ymax = np.zeros(3)
    for p in PUSH if pol != "positive" else [-1, 0, 1, 2]:
        ep = make(key, bw, push=p); first, A, y = develop(ep); ymax = np.maximum(ymax, y.max(0))
        d = dict(first=f32(first), A=A.tolist(), final=f32(y))
        if eng.scanner is not None:
            T = []
            for ov in OVER:
                en = make(key, bw, over=ov, push=p); t = en.scanner.timing if bw else en._lab_base
                assert t.x_knee is None and np.allclose(t.s, t.s[0]); off, r = t.M if t.M is not None else (np.zeros(3), np.ones(3))
                T.append(dict(K=np.asarray(t.K, float).tolist(), s=float(t.s[0]), off=np.asarray(off, float).tolist(), r=np.asarray(r, float).tolist(),
                              gray=None if bw else np.asarray(en._lab_gray, float).tolist()))
            d["timing"] = T
        o["push"][str(p)] = d
    top = ymax * 1.2
    if bw:
        s = np.linspace(0, 1, 256)[:, None] * top; o["scan"] = dict(n=256, top=top.tolist(), table=f32(eng.scanner.normalized_density(eng._transmittance(state(eng, s)))[:, 1]))
        from filmlab.scanning import spatial
        L = spatial.LABS[E.SCAN_SPATIAL_LAB]; o["spatial"] = dict(optics_px=L.optics_px, usm_sigma=L.usm_sigma_px, usm_amount=L.usm_amount)
    else:
        n = 17 if pol == "negative" else 33; ax = [np.linspace(0, top[c], n) for c in range(3)]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); st = state(eng, g)
        if pol == "negative": t = eng.scanner.normalized_density(eng._transmittance(st))
        else:
            t = spectral.xyz_to_srgb(eng.view_xyz(st), eng.white_xy); t = np.sign(t) * np.abs(t) ** (1 / 2.2)
        o["scan"] = dict(n=n, top=top.tolist(), table=f16(t.reshape(n, n, n, 3)))
    lv = np.array([0, .02, .05, .1, .18, .3, .45, .6, .8, 1.0]); sd, rho = grain_table(eng, ymax, lv)
    o["grain"] = dict(q=Q_UM, levels=lv.tolist(), top=ymax.tolist(), sd=f32(sd), rho=np.round(rho, 4).tolist())
    return o, eng


def paper(eng, eng_bw):
    dp = eng.scanner.digital_paper; n = 33; m = float(dp.curve.max()); ax = np.linspace(0, m, n)
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    out = eng.scanner._reference_print(g, dp.k); xs = np.linspace(dp.x[0], dp.x[-1], 512)
    b = eng_bw.scanner.digital_paper; assert np.allclose(b.curve, dp.curve) and np.allclose(b.x, dp.x)
    return dict(n=n, dmax=m, x=[float(xs[0]), float(xs[-1]), 512], curve=f32(np.interp(xs, dp.x, dp.curve)), k=float(dp.k),
                table=f16((np.sign(out) * np.abs(out) ** (1 / 2.2)).reshape(n, n, n, 3)), lab={k: list(v) for k, v in E.LAB_MEASURED_COLOUR.items()})


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else R0 / "realtime/data"); out.mkdir(parents=True, exist_ok=True); only = set(sys.argv[2:])
    before = generation.active()
    from filmlab import rawio
    from filmlab.develop import _camera_curve
    idx = []
    for key, name in FILMS:                                   # 只给出部分胶片时, 其余沿用目录里已有的
        f = key.replace("@", "-") + ".json"
        if not only or key in only:
            (out / f).write_text(json.dumps(bake(key, name)[0])); print(key, (out / f).stat().st_size // 1024, "KB", flush=True)
        if (out / f).exists():
            o = json.loads((out / f).read_text()); idx.append(dict(key=key, name=name, kind=o["kind"], file=f, balance=o["balance"]))
    neg, bwe = make("kodak_portra_400", False), make("kodak_trix_400", True)
    y, x = _camera_curve(); generation.use(COLOUR_CHAIN)
    lum = dict(size_um=list(rawio.MEASURED_SIZE_UM), offset=list(rawio.STOPS_SIZE), stops=list(rawio.STOPS_PRIOR), max=rawio.MAX_STOPS,
               ranges={n: list(rawio._stops_range(r)) for n, r in (("lamp", rawio.HIGHLIGHT_PRIOR[0][1]), ("large", rawio.HIGHLIGHT_PRIOR[1][1]), ("line", rawio.LINE_PRIOR[0]))},
               cd={"lamp": rawio.HIGHLIGHT_PRIOR[0][1], "large": rawio.HIGHLIGHT_PRIOR[1][1], "line": rawio.LINE_PRIOR[0]},
               prior={"lamp": rawio.HIGHLIGHT_PRIOR[0][2], "large": rawio.HIGHLIGHT_PRIOR[1][2], "line": rawio.LINE_PRIOR[1]}, lamp_area=rawio.HIGHLIGHT_PRIOR[0][0])
    from filmlab.develop import DAYLIGHT_CD_M2
    from silvergrain.formats import FILM_FORMATS
    if idx:
        (out / "common.json").write_text(json.dumps(dict(films=idx, paper=paper(neg, bwe), camera=dict(y=y.tolist(), x=x.tolist()), lamps=lum, daylight=DAYLIGHT_CD_M2, scan_psf_um=E.SCAN_PSF_UM, scatter_um=4.0,
                                                         formats={k: v[0] for k, v in FILM_FORMATS.items()})))
    generation.use(before)
