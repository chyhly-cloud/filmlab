"""apply_to_image: 任意照片 (8 / 16 位 sRGB、线性浮点、单色), 两种模式, 物理定义的各步。"""
import numpy as np
import pytest

import silvergrain as sg
from silvergrain.image import srgb_encode


def _photo(h=96, w=144, mono=False):
    rng = np.random.default_rng(0)
    y = np.linspace(0.02, 0.9, w)[None, :].repeat(h, 0)
    img = np.stack([y, y * 0.8, y * 0.6], -1) * (1 + 0.0 * rng.random((h, w, 1)))
    return img[..., 1] if mono else img


def test_grain_mode_keeps_mean_and_hue():
    img = _photo()
    r = sg.apply_to_image(img, "kodak_trix_400", format="35mm", seed=1, method="explicit")
    o = r.linear
    assert o.shape == img.shape
    blocks = lambda a: a[:, :, 1].reshape(96, 12, 12).mean((0, 2))
    assert np.allclose(blocks(o) / blocks(img), 1.0, atol=0.06)
    # 黑白颗粒只在亮度上: 三通道同一相对起伏, 色比不变
    assert np.allclose(o[..., 0] / np.maximum(o[..., 1], 1e-9), img[..., 0] / img[..., 1], rtol=1e-6, atol=1e-6)
    assert r.info["px_um"] == pytest.approx(36000 / 144) and r.info["mode"] == "grain"


def test_colour_film_grain_per_layer():
    img = _photo()
    o = sg.apply_to_image(img, "kodak_portra_400", seed=2, scanner=None).linear
    rel = o / img - 1
    c = np.corrcoef(rel[..., 0].ravel(), rel[..., 2].ravel())[0, 1]
    assert abs(c) < 0.3                                          # 各层染料颗粒独立 (冲印店的亮度锐化会让通道相关, 见 T55e)
    assert np.all(np.abs(rel.mean((0, 1))) < 0.03)


def test_inputs_8bit_16bit_mono():
    img = _photo()
    u8 = np.round(srgb_encode(img) * 255).astype(np.uint8)
    u16 = np.round(srgb_encode(img) * 65535).astype(np.uint16)
    a = sg.apply_to_image(u8, "kodak_trix_400", seed=3)
    b = sg.apply_to_image(u16, "kodak_trix_400", seed=3)
    assert a.info["input"]["bits"] == 8 and b.info["input"]["bits"] == 16
    assert np.abs(a.linear - b.linear).mean() < 0.01
    m = sg.apply_to_image(_photo(mono=True), "kodak_trix_400", seed=3)
    assert m.linear.ndim == 2


def test_full_mode_lab_tone_and_timing():
    grey = np.full((64, 64, 3), 0.18)
    r = sg.apply_to_image(grey, "kodak_trix_400", mode="full", seed=1)
    assert r.linear.mean() == pytest.approx(0.18, rel=0.06)        # 自动定光: 整帧平均密度 → 码值 118
    lo = sg.apply_to_image(grey, "kodak_trix_400", mode="full", timing="fixed", exposure_ev=-2, seed=1).linear.mean()
    hi = sg.apply_to_image(grey, "kodak_trix_400", mode="full", timing="fixed", exposure_ev=2, seed=1).linear.mean()
    assert lo < 0.18 / 3 and hi > 0.18 * 2                       # 固定定光: 影调跟着该片的曲线与冲印店影调
    au = sg.apply_to_image(grey, "kodak_trix_400", mode="full", exposure_ev=2, seed=1).linear.mean()
    assert au == pytest.approx(0.18, rel=0.06)                   # 自动定光补偿曝光


def test_legacy_lab_none_still_available():
    grey = np.full((64, 64, 3), 0.18)
    r = sg.apply_to_image(grey, "kodak_trix_400", mode="full", lab=None, seed=1)
    assert r.linear.mean() == pytest.approx(0.18, rel=0.06) and "scan" in r.info


def test_exposure_metering_and_filter():
    grey = np.full((32, 32, 3), 0.18)
    r = sg.expose(grey, "kodak_trix_400")
    assert np.allclose(r.H, 10 / 400)                            # 18% 灰 → H = 10/EI
    assert np.allclose(sg.expose(grey, "kodak_trix_400", exposure_ev=1).H, 20 / 400)
    f = sg.expose(grey, "kodak_trix_400", filter="25")           # 补偿后中性灰不变
    assert np.allclose(f.H, 10 / 400, rtol=1e-6)
    assert f.info["filter"]["filter_stops"][0] > 2               # Wratten 25 的系数约 3 档 (Kodak 公布 8×)
    red = np.zeros((8, 8, 3)); red[..., 0] = 0.3
    assert sg.expose(red, "kodak_trix_400", filter="25").H.mean() > sg.expose(red, "kodak_trix_400").H.mean()


def test_scanner_and_output_px_and_seed():
    img = _photo()
    a = sg.apply_to_image(img, "kodak_trix_400", scanner="noritsu_rpl", seed=5)
    b = sg.apply_to_image(img, "kodak_trix_400", scanner="noritsu_rpl", seed=5)
    assert np.array_equal(a.linear, b.linear)
    c = sg.apply_to_image(img, "kodak_trix_400", output_px=72, seed=5)
    assert c.linear.shape == (48, 72, 3) and c.info["px_um"] == pytest.approx(500.0)


def test_grain_mode_coarse_positive_and_mean():
    """k = 3: 输出恒为正, 不超过 1; 平均 = 照片经 −log⟨T⟩ 的物理偏移 g(u + E[δ]) / g(u) (冲印店影调传递), 别无其他偏移。"""
    from silvergrain.image import srgb_decode, srgb_encode
    from silvergrain.labtone import tone
    g = np.full((256, 384, 3), 0.18)
    r = sg.apply_to_image(g, "kodak_trix_400", grain_scale=3.0, format=384 * 12 / 1000, seed=2, method="closed_form",
                          keep_render=True, scanner=None)              # 只看颗粒与影调 (冲印店 USM 另会把少数像素推到 0)
    assert r.linear.min() > 0.0 and r.linear.max() <= 1.0
    (T,) = tone("rpl_noritsu", "bw")
    u = T.u_of(255 * srgb_encode(0.18))
    Ed = float((r.render.density - r.render.mean).mean())
    want = srgb_decode(T.code_of(u + Ed) / 255) / 0.18
    assert r.linear.mean() / 0.18 == pytest.approx(want, rel=0.01)


def test_bw_grain_on_colour_is_neutral_density():
    """黑白银粒在彩色照片上是中性密度: 色相 (色度方向) 严格不变, 不超过 1; 超过正像白的像素只把色度向白收 (亮度 = 颗粒的亮度),
    不截断亮的颗粒 (T55c)。"""
    rng = np.random.default_rng(0)
    img = np.stack([np.full((96, 128), 0.95), np.full((96, 128), 0.55), np.full((96, 128), 0.25)], -1) * rng.uniform(0.7, 1.0, (96, 128, 1))
    for sc in (None, "noritsu_rpl"):
        r = sg.apply_to_image(img, "kodak_trix_400", grain_scale=3.0, seed=4, scanner=sc)
        o = r.linear
        assert o.max() <= 1.0 + 1e-12
        L = np.array([0.2126, 0.7152, 0.0722])
        c, c0 = o - (o @ L)[..., None], img - (img @ L)[..., None]
        ok = np.linalg.norm(c, axis=-1) > 1e-3
        cos = (c * c0).sum(-1)[ok] / np.linalg.norm(c, axis=-1)[ok] / np.linalg.norm(c0, axis=-1)[ok]
        assert cos.min() > 1 - 1e-9
        assert o[..., 1].std() > 0.01 and 0.0 <= r.info["desaturated_fraction"] <= 1.0


def test_default_scanner_follows_lab():
    g = np.full((64, 64, 3), 0.18)
    assert sg.apply_to_image(g, "kodak_trix_400", seed=1).info["scanner"].startswith("Noritsu")
    assert sg.apply_to_image(g, "kodak_trix_400", seed=1, scanner=None).info["scanner"] is None
    assert sg.apply_to_image(g, "kodak_trix_400", seed=1, lab=None).info.get("scanner") is None


def test_lab_tone_data():
    from silvergrain.labtone import tone
    from silvergrain import database as db
    (T,) = tone("rpl_noritsu", "bw")
    assert np.all(np.diff(T.code) > 0) and T.code_of(0.0) == pytest.approx(118.0)
    assert 250 < float(T.slope(0.0)) < 360                       # 中灰处 dCode/dD (T51b RPL 实测 275–302 的量级)
    R, G, B = tone("rpl_noritsu", "colour")
    assert all(np.all(np.diff(c.code) > 0) for c in (R, G, B))
    d = db.load_json("lab_tone.json")["rpl_noritsu"]
    c = d["bw"]["curve"]
    assert d["bw"]["frames"] == 14 and d["zip"].startswith("https://") and len(c["slope_q25"]) == len(c["u"])
    i = int(np.argmin(np.abs(np.asarray(c["code"]) - 118)))
    assert c["slope_q25"][i] < c["slope_median"][i] < c["slope_q75"][i]


def test_grain_mode_equals_full_mode_fluctuation():
    """T55j: 照片的影调就是该片印出的影调时 (照片 = 这张底片无颗粒的印片), grain 模式每个像素的相对起伏 = full 模式同一像素的
    相对起伏 (同一底片、同一冲印店影调; 不加冲印店扫描)。"""
    from silvergrain.image import expose, finish_lab, lab_anchor, srgb_decode
    from silvergrain.labtone import tone
    from silvergrain.render import render
    img = np.zeros((96, 192, 3)); img[:, :64] = (0.45, 0.08, 0.06); img[:, 64:128] = (0.07, 0.10, 0.40); img[:, 128:] = 0.18
    for film in ("kodak_trix_400", "kodak_portra_400"):
        ex = expose(img, film)
        rr = render(ex.emulsion, exposure=ex.H, px_um=ex.px_um, seed=5)
        L = 1 if ex.emulsion.film.is_bw else 3
        Dm = np.asarray(rr.mean, float).reshape(96, 192, L)
        m = lab_anchor(ex, Dm)
        T = tone("rpl_noritsu", "bw" if L == 1 else "colour")
        base = np.stack([srgb_decode(T[c].code_of(Dm[..., c] - m[c]) / 255) for c in range(L)], -1)
        f, _ = finish_lab(ex, rr, mode="full")
        ex.rgb = np.repeat(base, 3, -1) if L == 1 else base                  # 照片 = 该片无颗粒的印片
        g, _ = finish_lab(ex, rr, mode="grain")
        c = 0 if L == 1 else 1
        rf = np.log(np.clip(f[..., c], 1e-9, None) / base[..., c if L == 3 else 0])
        rg = np.log(np.clip(g[..., c], 1e-9, None) / ex.rgb[..., c])
        ok = base[..., c if L == 3 else 0] > 0.01
        assert np.corrcoef(rf[ok], rg[ok])[0, 1] > 0.999
        assert rg[ok].std() == pytest.approx(rf[ok].std(), rel=0.01)


def test_grain_transfer_at_photo_tone_no_pepper():
    """T55j: 该片把一块印得比照片暗得多 (Tri-X 上的深红) 时, 在该片自己的印片位置传递 (T55d) 会把中间调的照片像素打成纯黑
    (胡椒点); 在照片的影调上传递则没有。"""
    img = np.full((160, 160, 3), 0.8); img[:, 100:] = (0.30, 0.025, 0.02)   # 大片亮中性: 自动定光把深红印得比照片暗
    out = {}
    for gd in ("film", "film_print"):
        r = sg.apply_to_image(img, "kodak_trix_400", format=160 * 12 / 1000, seed=2, grain_density=gd)
        Y = (r.encoded[8:-8, 108:-8] * 255) @ np.array([0.2126, 0.7152, 0.0722])
        out[gd] = float(np.mean(Y < 0.5 * Y.mean()))                       # 暗于一半的像素 (胡椒点)
    assert out["film"] < 0.004 and out["film_print"] > 2.5 * out["film"]


def test_wratten_changes_bw_grain_density():
    """红滤镜 (Wratten 25): 蓝色区域的底片变薄 (颗粒随之), 红色区域变厚; 中性灰基本不变 (按中性灰补偿)。"""
    img = np.zeros((64, 192, 3)); img[:, :64] = (0.07, 0.10, 0.40); img[:, 64:128] = (0.45, 0.08, 0.06); img[:, 128:] = 0.18
    a = sg.apply_to_image(img, "kodak_trix_400", seed=1, keep_render=True).render.mean.reshape(64, 192)
    b = sg.apply_to_image(img, "kodak_trix_400", seed=1, filter="25", keep_render=True).render.mean.reshape(64, 192)
    assert b[:, :64].mean() < a[:, :64].mean() - 0.05
    assert b[:, 64:128].mean() > a[:, 64:128].mean() + 0.05
    assert abs(b[:, 128:].mean() - a[:, 128:].mean()) < 0.01


def test_neutral_grey_matches_t55c():
    """18% 中性灰: 该片的曝光密度 = 由照片码值反推的密度 (T55c), 颗粒强度相同 (不同的 H 给不同的随机实现, 比较统计量)。"""
    g = np.full((256, 256, 3), 0.18)
    a = sg.apply_to_image(g, "kodak_trix_400", format=256 * 12 / 1000, seed=3, grain_density="photo").linear[..., 1]
    b = sg.apply_to_image(g, "kodak_trix_400", format=256 * 12 / 1000, seed=3).linear[..., 1]
    assert np.log(b / 0.18).std() == pytest.approx(np.log(a / 0.18).std(), rel=0.03)
    assert b.mean() == pytest.approx(a.mean(), rel=0.01)


# ------------------------------------------------------------------ T55e: 线阵 CCD 扫描链 --
def test_scan_grid_geometry():
    from silvergrain.image import get_scanner, scan_grid
    sc = get_scanner("noritsu_rpl")
    g = scan_grid((2796, 2048), 20.0, "645", sc)                   # RPL 的 645 文件: 原生 4824 × 3533 缩小 1.7253 倍
    assert g["native_pitch_um"] == pytest.approx(56000 / 4824)
    assert g["s"] == pytest.approx(1.7253, rel=0.01) and g["ccd_axis"] == 0 and g["gauge"] == "120"
    g = scan_grid((1000, 1500), 8.0, "35mm", sc)                    # 135: 原生 24 mm / 4492; s = 输出间距 / 原生间距
    assert g["native_pitch_um"] == pytest.approx(24000 / 4492) and g["s"] == pytest.approx(8.0 / (24000 / 4492), rel=0.01)
    g = scan_grid((4000, 6000), 6.0, "35mm", sc)                    # 横幅整幅 35 mm: CCD 横跨 24 mm 的短边 (竖直);
    assert g["ccd_axis"] == 0                                       # 原生整幅 3000 万像素 > 上限 2600 万: 渲染间距略大
    assert g["shape_native"][0] * g["shape_native"][1] <= 26e6 * 1.001 and 1.0 < g["s"] < 6.0 / (24000 / 4492)
    g = scan_grid((64, 64), 562.5, "35mm", sc)                      # 很粗的输出: 原生网格最多细 4 倍
    assert g["shape_native"] == (256, 256)
    assert scan_grid((64, 64), 20.0, "35mm", get_scanner("frontier_epfl")) is None


def test_resample_triangle_fingerprint():
    """缩小 1.7253 倍的三角核: 每列方差以 1 − 0.7253 = 0.2747 周/像素调制 (真实 RPL 扫描的指纹, 深度约 0.04); 平均不变。"""
    from silvergrain.image import resample2
    rng = np.random.default_rng(0)
    a = rng.standard_normal((1400, 1400))
    o = resample2(a, (int(1400 / 1.7253), int(1400 / 1.7253)))
    v = (o ** 2).mean(0); v = v / v.mean() - 1
    x = np.arange(len(v))
    depth = max(2 * abs(np.sum(v * np.exp(-2j * np.pi * f * x))) / len(x) for f in np.linspace(0.27, 0.28, 41))
    assert 0.02 < depth < 0.07
    assert abs(resample2(np.full((100, 100), 3.0), (58, 58)).mean() - 3.0) < 1e-12


def test_noritsu_chain_crisp_and_anisotropic():
    """均匀灰经 Noritsu 链: 像素级颗粒是脆的 (CCD 方向邻点相关为负, 来自 3 抽头锐化; T55c 的网格高斯给的是 +0.3 左右),
    输送方向的锐化较弱 (邻点相关高于 CCD 方向) —— 与真实 RPL 扫描同号 (真实 Tri-X: y −0.06…−0.14, x −0.02…+0.18)。"""
    g = np.full((256, 256, 3), 0.18)
    o = sg.apply_to_image(g, "kodak_trix_400", "xtol", format=256 * 20 / 1000, film_gauge="120", mode="full", seed=3,
                          method="closed_form").encoded[..., 1] * 255
    r = o[8:-8, 8:-8] - o[8:-8, 8:-8].mean()
    v = r.var()
    rho_y = np.mean(r[1:] * r[:-1]) / v; rho_x = np.mean(r[:, 1:] * r[:, :-1]) / v
    assert rho_y < -0.05 and rho_x > rho_y + 0.05


# ------------------------------------------------------------------ T55i: Noritsu 的色度平滑 --
def test_noritsu_chroma_smoothing_keeps_luma():
    """T55i: RPL 彩色扫描的颗粒几乎无色 (σ_R/σ_Y 1.01–1.09, 48 µm 通道相关 0.80–0.94)。noritsu_rpl 在编码后的 BT.601 Cb / Cr 上做
    高斯平滑 (σ 1.75 输出像素): 亮度逐点不变 (所有亮度读数不受影响), 每通道颗粒向亮度靠拢、通道相关升高。"""
    import dataclasses
    import silvergrain as sg
    from silvergrain.image import get_scanner
    sc = get_scanner("noritsu_rpl")
    assert sc.chroma_sigma_px == pytest.approx(1.75) and sc.chroma_threshold == 0.0
    sc0 = dataclasses.replace(sc, chroma_sigma_px=0.0)
    g = np.full((192, 192, 3), 0.18)
    for mode in ("grain", "full"):
        a = sg.apply_to_image(g, "kodak_portra_400", format=192 * 0.02, film_gauge="120", mode=mode, seed=3, scanner=sc).encoded * 255
        b = sg.apply_to_image(g, "kodak_portra_400", format=192 * 0.02, film_gauge="120", mode=mode, seed=3, scanner=sc0).encoded * 255
        Y = np.array([0.299, 0.587, 0.114])
        assert np.abs(a @ Y - b @ Y).max() < 1e-9
        ra = (a - a.mean((0, 1)))[8:-8, 8:-8].reshape(-1, 3); rb = (b - b.mean((0, 1)))[8:-8, 8:-8].reshape(-1, 3)
        sY = (ra @ Y).std()
        assert ra[:, 0].std() / sY < 1.1 < rb[:, 0].std() / sY
        assert np.corrcoef(ra[:, 0], ra[:, 1])[0, 1] > 0.8 > np.corrcoef(rb[:, 0], rb[:, 1])[0, 1]


def test_colour_auto_timing_keeps_scene_colour():
    """T55j: 彩色 full 模式的自动定光只校正曝光、保持中性平衡 (RPL: 整帧平均颜色保留, 中性墙保持中性, 灰世界分数 a ≈ 0)。
    蓝色占多数的画面: "auto" 保留蓝 (B > R), 中性块保持中性; "greyworld" 把整帧平均拉成中灰, 中性块带上补色 (偏暖)。"""
    img = np.zeros((64, 192, 3)); img[:, :144] = (0.08, 0.14, 0.40); img[:, 144:] = 0.18
    out = {}
    for tm in ("auto", "greyworld"):
        e = sg.apply_to_image(img, "kodak_portra_400", mode="full", timing=tm, seed=1, scanner=None).encoded * 255
        out[tm] = (e[:, :144].reshape(-1, 3).mean(0), e[8:-8, 152:-8].reshape(-1, 3).mean(0))
    blue, grey = out["auto"]
    assert blue[2] > blue[0] + 40 and abs(grey[0] - grey[2]) < 12
    blue_g, grey_g = out["greyworld"]
    assert grey_g[0] - grey_g[2] > abs(grey[0] - grey[2]) + 15


def test_k2_35mm_routes_to_closed_form():
    """T55j: 闭式解阈值按等效像素 px/k = 2.85 µm; 35 mm 原生网格 (5.8 µm) 上的 k = 2 (2.9 µm) 走闭式解。"""
    from silvergrain.render import choose_method
    em = sg.derive("kodak_trix_400", "d76", 2.0)
    assert choose_method(em, (4000, 6000), 5.8) == "closed_form"
    assert choose_method(em, (4000, 6000), 5.34) == "explicit"
    assert choose_method(sg.derive("kodak_trix_400", "d76", 1.0), (4000, 6000), 2.9) == "closed_form"


# ------------------------------------------------------------------ T55k: 并行与内存 (结果逐位不变) --
def test_workers_bit_identical_all_paths():
    """closed_form (分条多线程)、显式银粒 (多进程)、染料云 (分带多线程), grain 与 full: workers 1 / 3 / "auto" 逐位相同。"""
    img = np.zeros((96, 160, 3)); img[:, :60] = (0.45, 0.08, 0.06); img[:, 60:110] = (0.07, 0.10, 0.40); img[:, 110:] = 0.18
    cases = [dict(film="kodak_trix_400", developer="d76", format=160 * 6 / 1000),
             dict(film="kodak_trix_400", developer="rodinal", format=160 * 6 / 1000, mode="full"),
             dict(film="kodak_trix_400", developer="d76", format=160 * 2 / 1000, method="explicit"),
             dict(film="kodak_portra_400", format=160 * 6 / 1000),
             dict(film="kodak_portra_400", format=160 * 6 / 1000, mode="full")]
    for kw in cases:
        a = sg.apply_to_image(img, seed=4, workers=1, **kw).linear
        for wk in (3, "auto"):
            assert np.array_equal(a, sg.apply_to_image(img, seed=4, workers=wk, **kw).linear), (kw, wk)


def test_closed_form_strips_equal_whole_frame():
    """T55k 的分条 closed_form 与 T55j 的整幅一次计算逐位相同 (含 Rodinal 的成团协方差、k = 2)。"""
    import sys
    R = sys.modules["silvergrain.render"]
    rng = np.random.default_rng(3)
    H = 10.0 / 400 * 2.0 ** rng.uniform(-4, 3, (300, 230))
    for dev, k in (("d76", 1.0), ("rodinal", 1.0), ("d76", 2.0)):
        sp = sg.derive("kodak_trix_400", dev, k).spec
        a = R._render_silver_gaussian_whole(sp, H, 5.8, 7)
        assert np.array_equal(a, R.render_silver_gaussian(sp, H, 5.8, 7))
        assert np.array_equal(a, R.render_silver_gaussian(sp, H, 5.8, 7, workers=3))


def _clip_scene(n=96):
    """左上: HDR 白 (线性 4.0, 照片截到 1); 中上: 正好 1.0 (8 位 255); 右上: 0.5; 下半: 中灰与纯黑条。"""
    img = np.full((2 * n, 3 * n, 3), 0.18)
    img[:n, :n] = 4.0
    img[:n, n:2 * n] = 1.0
    img[:n, 2 * n:] = 0.5
    img[n + 30:n + 50, :] = 0.0
    return img


def _with_anchor(anchor, *a, **k):
    from silvergrain import image as I
    old = I.CLIP_ANCHOR
    I.CLIP_ANCHOR = anchor
    try:
        return sg.apply_to_image(*a, **k)
    finally:
        I.CLIP_ANCHOR = old


@pytest.mark.parametrize("film", ["kodak_trix_400", "kodak_portra_400"])
def test_clipped_white_uses_film_print_position(film):
    """T55m: 照片码值 255 只说明 "至少这么亮"。该片自己把它印到纸白以外 (HDR 区) 时, 用该片的印片位置: 暗的颗粒点大幅减少;
    未截断的像素不变 (无扫描仪时逐位相同; 有扫描仪时只在冲印店软件的作用半径之内变)。"""
    from scipy.ndimage import maximum_filter
    from silvergrain.image import _software_radius, get_scanner
    img = _clip_scene()
    n = 96
    if film == "kodak_trix_400":                  # T55n: 实测肩部下纸白本来就没有暗点 (规则几乎不动); 规则的机制在 T55b 的直线外推下检验
        o = _with_anchor("off", img, film, format=3 * n * 6.0 / 1000, seed=5)
        assert np.mean(o.encoded[4:n - 4, 4:n - 4] * 255 < 240) < 0.001
    kw = dict(format=3 * n * 6.0 / 1000, seed=5, lab="rpl_noritsu_t55b")
    a = _with_anchor("off", img, film, **kw)
    b = _with_anchor("photo", img, film, **kw)
    ea, eb = a.encoded * 255, b.encoded * 255
    hdr = (slice(4, n - 4), slice(4, n - 4))
    va, vb = ea[hdr], eb[hdr]
    assert np.mean(va < 240) > 0.01 and np.mean(vb < 240) < 0.2 * np.mean(va < 240)
    assert b.info["clipped"][0]["changed_hi"] > 0 and b.info["clipped"][0]["changed_lo"] == 0
    clipped = (np.clip(img, 0, 1) >= 1.0).all(-1) if film == "kodak_trix_400" else (np.clip(img, 0, 1) >= 1.0).any(-1)
    diff = (a.linear != b.linear).any(-1)
    R = _software_radius(get_scanner("noritsu_rpl"), mono=film == "kodak_trix_400")
    near = maximum_filter(clipped.astype(np.uint8), size=2 * R + 1).astype(bool)
    assert not (diff & ~near).any()
    a0 = _with_anchor("off", img, film, scanner=None, **kw)
    b0 = _with_anchor("photo", img, film, scanner=None, **kw)
    d0 = (a0.linear != b0.linear).any(-1)
    assert d0.any() and not (d0 & ~clipped).any()


def test_clipped_black_and_partial_clips_unchanged():
    """T55m: 码值 0 的像素输出本来就是 0 (照片 × 因子, 且 T(u ≤ T⁻¹(0)) = 0 时因子为 1), 规则在黑端不改变任何值。
    黑白按亮度判断: 只有一个通道截断 (亮度 < 1) 的像素, u_p = T⁻¹(亮度码值) 是唯一的, 不改。"""
    img = np.full((96, 192, 3), 0.18)
    img[:, :64] = 0.0
    img[:, 64:128] = (3.0, 0.6, 0.4)                         # R 截断, 亮度 < 1
    kw = dict(format=192 * 6.0 / 1000, seed=4)
    a = _with_anchor("off", img, "kodak_trix_400", **kw)
    b = _with_anchor("photo", img, "kodak_trix_400", **kw)
    assert np.array_equal(a.linear, b.linear)
    assert b.info["clipped"][0]["n_hi"] == 0 and b.info["clipped"][0]["changed_lo"] == 0
    c = _with_anchor("off", img, "kodak_portra_400", **kw)
    d = _with_anchor("photo", img, "kodak_portra_400", **kw)
    assert d.linear[:, 2:62].max() < 1e-3                     # 纯黑仍是黑 (只有色度平滑带进来的微量)
    assert [x["changed_lo"] for x in d.info["clipped"]] == [0, 0, 0]
    assert np.array_equal(c.linear[:, :40], d.linear[:, :40])


def test_grain_mode_clip_rule_independent_of_timing():
    """T55m: 截断像素的锚是照片的中灰 (不是冲印店定光), grain 模式的输出与 timing 无关 (逐位); 负责人原话的 "lab" 锚则随定光变。"""
    img = _clip_scene(64)
    kw = dict(format=192 * 6.0 / 1000, seed=6)
    a = sg.apply_to_image(img, "kodak_trix_400", timing="auto", **kw)
    b = sg.apply_to_image(img, "kodak_trix_400", timing="fixed", **kw)
    assert np.array_equal(a.linear, b.linear)
    c = _with_anchor("lab", img, "kodak_trix_400", timing="auto", lab="rpl_noritsu_t55b", **kw)     # T55n: 肩部下 lab 锚也不动, 用 T55b 曲线
    d = _with_anchor("lab", img, "kodak_trix_400", timing="fixed", lab="rpl_noritsu_t55b", **kw)
    assert not np.array_equal(c.linear, d.linear)


def test_lab_tone_bw_shoulder_t55n():
    """T55n: 黑白冲印店影调在码值 216 以上是实测的肩部 (斜率降到约 26 码值 / D), 不是直线冲到 255; 216 及以下与 T55b 逐位相同。"""
    from silvergrain import database as db
    from silvergrain.labtone import tone
    d = db.load_json("lab_tone.json")
    new, old = d["rpl_noritsu"]["bw"]["curve"], d["rpl_noritsu_t55b"]["bw"]["curve"]
    n = len(old["code"])
    assert old["code"][-1] == 216.0 and all(new[k][:n] == old[k] for k in old)
    assert new["code"][-1] == 248.0 and new["shoulder"]["from_code"] == 216.0
    s = np.asarray(new["slope_median"][n - 1:])
    assert np.all(np.diff(s) < 0) and s[0] > 120 and s[-1] < 35
    for ch in "RGB":                                                        # 彩色不变
        assert d["rpl_noritsu"]["colour"][ch]["curve"] == d["rpl_noritsu_t55b"]["colour"][ch]["curve"]
    (T,), (T0,) = tone("rpl_noritsu", "bw"), tone("rpl_noritsu_t55b", "bw")
    assert T.u[-1] > 1.0 and T0.u[-1] == pytest.approx(0.7075, abs=1e-3)
    for u in (0.5, 0.6, 0.7):
        assert T.code_of(u) < T0.code_of(u)
    assert float(T.slope(0.0)) == pytest.approx(float(T0.slope(0.0)))


def test_shoulder_measurement_is_numbers_only():
    import gzip
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "tools" / "eval" / "t55n" / "shoulder_real.json.gz"
    if not p.exists():
        pytest.skip("filmlab tools/eval 不在")
    d = json.load(gzip.open(p, "rt", encoding="utf-8"))
    assert d["zip"].startswith("https://") and set(d) >= {"bw_slope", "grain", "whole_frame"}
    pooled = [b for b in d["bw_slope"]["pooled"] if b["lo"] >= 216 and b["slope_median"]]
    assert len(pooled) == 6 and all(a["slope_median"] > b["slope_median"] for a, b in zip(pooled, pooled[1:]))
    tx = {b["lo"]: b for b in d["grain"]["6_KODAK400TX/Y"]}
    assert tx[210]["s_px"] > 3 * tx[245]["s_px"]                    # 真实 Tri-X: 近纸白的颗粒随肩部收小
    assert all(b.get("n", 0) == 0 for k, v in d["grain"].items() for b in v if b["lo"] == 250 and k.endswith("/Y"))


def test_grain_mode_near_white_no_dark_specks_t55n():
    """T55n: 均匀照片码值 250 (Tri-X grain), 低于 240 的像素: 肩部 ≈ 0 (真实 RPL 平均码值 245–250 的块 1.4%); T55b 的直线外推 > 1%。"""
    from silvergrain.image import srgb_encode
    v = ((250 / 255 + 0.055) / 1.055) ** 2.4
    g = np.full((192, 192, 3), v)
    frac = {}
    for lab in ("rpl_noritsu", "rpl_noritsu_t55b"):
        r = sg.apply_to_image(g, "kodak_trix_400", "xtol", format=192 * 20 / 1000, mode="grain", scanner="noritsu_rpl", seed=1,
                              timing="fixed", lab=lab, film_gauge="120")
        frac[lab] = float(np.mean(255 * srgb_encode(r.linear[..., 0]) < 240))
    assert frac["rpl_noritsu"] < 0.002 and frac["rpl_noritsu_t55b"] > 0.01
