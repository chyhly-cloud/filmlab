"""T55l: 真实照片文件 —— EXIF 方向、ICC 色彩配置 (Display P3 / Adobe RGB / ProPhoto)、HEIC、位深、透明度、元数据。
全部用合成的小图 (不需要第三方文件)。"""
import io
import sys
import types

import numpy as np
import pytest

import silvergrain as sg
from silvergrain import photo as P
from silvergrain.image import srgb_decode, srgb_encode

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageCms, ImageOps  # noqa: E402

M_P3 = np.linalg.inv(P.to_working(P.colorants("display_p3")))     # 工作空间 (线性 sRGB) → 线性 P3


def _scene(h=48, w=64, seed=0):
    """线性 sRGB 的小场景: 平滑渐变 + 几块中间调色块 (全在 sRGB 色域内, 最亮通道 ≤ 0.55)。"""
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    a = np.stack([0.05 + 0.4 * x, 0.08 + 0.3 * y, 0.25 - 0.15 * x * y], -1)
    a[8:20, 8:24] = (0.45, 0.20, 0.08)
    a[28:40, 36:56] = (0.10, 0.30, 0.42)
    return np.clip(a, 0.0, 0.55)


def _u8(v):
    return np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)


def _u16(v):
    return np.round(np.clip(v, 0, 1) * 65535).astype(np.uint16)


def _exif(o=1):
    e = Image.Exif()
    e[0x0112] = o
    e[0x010F] = "SynthCam"
    e[0x0110] = "T55l"
    e[0x8769] = {0x829A: 0.004, 0x8827: 400, 0xA001: 1}
    return e


# ----------------------------------------------------------------- ICC --
@pytest.mark.parametrize("space", ["srgb", "display_p3", "adobe_rgb", "prophoto", "rec2020"])
def test_icc_roundtrip_and_classify(space):
    p = P.parse_icc(P.make_icc(space))
    assert P.classify(p) == space
    assert np.abs(p["matrix"] - P.colorants(space)).max() < 2e-5


def test_lcms_srgb_profile_takes_old_path():
    lcms = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    assert P.classify(P.parse_icc(lcms)) == "srgb"


@pytest.mark.parametrize("space", ["display_p3", "adobe_rgb", "prophoto"])
def test_matrix_conversion_matches_littlecms(space):
    """自己解析的矩阵 / TRC 换算与 littlecms (Pillow ImageCms, 8 位) 一致: 色域内 ≤ 1 个码值。"""
    a = np.random.default_rng(1).integers(0, 256, (32, 32, 3)).astype(np.uint8)
    icc = P.make_icc(space)
    ref = ImageCms.profileToProfile(Image.fromarray(a), ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"),
                                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB")
    p = P.parse_icc(icc)
    lin = np.stack([P.trc_decode(p["trc"][c], a[..., c] / 255.0) for c in range(3)], -1) @ P.to_working(p["matrix"]).T
    ok = (lin.min(-1) > 0.003) & (lin.max(-1) < 0.997)
    assert ok.sum() > 200
    assert np.abs(np.asarray(ref, float) - srgb_encode(np.clip(lin, 0, 1)) * 255)[ok].max() <= 1.0


# ------------------------------------------------------------ 方向 --
@pytest.mark.parametrize("o", range(1, 9))
def test_exif_orientation_applied(tmp_path, o):
    a = _u8(srgb_encode(_scene(6, 9)))
    f = tmp_path / f"o{o}.png"
    Image.fromarray(a).save(f, exif=_exif(o).tobytes())
    want = np.asarray(ImageOps.exif_transpose(Image.open(f)))
    lin, meta = sg.load_image(str(f))
    assert meta["orientation"] == o
    assert np.array_equal(lin, srgb_decode(want.astype(np.float64) / 255.0))


def test_rotated_jpeg_output_upright_with_orientation_1(tmp_path):
    a = _u8(srgb_encode(_scene()))
    f = tmp_path / "rot.jpg"
    Image.fromarray(np.ascontiguousarray(np.rot90(a, 1))).save(f, quality=95, exif=_exif(6).tobytes())   # 存成逆时针 90°, 6 = 顺时针转正
    r = sg.apply_to_image(str(f), "kodak_trix_400", format=2.0, seed=1)
    assert r.linear.shape[:2] == a.shape[:2]
    out = tmp_path / "out.jpg"
    r.save(out)
    im = Image.open(out)
    assert im.size == (a.shape[1], a.shape[0]) and im.getexif().get(0x0112) == 1


# ------------------------------------------- sRGB 文件: 原路径逐位相同 --
@pytest.mark.parametrize("icc", [None, "lcms"])
def test_srgb_file_bit_identical_to_old_path(tmp_path, icc):
    a = _u8(srgb_encode(_scene()))
    f = tmp_path / "s.png"
    kw = {} if icc is None else dict(icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    Image.fromarray(a).save(f, **kw)
    lin, meta = sg.load_image(str(f))
    assert meta["space"] == "srgb" and np.array_equal(lin, srgb_decode(a.astype(np.float64) / 255.0))
    r1 = sg.apply_to_image(str(f), "kodak_portra_400", format=2.0, seed=2)
    r2 = sg.apply_to_image(srgb_decode(a.astype(np.float64) / 255.0), "kodak_portra_400", format=2.0, seed=2)
    assert np.array_equal(r1.linear, r2.linear)


# ------------------------------------------------------- 广色域 --
def _p3_file(path, lin, bits=16, orientation=None):
    v = srgb_encode(np.clip(lin @ M_P3.T, 0, 1))
    if bits == 16:
        P._write_png16(path, _u16(v), P.make_icc("display_p3"), _exif(orientation) if orientation else None, None)
    else:
        Image.fromarray(_u8(v)).save(path, icc_profile=P.make_icc("display_p3"))


def test_p3_decode_equals_srgb_converted(tmp_path):
    lin = _scene()
    _p3_file(tmp_path / "p3.png", lin)
    P._write_png16(tmp_path / "s.png", _u16(srgb_encode(lin)), None, None, None)
    a, ma = sg.load_image(str(tmp_path / "p3.png"))
    b, mb = sg.load_image(str(tmp_path / "s.png"))
    assert ma["space"] == "display_p3" and mb["space"] == "srgb"
    assert np.abs(a - b).max() < 1e-4                           # 两种 16 位量化之差


@pytest.mark.parametrize("film,mode", [("kodak_trix_400", "grain"), ("kodak_portra_400", "grain"), ("kodak_portra_400", "full")])
def test_p3_grain_same_as_srgb_converted_input(tmp_path, film, mode):
    """P3 照片与它换到 sRGB (工作空间) 的同一张照片: 色域内的颜色上颗粒逐像素相同 (只差浮点舍入) —— 色彩空间只影响映射。"""
    _p3_file(tmp_path / "p3.png", _scene())
    lin, _ = sg.load_image(str(tmp_path / "p3.png"))              # = 换到 sRGB 的同一张照片 (线性)
    a = sg.apply_to_image(str(tmp_path / "p3.png"), film, format=2.0, seed=4, mode=mode)
    b = sg.apply_to_image(lin, film, format=2.0, seed=4, mode=mode)
    assert np.abs(a.linear - b.linear).max() < 1e-9
    assert a.info["input"]["space"] == "display_p3"


def test_p3_bw_closed_form_same_as_srgb_file(tmp_path):
    """黑白 (闭式颗粒场): P3 文件与 sRGB 文件 (各自 16 位量化) 的输出逐像素只差量化。"""
    lin = _scene()
    _p3_file(tmp_path / "p3.png", lin)
    P._write_png16(tmp_path / "s.png", _u16(srgb_encode(lin)), None, None, None)
    a = sg.apply_to_image(str(tmp_path / "p3.png"), "kodak_trix_400", format=2.0, seed=4)
    b = sg.apply_to_image(str(tmp_path / "s.png"), "kodak_trix_400", format=2.0, seed=4)
    assert np.abs(a.linear - b.linear).max() < 2e-3
    assert np.abs(a.linear - b.linear).mean() < 5e-5


def test_p3_out_of_gamut_colour_kept_and_written_back(tmp_path):
    """sRGB 之外的 P3 红: grain 模式的输出写回 P3 (嵌入同一 ICC), 平均颜色 = 输入 (不被截到 sRGB 边界)。"""
    p3 = np.zeros((48, 64, 3))
    p3[:] = (0.50, 0.01, 0.0)                                     # P3 线性的饱和红; 在 sRGB 里 G、B 为负
    p3[:, 32:] = (0.20, 0.30, 0.25)
    lin = p3 @ np.linalg.inv(M_P3).T
    assert lin[0, 0, 1] < -0.009 and lin[0, 0, 2] < -0.009
    f = tmp_path / "p3.png"
    P._write_png16(f, _u16(srgb_encode(p3)), P.make_icc("display_p3"), None, None)
    r = sg.apply_to_image(str(f), "kodak_portra_400", format=2.0, seed=4)
    out = tmp_path / "o.png"
    r.save(out, bits=16)
    ph = P.read_photo(out)
    assert ph.space == "display_p3" and ph.icc == P.make_icc("display_p3")
    got = (ph.linear @ M_P3.T)[:, :32].reshape(-1, 3).mean(0)
    old = (np.clip(lin, 0, 1) @ M_P3.T)[0, 0]                     # 截到 sRGB 的同一颜色 (旧做法), 作对照
    assert abs(got[0] - 0.50) < 0.03 and np.abs(got[1:] - p3[0, 0, 1:]).max() < 0.003
    assert np.abs(old[1:] - p3[0, 0, 1:]).max() > 0.009


def test_full_mode_writes_srgb_with_profile(tmp_path):
    _p3_file(tmp_path / "p3.png", _scene())
    r = sg.apply_to_image(str(tmp_path / "p3.png"), "kodak_portra_400", format=2.0, seed=4, mode="full")
    r.save(tmp_path / "o.png")
    ph = P.read_photo(tmp_path / "o.png")
    assert ph.space == "srgb" and ph.icc is not None and P.classify(P.parse_icc(ph.icc)) == "srgb"


def test_adobe_rgb_from_exif_interop(tmp_path):
    lin = _scene()
    Ma = np.linalg.inv(P.to_working(P.colorants("adobe_rgb")))
    v = P.trc_encode(P.SPACES["adobe_rgb"]["trc"], np.clip(lin @ Ma.T, 0, 1))
    e = _exif(1)
    e[0x8769] = {0xA001: 0xFFFF, 0xA005: {0x0001: "R03"}}
    Image.fromarray(_u8(v)).save(tmp_path / "a.jpg", quality=98, subsampling=0, exif=e.tobytes())
    got, meta = sg.load_image(str(tmp_path / "a.jpg"))
    assert meta["space"] == "adobe_rgb"
    assert np.abs(got - lin).max() < 0.02


def test_prophoto_16bit_tiff(tmp_path):
    import tifffile
    lin = _scene()
    Mp = np.linalg.inv(P.to_working(P.colorants("prophoto")))
    v = P.trc_encode(P.SPACES["prophoto"]["trc"], np.clip(lin @ Mp.T, 0, 1))
    icc = P.make_icc("prophoto")
    tifffile.imwrite(tmp_path / "p.tif", _u16(v), photometric="rgb", extratags=[(34675, 7, len(icc), icc, True)])
    got, meta = sg.load_image(str(tmp_path / "p.tif"))
    assert meta["space"] == "prophoto" and meta["bits"] == 16
    assert np.abs(got - lin).max() < 1e-4


# ------------------------------------------------------------- 位深 --
def test_dark_16bit_not_misread_as_8bit(tmp_path):
    a = (np.arange(48 * 64).reshape(48, 64) % 200).astype(np.uint16)          # 最大值 < 256 的暗 16 位图
    Image.fromarray(a).save(tmp_path / "g.png")
    lin, meta = sg.load_image(str(tmp_path / "g.png"))
    assert meta["bits"] == 16 and np.array_equal(lin, srgb_decode(a / 65535.0))
    lin2, _ = sg.load_image(a)                                                 # uint16 数组同样按类型
    assert np.array_equal(lin2, lin)
    rgb = np.dstack([a, a, a])
    P._write_png16(tmp_path / "c.png", rgb, None, None, None)
    lin3, m3 = sg.load_image(str(tmp_path / "c.png"))
    assert m3["bits"] == 16 and np.array_equal(lin3, srgb_decode(rgb / 65535.0))


def test_16bit_png_roundtrip_full_precision(tmp_path):
    pytest.importorskip("imagecodecs")
    a = np.random.default_rng(2).integers(0, 65536, (20, 30, 3)).astype(np.uint16)
    P._write_png16(tmp_path / "a.png", a, None, None, None)
    lin, _ = sg.load_image(str(tmp_path / "a.png"))
    assert np.array_equal(lin, srgb_decode(a / 65535.0))
    sg.save_image(tmp_path / "b.png", lin, bits=16)
    lin2, _ = sg.load_image(str(tmp_path / "b.png"))
    assert np.array_equal(lin2, lin)


# ------------------------------------------------- 透明度、灰度、调色板 --
@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_alpha_preserved(tmp_path, mode):
    v = _u8(srgb_encode(_scene()))
    alpha = np.tile(np.linspace(0, 255, 64).astype(np.uint8), (48, 1))
    a = np.dstack([v, alpha]) if mode == "RGBA" else np.dstack([v[..., 1], alpha])
    Image.fromarray(a, mode).save(tmp_path / "a.png")
    r = sg.apply_to_image(str(tmp_path / "a.png"), "kodak_trix_400", format=2.0, seed=1)
    for ext in (".png", ".tif"):
        r.save(tmp_path / f"o{ext}")
        im = Image.open(tmp_path / f"o{ext}")
        assert im.mode == mode
        assert np.array_equal(np.asarray(im)[..., -1], alpha)
    r.save(tmp_path / "o.jpg")                                   # JPEG 没有透明度: 只写颜色
    assert Image.open(tmp_path / "o.jpg").mode in ("RGB", "L")


def test_palette_and_cmyk(tmp_path):
    v = _u8(srgb_encode(_scene()))
    Image.fromarray(v).quantize(32).save(tmp_path / "p.png")
    lin, meta = sg.load_image(str(tmp_path / "p.png"))
    assert lin.shape == (48, 64, 3)
    want = np.asarray(Image.open(tmp_path / "p.png").convert("RGB"))
    assert np.array_equal(lin, srgb_decode(want / 255.0))
    Image.fromarray(v).convert("CMYK").save(tmp_path / "c.jpg")
    with pytest.raises(ValueError, match="CMYK"):
        sg.load_image(str(tmp_path / "c.jpg"))


# ------------------------------------------------------------ 元数据 --
@pytest.mark.parametrize("ext,bits", [(".jpg", 8), (".png", 8), (".png", 16), (".tif", 8), (".tif", 16)])
def test_metadata_preserved(tmp_path, ext, bits):
    _p3_file(tmp_path / "in.png", _scene(), bits=16, orientation=6)
    r = sg.apply_to_image(str(tmp_path / "in.png"), "kodak_trix_400", "rodinal", format=2.0, seed=1)
    out = tmp_path / f"o{ext}"
    r.save(out, bits=bits)
    ph = P.read_photo(out)
    assert ph.space == "display_p3" and ph.icc == P.make_icc("display_p3")
    assert ph.orientation == 1 and ph.bits == bits
    e = ph.exif
    assert e.get(0x010F) == "SynthCam" and e.get(0x0110) == "T55l"
    assert "kodak_trix_400" in str(e.get(0x010E)) and "rodinal" in str(e.get(0x010E)) and str(e.get(0x0131)).startswith("silvergrain")
    ex = e.get_ifd(0x8769)
    assert ex.get(0x8827) == 400 and abs(float(ex.get(0x829A)) - 0.004) < 1e-6 and ex.get(0xA001) == 0xFFFF
    assert ph.linear.shape[:2] == (64, 48)                       # 转正后 (原图 48 × 64 存成方向 6)


# --------------------------------------------------------------- HEIC --
def test_heic_p3(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    heif.register_heif_opener()
    lin = _scene()
    Image.fromarray(_u8(srgb_encode(np.clip(lin @ M_P3.T, 0, 1)))).save(tmp_path / "a.heic", quality=100,
                                                                         icc_profile=P.make_icc("display_p3"))
    got, meta = sg.load_image(str(tmp_path / "a.heic"))
    assert meta["space"] == "display_p3" and got.shape == lin.shape
    assert np.abs(got - lin).mean() < 0.01


def test_heic_missing_dependency_message(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    (tmp_path / "a.heic").write_bytes(b"0")
    with pytest.raises(ImportError, match="pillow-heif"):
        P.read_photo(tmp_path / "a.heic")


# ---------------------------------------------------------------- RAW --
def test_raw_prophoto_to_working(monkeypatch, tmp_path):
    """RAW: LibRaw 线性 ProPhoto (16 位) → 工作空间 (LibRaw 自己的 sRGB→ProPhoto 矩阵之逆; 不截 sRGB 色域)。"""
    img16 = (np.random.default_rng(0).random((10, 12, 3)) * 30000).astype(np.uint16)

    class Raw:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def postprocess(self, **kw):
            assert kw["output_color"] == "prophoto"
            return img16

    fake = types.SimpleNamespace(imread=lambda p: Raw(), ColorSpace=types.SimpleNamespace(sRGB="srgb", ProPhoto="prophoto"),
                                 HighlightMode=types.SimpleNamespace(Blend=2))
    monkeypatch.setitem(sys.modules, "rawpy", fake)
    (tmp_path / "x.dng").write_bytes(b"0")
    ph = P.read_photo(tmp_path / "x.dng", raw_p99=0)
    assert ph.space == "raw" and ph.wide
    assert np.allclose(ph.linear @ P.LIBRAW_SRGB_TO_PROPHOTO.T, img16 / 65535.0)
