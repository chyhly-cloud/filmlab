"""T57 统一入口: 任意照片 → 整卷胶片的完整链 (filmlab/develop.py), 命令行, 块边界。"""
import numpy as np
import pytest
from PIL import Image

from filmlab import generation, rawio
from filmlab.develop import DAYLIGHT_CD_M2, develop, gray_luminance, srgb_decode, undevelop
from filmlab.engine import Engine, Params


def _jpeg(tmp_path, code=118, exif=None, name="a.jpg"):
    a = np.full((64, 96, 3), code, np.uint8)
    e = Image.Exif()
    if exif:
        t, n, s = exif
        ifd = e.get_ifd(0x8769)
        ifd[0x829A], ifd[0x829D], ifd[0x8827] = t, n, s
    p = tmp_path / name
    Image.fromarray(a).save(p, quality=100, exif=e)
    return p


def _codes(r):
    v = np.clip(np.median(r.linear.reshape(-1, 3), 0), 0, 1)
    return 255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def test_undevelop_keeps_gray_and_order():
    x = np.linspace(0, 1, 500)
    y = undevelop(x)
    assert y[0] == 0 and (np.diff(y) > 0).all()
    assert undevelop(srgb_decode(118 / 255)) == pytest.approx(0.18, abs=0.002)
    assert undevelop(0.02) > 0.02 * 1.3 and undevelop(1.0) > 1.1            # 暗部被相机压低, 亮部被压缩


@pytest.mark.parametrize("film", ["kodak_portra_400", "cinestill_800t", "fujifilm_velvia_100", "kodak_trix_400"])
def test_white_balanced_gray_prints_near_middle(tmp_path, film):
    """白平衡过的灰卡 → 接近中灰、接近中性 (灯光片也是: 假定现场光与胶片相配)。"""
    c = _codes(develop(_jpeg(tmp_path), film, grain=0.0))
    assert 95 < c[1] < 135
    assert np.ptp(c) < 30


def test_daylight_from_exif(tmp_path):
    sun, room = (1 / 250, 8.0, 200), (1 / 30, 2.0, 1600)
    assert gray_luminance(*sun) > DAYLIGHT_CD_M2 > gray_luminance(*room)
    d = develop(_jpeg(tmp_path, exif=sun), "cinestill_800t", grain=0.0)
    n = develop(_jpeg(tmp_path, exif=room, name="b.jpg"), "cinestill_800t", grain=0.0)
    assert d.info["daylight"] and d.info["illuminant"] == "D55" and not n.info["daylight"]
    b, a = _codes(d), _codes(n)
    assert b[2] - b[0] > a[2] - a[0] + 30                                   # 灯光片在日光下偏蓝


def test_state_restored_and_library_default_unchanged(tmp_path):
    g = np.full((32, 48, 3), 0.18)
    before = generation.active(), rawio.METERING, rawio.HIGHLIGHT_RECON
    a = Engine(Params(film="kodak_portra_400", roll=None)).render(g)
    develop(_jpeg(tmp_path), "kodak_trix_400")
    with pytest.raises(ValueError):
        develop(_jpeg(tmp_path), exposure="x")
    with pytest.raises(FileNotFoundError):
        develop(tmp_path / "none.jpg")
    assert before == (generation.active(), rawio.METERING, rawio.HIGHLIGHT_RECON)
    assert np.array_equal(a, Engine(Params(film="kodak_portra_400", roll=None)).render(g))


def test_ev_brightens_and_over_does_not(tmp_path):
    p = _jpeg(tmp_path)
    c0, c1 = (_codes(develop(p, "kodak_portra_400", grain=0.0, ev=e))[1] for e in (0, 1))
    c2 = _codes(develop(p, "kodak_portra_400", grain=0.0, over=1.0))[1]
    assert c1 > c0 + 30 and abs(c2 - c0) < 8


def test_lamp_names(capsys):
    """--illuminant: CIE 荧光灯 / LED 名字可用, 不认识的名字给出可选项而不是 KeyError。"""
    from filmlab.__main__ import _illuminant, main
    for n in ("T", "BB4000", "D55", "FL2", "FL11", "LED-B3", "HP1"):
        assert _illuminant(n) == n
    with pytest.raises(SystemExit, match="未知光源 'TL84'.*FL11"):
        main(["x.jpg", "--illuminant", "TL84"])


def test_command_line(tmp_path, capsys):
    from filmlab.__main__ import main
    out = tmp_path / "o.png"
    main([str(_jpeg(tmp_path)), "-p", "kodak_gold_200", "-o", str(out), "--format", "half", "--grain-scale", "1.5", "--bits", "16"])
    assert out.exists() and "管线: t64_base" in capsys.readouterr().out
    main([str(_jpeg(tmp_path)), "-p", "kodak_trix_400@rodinal+w25", "-o", str(out)])       # 显影液变体只在黑白代际里能解析
    assert "管线: t64_bw" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([str(_jpeg(tmp_path)), "--generation", "nope"])
    with pytest.raises(SystemExit):
        main([str(_jpeg(tmp_path)), "--format", "nope"])


@pytest.mark.parametrize("k", [1.0, 3.0])
def test_silver_blocks_equal_whole(k):
    """分块渲染 = 整体渲染: 中心在块外、丝团伸进块内的银粒不能丢 (T57)。"""
    from filmlab.materials import bw_silver_film, silver_spec
    from silvergrain import silver as S
    before = generation.active()
    try:
        generation.use("t51_bw")
        sp = silver_spec(bw_silver_film("kodak_trix_400"), "BW-D76")
        sp = S.scale_silver(sp, k) if k != 1 else sp
        H = np.full((40, 24), 0.02)
        a, b = (S.render_silver(sp, H, 2.0, 3, rows_per_task=n, workers=1) for n in (8, 40))
        assert np.allclose(a, b, atol=1e-9)
    finally:
        generation.use(before)
