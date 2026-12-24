"""T59: 灯具亮度的实测尺寸依赖 (rawio.STOPS_SIZE)。"""
import numpy as np
import pytest
from filmlab import generation, rawio


@pytest.fixture(autouse=True)
def _restore():
    b = generation.active(); yield; generation.use(b)


def _lamp(radius, n=600):
    y, x = np.mgrid[:n, :n] - n / 2
    d = np.hypot(x, y); clip = (d <= radius).astype(float)
    rgb = np.full((n, n, 3), 0.01); rgb[d <= radius + 4] = 0.8; rgb[d <= radius] = 1.0
    return rgb, clip


def _flux(gen, radius):
    generation.use(gen); rgb, clip = _lamp(radius)
    out = rawio.reconstruct_highlights(rgb, clip, np.random.default_rng(3))
    return np.log2(out[clip > 0].mean())


def test_offset_follows_measured_size_dependence():
    # 600 px = 36 mm → 60 µm/px: 半径 0.6 px 约 36 µm, 2 px 约 120 µm, 4 px 约 240 µm
    lamp = [q[10] for q in rawio.MEASURED_FLUX["lamp"]]
    for r, k in ((0.6, 0), (2.0, 1), (4.0, 2)):
        d = _flux("t59_base", r) - _flux("t46_base", r)
        assert abs(d - (lamp[k] - lamp[2])) < 0.05, (r, d)


def test_other_generations_unchanged():
    for g in ("current", "next", "t46_base", "t51_bw"):
        generation.use(g); assert rawio.STOPS_SIZE is None
    generation.use("t59_bw"); assert rawio.STOPS_SIZE is not None
    assert generation.GENERATIONS["t59_bw"] == generation.GENERATIONS["t51_bw"]
    assert generation.BW_PROFILES["t59_bw"] == "t50" and generation.SCAN_SPATIAL["t59_bw"] == "noritsu_rpl"
