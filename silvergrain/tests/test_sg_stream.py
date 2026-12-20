"""T55p: 分条管线 (stream.py) 与整幅路径逐位相同; 各分条原语与整幅的 numpy / scipy 运算逐位相同; 峰值内存的回归界。"""
import sys
import tracemalloc

import numpy as np
import pytest

import silvergrain as sg
from silvergrain import stream

I = sys.modules["silvergrain.image"]
R = sys.modules["silvergrain.render"]


# ------------------------------------------------------------------ 原语 --
def test_pairwise_sum_equals_numpy():
    rng = np.random.default_rng(1)
    for n in (1, 7, 8192, 8193, 70001, 3 * 65536 + 5):
        x = rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3, n)
        for step in (1000, 8192, 12345, n):
            p = stream.PairwiseSum(n)
            for i in range(0, n, step):
                p.feed(x[i:i + step])
            assert p.total() == np.sum(x) and p.total() / n == np.mean(x), (n, step)
    x = rng.random((301, 207))                       # 二维 C 连续 (finish_lab 的 np.mean(fc)) 与 (N, 1) 的 mean(0)
    p = stream.PairwiseSum(x.size)
    for r0 in range(0, 301, 64):
        p.feed(x[r0:r0 + 64])
    assert p.total() / x.size == np.mean(x) == x.reshape(-1, 1).mean(0)[0]


def test_exact_median_equals_numpy():
    rng = np.random.default_rng(2)
    for n in (1, 2, 5, 1000, 100001):
        x = np.round(rng.standard_normal(n), 2) * 37.0       # 很多重复值
        x[: n // 10] = -x[: n // 10] - 1e-300
        for step in (3, 999, n):
            m = stream.ExactMedian(n)
            for f, end in ((m.feed1, m.end1), (m.feed2, m.end2), (m.feed3, None)):
                for i in range(0, n, step):
                    f(x[i:i + step])
                if end is not None:
                    end()
            assert m.result() == np.median(x), (n, step)


@pytest.mark.parametrize("shape,s", [((97, 131), 1.3), ((64, 64), 0.4), ((257, 61), 2.7), ((5, 300), 0.8)])
def test_gauss_rows_equals_gauss(shape, s):
    a = np.random.default_rng(3).standard_normal(shape)
    ref = I._gauss(a, s)
    for rows, cols in ((7, 5), (64, 256), (1000, 1000)):
        out = np.full(shape, np.nan)

        def put(r0, r1, y):
            out[r0:r1] = y
        stream.gauss_rows(lambda r0, r1: a[r0:r1], put, shape[0], shape[1], s, rows=rows, cols=cols)
        assert np.array_equal(out, ref), (rows, cols)


def test_padded_noise_equals_np_pad():
    for shape, r in (((700, 90), 13), ((40, 30), 0), ((10, 50), 17), ((513, 20), 20)):
        old = R.NOISE_ROWS
        for rows in (7, 512):
            R.NOISE_ROWS = rows
            try:
                a = R._padded_noise(np.random.default_rng(5), shape, r)
            finally:
                R.NOISE_ROWS = old
            b = np.pad(np.random.default_rng(5).standard_normal(shape).astype(np.float32), r, mode="symmetric")
            assert a.dtype == np.float32 and np.array_equal(a, b), (shape, r, rows)


def test_row_resample_equals_resample2():
    rng = np.random.default_rng(6)
    for (h, w), (H, W) in (((200, 150), (171, 129)), ((90, 70), (137, 101))):
        X = rng.standard_normal((h, w, 3))
        ref = I.resample2(X, (H, W))
        Ay, Ax = I._resample_matrix(h, H), I._resample_matrix(w, W)
        for step in (1, 17, H):
            out = np.empty_like(ref)
            for n0 in range(0, H, step):
                n1 = min(H, n0 + step)
                sub, k0, k1 = stream._sub_rows(Ay, n0, n1)
                out[n0:n1] = stream._resample_rows(sub, Ax, X[k0:k1])
            assert np.array_equal(out, ref), step


def test_photo_read_write_strips_equal_whole():
    """读入的解码 (photo._decode) 与写出的量化 (photo._quantize) 按行条, 与整幅一次 (行条 = 全高) 逐位相同。"""
    from silvergrain import photo as P
    rng = np.random.default_rng(8)
    arr16 = rng.integers(0, 65536, (61, 37, 3)).astype(np.uint16)
    M = P.to_working(P.colorants("display_p3"))
    trc = [("para", 3, [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045])] * 3
    lin = rng.uniform(-0.2, 1.3, (61, 37, 3))
    p3 = P.Photo(linear=None, space="display_p3", matrix=M, trc=trc, icc=P.make_icc("display_p3"))
    gray = P.Photo(linear=None, space="gray", trc=[("gamma", 2.2)], icc=P.make_icc("srgb", gray=True, trc=("gamma", 2.2)))
    old = P.ROWS
    try:
        res = []
        for rows in (100000, 7):
            P.ROWS = rows
            res.append([P._decode(arr16, 65535, "srgb", None, None, False),
                        P._decode(arr16, 65535, "display_p3", trc, M, False),
                        P._decode(arr16[..., 0], 65535, "gray", [("gamma", 2.2)], None, True),
                        P._quantize(lin, None, "grain", 8)[0], P._quantize(lin, p3, "grain", 16)[0],
                        P._quantize(lin[..., 1], gray, "grain", 8)[0]])
    finally:
        P.ROWS = old
    for a, b in zip(*res):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert np.array_equal(res[0][0], I.srgb_decode(arr16 / 65535.0))
    assert np.array_equal(res[0][3], np.round(I.srgb_encode(np.clip(lin, 0, 1)) * 255).astype(np.uint8))


# ---------------------------------------------------- 分条 = 整幅 (端到端) --
def _scene(h=200, w=264):
    """含 HDR 白 (照片截到 1, 走 T55m 的截断像素与冲印店软件的补算块)、正好 1.0、纯黑、彩色渐变与细节。"""
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    img = np.stack([0.05 + 0.6 * x, 0.04 + 0.5 * y, 0.3 * (1 - x) * (1 - y) + 0.02], -1)
    img += 0.08 * np.random.default_rng(7).random((h, w, 3))
    img[10:60, 20:90] = 4.0
    img[70:100, 150:240] = 1.0
    img[120:140, :] = 0.0
    img[150:190, 30:120] = (1.6, 0.02, 0.01)                # 单通道截断
    return img


def _both(img, rows_list, **kw):
    """整幅路径一次, 分条路径 (各 ROWS) 各一次; 返回 (整幅, [分条…]), 并确认分条路径确实走了。"""
    stream.ENABLED = False
    try:
        ref = sg.apply_to_image(img, **kw)
    finally:
        stream.ENABLED = True
    outs = []
    old_rows, old_run = stream.ROWS, stream.run
    calls = []

    def run(*a, **k):
        calls.append(1)
        return old_run(*a, **k)
    stream.run = run
    try:
        for rows in rows_list:
            stream.ROWS = rows
            outs.append(sg.apply_to_image(img, **kw))
    finally:
        stream.ROWS, stream.run = old_rows, old_run
    assert len(calls) == len(rows_list), "没有走分条路径"
    return ref, outs


def _same(ref, out):
    assert np.array_equal(ref.linear, out.linear)
    a = {k: v for k, v in ref.info.items() if k != "seconds"}
    b = {k: v for k, v in out.info.items() if k != "seconds"}
    assert list(a) == list(b) and repr(a) == repr(b)


@pytest.mark.parametrize("kw", [
    dict(film="kodak_trix_400"),
    dict(film="kodak_trix_400", developer="rodinal", grain_scale=2.0, timing="auto", workers=1, format=264 * 36 / 1000),
    dict(film="kodak_portra_400"),
    dict(film="kodak_portra_400", grain_scale=2.0, workers=1),
    dict(film="fujifilm_xtra_400", timing="greyworld"),
])
def test_stream_equals_full_frame(kw):
    """分条与整幅逐位相同 (输出与信息字段); 行条 16 / 32 / 64, 冲印店软件的补算块缩到 64 (多块、跨条), 让条边落在
    锐化 (上下 1 行)、色度高斯与补算窗口 (2R + 2) 的作用范围里。"""
    img = _scene()
    old = I.SOFTWARE_TILE
    I.SOFTWARE_TILE = 64
    try:
        kw = dict(kw); fmt = kw.pop("format", 264 * 6 / 1000)       # k = 2 的 closed_form 要原生像素 > 5.34 µm
        ref, outs = _both(img, (16, 32, 64), format=fmt, seed=3, **kw)
    finally:
        I.SOFTWARE_TILE = old
    if "clipped" in ref.info and len(ref.info["clipped"]) == 3:
        assert any(c.get("changed_hi", 0) for c in ref.info["clipped"]), "场景没有触发补算块"
    for o in outs:
        _same(ref, o)


def test_stream_equals_full_frame_variants():
    """广色域 (P3) 照片、灰度输入、截断锚 lab / off、奇数尺寸、照片 = 原生网格 (不重采样)、workers 1 / 3。"""
    from silvergrain import photo as P
    img = _scene(131, 187)
    cases = []
    M = P.to_working(P.colorants("display_p3"))
    p3 = P.Photo(linear=img @ M.T, space="display_p3", matrix=M)
    cases.append((p3, dict(film="kodak_portra_400"), "photo"))
    cases.append((img.mean(-1), dict(film="ilford_hp5_plus"), "photo"))
    cases.append((img, dict(film="kodak_portra_400", workers=3), "lab"))
    cases.append((img, dict(film="kodak_trix_400", workers=3), "off"))
    for src, kw, anchor in cases:
        old = I.CLIP_ANCHOR
        I.CLIP_ANCHOR = anchor
        try:
            ref, outs = _both(src, (32,), format=187 * 6 / 1000, seed=5, **kw)
        finally:
            I.CLIP_ANCHOR = old
        _same(ref, outs[0])
    # 照片的像素间距 = 原生网格 (s = 1): 不重采样的分支
    img = _scene(96, 128)
    for fmt in (128 * 5.3333333 / 1000, 128 * 3 / 1000):      # 原生 = 照片 (s = 1); 原生比照片粗
        ref, outs = _both(img, (16,), format=fmt, seed=1, film="kodak_trix_400")
        _same(ref, outs[0])


def test_stream_not_used_for_other_paths():
    """full 模式、显式银粒、反转片、metering="average"、keep_render 等走整幅路径。"""
    img = _scene(64, 96)
    calls = []
    old = stream.run
    stream.run = lambda *a, **k: calls.append(1) or old(*a, **k)
    try:
        for kw in (dict(film="kodak_portra_400", mode="full"), dict(film="kodak_trix_400", method="explicit"),
                   dict(film="kodak_ektachrome_100"), dict(film="kodak_trix_400", metering="average"),
                   dict(film="kodak_trix_400", lab=None)):
            sg.apply_to_image(img, format=96 * 6 / 1000, **kw)
    finally:
        stream.run = old
    assert not calls


def test_caller_array_not_modified():
    """T55p 起调用者的 C 连续 float64 数组 (与 Photo 的像素) 不再复制: 各路径都不改写它。"""
    from silvergrain import photo as P
    img = _scene(64, 96)
    M = P.to_working(P.colorants("display_p3"))
    for kw in (dict(film="kodak_trix_400"), dict(film="kodak_portra_400"), dict(film="kodak_portra_400", mode="full"),
               dict(film="kodak_trix_400", mode="full"), dict(film="kodak_trix_400", lab=None),
               dict(film="kodak_portra_400", metering="average"), dict(film="kodak_trix_400", keep_render=True)):
        a = img.copy()
        sg.apply_to_image(a, format=96 * 6 / 1000, **kw)
        assert np.array_equal(a, img), kw
        ph = P.Photo(linear=img @ M.T, space="display_p3", matrix=M)
        ref = ph.linear.copy()
        sg.apply_to_image(ph, format=96 * 6 / 1000, **kw)
        assert np.array_equal(ph.linear, ref), kw


# ---------------------------------------------------------------- 内存 --
@pytest.mark.parametrize("film,bound", [("kodak_trix_400", 140.0), ("kodak_portra_400", 150.0)])
def test_peak_memory_per_pixel(film, bound):
    """1100 × 1650 的照片、像素间距同 35 mm 的 24 MP (6 µm, 原生网格略细), 默认设置: Python 堆的峰值 (tracemalloc;
    不含调用者的输入) 每像素的上界 (字节)。T55p 实测 Tri-X 118、Portra 113; 整幅路径 (T55p 之前) 165、371。"""
    h, w = 1100, 1650
    y, x = np.mgrid[0:h, 0:w]
    img = 0.18 * (1.0 + 0.8 * np.sin(x / 37.0) * np.cos(y / 23.0))[..., None] * np.array([1.0, 0.9, 0.7])
    tracemalloc.start()
    try:
        sg.apply_to_image(img, film=film, seed=1, format=w * 6 / 1000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak / (h * w) < bound, peak / (h * w)
