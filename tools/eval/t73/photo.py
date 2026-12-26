"""T73: 同一场景的整张画面: 现行版本 | 物理模拟 (film800t) | 真实 800T 扫描 (EPFL 配对帧)。研究对照, 不是默认出片; 真实扫描只读不入库。
    FILMLAB_DATA=… python3 tools/eval/t73/photo.py 输出目录 长边像素 配方名[,配方名…] 帧…"""
import os, sys, time, warnings, zlib
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE)]


def setup(sid, size):
    """→ (测光后的线性 RGB, 引擎参数, 种子)。与 t32_epfl_trace.py 同一套输入"""
    import oracle_timing as ot, pair_compare as pc
    from filmlab import camera
    from filmlab.rawio import film_metering
    from filmlab.recipes import recipe
    raw, _, bias = ot.sources(sid); rgb = pc.load_digital(raw, size)[0]; seed = zlib.crc32(sid.encode()) % 1000; m, _ = film_metering(rgb, rng=np.random.default_rng(seed), bias_ev=bias)
    return m, {**recipe("cinestill_800t"), "camera": camera.for_raw(raw), "timing": "frame", "roll": None, "frame": seed % 36}, seed


def real(sid, shape):
    """真实扫描摆到数码画面的几何 (线性 RGB, 画外 NaN)。单应变换按 1400 档的数码图与 1600 的扫描缩图存着, 这里换算到当前尺寸"""
    import colour, oracle_timing as ot, pair_compare as pc
    from PIL import Image
    from skimage.transform import ProjectiveTransform, warp
    H, thumb = ot.geometry(sid); raw, scan, _ = ot.sources(sid); s1 = pc.load_digital(raw, 1400)[0].shape[1] / shape[1]; im = Image.open(scan).convert("RGB"); w = min(im.width, int(shape[1] * 1.15)); im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS); s2 = w / thumb.shape[1]
    c = lambda s: np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1.0]]); return warp(colour.models.eotf_sRGB(np.asarray(im, float) / 255), ProjectiveTransform(c(s2) @ H @ c(s1)), output_shape=shape, order=1, cval=np.nan)


def srgb(a): a = np.clip(np.nan_to_num(a), 0, 1); return (np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8)


def main(out, size, names, frames):
    from PIL import Image
    from film800t import photo as P
    from filmlab import generation
    from filmlab.engine import Engine, Params
    os.makedirs(out, exist_ok=True)
    for sid in frames:
        generation.use("t62_base"); m, kw, seed = setup(sid, size); Image.fromarray(srgb(real(sid, m.shape[:2]))).save(f"{out}/{sid}_real.png"); t = time.time(); e = Engine(Params(**kw)); Image.fromarray(srgb(e.scan(e.develop_negative(m)))).save(f"{out}/{sid}_now.png"); print(sid, m.shape[:2], "现行 %.0f s" % (time.time() - t), flush=True)
        for n in names: t = time.time(); e = P.PhysicalEngine(Params(**{**kw, "grain": 0}), P.load(n)); o = e.scan(e.develop_negative(m, seed=seed)); Image.fromarray(srgb(o)).save(f"{out}/{sid}_{Path(n).stem}.png"); np.save(f"{out}/{sid}_{Path(n).stem}.npy", np.asarray(o, np.float32)); print(sid, n, "%.0f s" % (time.time() - t), "灰卡 Dn", e._lab_gray.round(3).tolist(), flush=True)


if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4:])
