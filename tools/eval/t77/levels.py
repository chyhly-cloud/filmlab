"""T77 第 4 节: 同一场景, 只改片基光晕的强度 (t62_base 其余不动), 与真实扫描拼成整图, 供人看图选。不改默认链。
    FILMLAB_DATA=… python3 tools/eval/t77/levels.py 输出目录 长边像素 帧…"""
import os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE.parent / "t73"), str(HERE)]
NOW = .094; LEVELS = ((.039, "A  0.039 lamp measurement"), (.094, "B  0.094 current default"), (.146, "C  0.146 chart measurement (average)"), (.230, "D  0.230 chart measurement (brightest patch)"))      # 返回 ÷ 直接


def job(a):
    out, size, sid, i = a; import photo as P; from filmlab import generation; from filmlab.engine import Engine, Params; from PIL import Image
    generation.use("t62_base"); m, kw, seed = P.setup(sid, size)
    if i < 0:
        import colour, judge as J, oracle_timing as ot, register_dense as rd; _, r, H = rd.pair(sid); G = np.load(f"{ot.GEO}/dense_{sid}.npz"); q = rd.sample(colour.models.eotf_sRGB(r), G["map"]); Image.fromarray(P.srgb(q)).resize((m.shape[1], m.shape[0]), Image.LANCZOS).save(f"{out}/{sid}_real.png"); return a
    k = LEVELS[i][0] / NOW
    class E(Engine):
        @property
        def _back_reflect(self): return super()._back_reflect * k
    e = E(Params(**kw)); Image.fromarray(P.srgb(e.scan(e.develop_negative(m)))).save(f"{out}/{sid}_{i}.png"); return a


if __name__ == "__main__":
    import multiprocessing as mp; from PIL import Image, ImageDraw, ImageFont
    out, size, S = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; os.makedirs(out, exist_ok=True)
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for r in p.imap_unordered(job, [(out, size, s, i) for s in S for i in range(-1, 4)]): print(r[2:], flush=True)
    ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    for s in S:
        ims = [(Image.open(f"{out}/{s}_{i if i >= 0 else 'real'}.png"), t) for i, t in [(-1, "REAL 800T scan")] + [(i, l[1]) for i, l in enumerate(LEVELS)]]; w, h = ims[0][0].size; o = Image.new("RGB", (w, 5 * (h + 46)))
        for j, (im, t) in enumerate(ims): ImageDraw.Draw(o).text((10, j * (h + 46) + 6), t, fill="white", font=ft); o.paste(im, (0, j * (h + 46) + 46))
        o.save(f"{out}/{s}_levels.png")
