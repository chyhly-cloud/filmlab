"""T77 第 9 节: 没有真片对照的普通夜景。三种: 现在的默认 / 光晕 .146 + 实测条件分布估计的灯亮度 / 光晕 .230 + 同上。
FILMLAB_DATA=… python3 others.py RAW目录 输出目录 长边"""
import os, sys, glob, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def job(a):
    p, out, size, i = a; from filmlab import generation as g; from filmlab.engine import Engine; from filmlab.develop import develop; from PIL import Image, ImageDraw, ImageFont; import numpy as np
    n = "t62_base"
    if i:
        g.HIGHLIGHT_RECON[n] = "measured_cond2"; g.STOPS_SIZE[n] = None; k = (.146, .230)[i - 1] / .094; b = Engine._back_reflect
        Engine._back_reflect = property(lambda s: b.fget(s) * k)
    r = develop(p, "cinestill_800t", size=size); x = np.clip(r.linear, 0, 1); im = (np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8)
    im = Image.fromarray(im); o = Image.new("RGB", (im.width, im.height + 40)); o.paste(im, (0, 40)); ImageDraw.Draw(o).text((8, 6), ("current default", "NEW  halo C", "NEW  halo D")[i], fill="white", font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)); o.save(f"{out}/{Path(p).stem}_{i}.png"); return Path(p).stem, i, r.info["exposure"], r.info["camera"]


if __name__ == "__main__":
    import multiprocessing as mp; from PIL import Image; d, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3]); F = sorted(glob.glob(d + "/*.dng"))
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as P: [print(*x, flush=True) for x in P.imap_unordered(job, [(p, out, size, i) for p in F for i in range(3)])]
    for p in F:
        s = Path(p).stem; I = [Image.open(f"{out}/{s}_{i}.png") for i in range(3)]; w, h = I[0].size; tall = h > w; o = Image.new("RGB", (3 * w, h) if tall else (w, 3 * h)); [o.paste(im, (j * w, 0) if tall else (0, j * h)) for j, im in enumerate(I)]; o.save(f"{out}/sheet_{s}.png"); print(o.size)
