"""T66: 从 CineStill 官方曲线图读 800T 的 Cs41 / Cs2 特性曲线。图不入库, 只存读数。
python3 -I digitize.py 四联图.jpg 单图.png out.json
坐标由图框像素定: 框左右 = 相机档 −8…+8, 框上下 = 密度。每列取该颜色像素的中位。"""
import json, sys
import numpy as np
from PIL import Image

COL = {"R": lambda r, g, b: (r > 170) & (g < 110) & (b < 110), "G": lambda r, g, b: (g > 90) & (r < 90) & (b < 90) & (g - r > 50), "B": lambda r, g, b: (b > 170) & (r < 110) & (g < 130)}


def frame(im, x0, x1, y0, y1):
    """窗口内的图框: 最长的横 / 竖暗线 → (左, 右, 上, 下) 像素中心"""
    d = im[y0:y1, x0:x1].astype(float).mean(2) < 175; c, r = d.mean(0), d.mean(1); xs = np.where(c > .6)[0]; ys = np.where(r > .6)[0]
    return x0 + xs[xs < xs.mean()].mean(), x0 + xs[xs > xs.mean()].mean(), y0 + ys[ys < ys.mean()].mean(), y0 + ys[ys > ys.mean()].mean()


def read(im, win, dmax, stops):
    L, R, T, B = frame(im, *win); a = im.astype(float); out = {}
    for k, f in COL.items():
        m = f(a[..., 0], a[..., 1], a[..., 2]); v = []
        for s in stops:
            x = L + (s + 8) / 16 * (R - L); lo, hi = max(int(round(x - 2)), int(L) + 3), min(int(round(x + 2)), int(R) - 3); y = []
            for c in range(lo, hi + 1) if hi >= lo else []:
                q = np.where(m[int(T) + 2:int(B) - 2, c])[0]
                if len(q) == 0: continue
                g = np.split(q, np.where(np.diff(q) > 2)[0] + 1); g = max(g, key=len) if len(g) == 1 else min(g, key=lambda z: abs(z.mean() - (y[-1] if y else (out.get(k + "_p", g[0].mean())))))
                y.append(g.mean())
            y = np.mean(y) + int(T) + 2 if y else np.nan; out[k + "_p"] = y - int(T) - 2 if y == y else out.get(k + "_p"); v.append((B - y) / (B - T) * dmax)
        out[k] = np.array(v)
    return {k: out[k] for k in "RGB"}, (L, R, T, B)


if __name__ == "__main__":
    q, s = (np.asarray(Image.open(p).convert("RGB")) for p in sys.argv[1:3]); st = np.round(np.arange(-7.75, 7.76, .25), 2); W = {"cs41": (q, (70, 580, 45, 555), 3.5), "cs2": (q, (650, 1160, 45, 555), 3.5), "cs41_single": (s, (90, 775, 65, 755), 3.5)}; o = {"stops": st.tolist()}
    for n, (im, w, d) in W.items(): v, f = read(im, w, d, st); o[n] = {k: np.round(x, 4).tolist() for k, x in v.items()}; print(n, "图框", np.round(f, 1), "缺", {k: int(np.isnan(x).sum()) for k, x in v.items()})
    for k in "RGB":
        a, b, c = (np.array(o[n][k]) for n in ("cs41", "cs41_single", "cs2")); i = [np.abs(st - t).argmin() for t in (-7, -5, -3, -1, 0, 1, 3, 5, 7)]; print(k, "Cs41", a[i].round(3), "单图", b[i].round(3), "Cs2", c[i].round(3), "| 两图 RMS", np.sqrt(np.nanmean((a - b) ** 2)).round(4))
    json.dump(o, open(sys.argv[3], "w"))
