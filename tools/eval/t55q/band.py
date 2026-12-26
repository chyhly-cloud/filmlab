"""T55q step 3b: band-pass transfer H(band, code class) = sum(Cb*Db)/sum(Db^2) of scan code on copy density, real vs simulated
copy chain (slopes.simulate: D_sim = copy-degraded g(C), constant true slope at every scale, same copy blur and copy-noise(D)).
H_real/H_sim per band and code class = scale-dependent slope relative to the large-scale tone (1 = no scale dependence).
Bands: DoG (s1, s2) scan px. Tiles 32 px; class by tile mean of C smoothed sigma 8; tiles need Db std >= floor.
usage: python3 -I band.py PREP_DIR OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.argv, _args = sys.argv[:1] + [sys.argv[1], "/dev/null"], sys.argv
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("slopes_mod", str(Path(__file__).resolve().parent / "slopes.py"))
src = open(spec.origin).read().replace("\nmain()\n", "\n")
mod = type(sys)("slopes_mod"); exec(compile(src, spec.origin, "exec"), mod.__dict__)
sys.argv = _args

BANDS = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0))
CLS = ((100, 150), (150, 200), (200, 216), (216, 228), (228, 240), (240, 250))
TILE = 32


def transfer(C, D, ok):
    Cl = gaussian_filter(C, 8.0)
    out = {}
    H, W = C.shape
    hh, ww = H // TILE, W // TILE
    tl = lambda a: a[:hh * TILE, :ww * TILE].reshape(hh, TILE, ww, TILE)
    okt = tl(ok.astype(float)).mean((1, 3)) > 0.999
    cm = tl(Cl).mean((1, 3))
    for s1, s2 in BANDS:
        Cb = gaussian_filter(C, s1) - gaussian_filter(C, s2)
        Db = gaussian_filter(D, s1) - gaussian_filter(D, s2)
        scd = tl(Cb * Db).sum((1, 3)); sdd = tl(Db * Db).sum((1, 3))
        sd = np.sqrt(sdd / TILE ** 2)
        row = []
        for lo, hi in CLS:
            m = okt & (cm >= lo) & (cm < hi) & (sd >= 0.004)
            row.append([float(scd[m].sum()), float(sdd[m].sum()), int(m.sum())])
        out[f"{s1:g}-{s2:g}"] = row
    return out


res = {}
for f in sorted(Path(_args[1]).glob("*.npz")):
    zz = np.load(f)
    z = {k: (zz[k].astype(float) if zz[k].dtype == np.float32 else zz[k]) for k in zz.files}
    r = dict(real=transfer(z["Y"], z["D"], z["ok"]))
    (sb, rr, pr), _ = mod.fit_sigb(z, cands=(2.25, 3.0, 3.75))
    for ns in (1.0, 2.0):
        Ys, Dsim, oks, g, _ = mod.simulate(z, sb, seed=2, noise_scale=ns)
        r[f"sim_n{ns:g}"] = transfer(Ys, Dsim, oks)
    r["sigb"] = sb
    res[f.stem] = r
    print(f.stem, "sigb", sb, flush=True)
json.dump(dict(bands=[f"{a:g}-{b:g}" for a, b in BANDS], classes=CLS, frames=res), open(_args[2], "w"))
