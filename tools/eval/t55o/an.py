"""T55o analysis helpers: load real / model tile sets, the common estimators, binning.

Order (RPL zip in its own download directory; run the readers with python -I from outside it; arrays go to $T55O_OUT):
  python -I tools/eval/t55o/real_tiles.py RPL_ROOT $T55O_OUT/real        per-tile stats, 32x32 periodograms, 8x8 DCTs (numbers only)
  python tools/eval/t55o/model_tiles.py $T55O_OUT/m_grain_trix.npz grain kodak_trix_400 xtol 30,45,...,247   (and HP5+ d76)
  python -c "import model_tiles as M; M.colour_main(...)"               Portra 400 per channel (see a6_plots.py)
  python tools/eval/t55o/m_density.py $T55O_OUT/m_density.json           model film-side sigma_D(D)
  python tools/eval/t55o/a1_reconcile.py ... a6_plots.py                 the tables of docs/tasks/T55 section T55o
results/t55o_results.json.gz: the printed numbers of a1-a6 and m_density (what the docs quote)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W))
import est  # noqa: E402

REPO = W.parents[2]
OUT = Path(os.environ.get("T55O_OUT", W / "work"))      # measurement arrays (not in the repo); results/ holds the numbers
Q8 = 1.0 / 12.0
K48 = 40.0 / 42.5


class Set:
    def __init__(self, keys, rec, P2, dct=None, frame=None, spec=None):
        self.k = {str(k): i for i, k in enumerate(keys)}
        self.rec, self.P2, self.dct = rec, P2, dct
        self.spec = spec

    def __getitem__(self, name):
        return self.rec[:, self.k[name]]

    def sub(self, m):
        s = Set(list(self.k.keys()), self.rec[m], self.P2[m], None if self.dct is None else self.dct[m], spec=self.spec)
        s.frames = getattr(self, "frames", None)
        return s

    @property
    def s_px(self):
        return np.sqrt(np.maximum(self["var_px"] - Q8, 0))

    @property
    def s48(self):
        return np.sqrt(np.maximum(self["var_b2"] - Q8 / 4, 0)) * K48


def real(film, ch="L"):
    z = np.load(OUT / "real" / f"{film}_{ch}.npz")
    s = Set(z["keys"], z["rec"], z["P2"], z["dct"] if "dct" in z else None)
    s.frames = [str(f) for f in z["frames"]]
    return s


def real_sel(s, kind="t55n"):
    """t55n: flat, mean >= 12 (bins decide the rest); t51b: flat, min >= 12, max <= 250; measure: flat, 12-250, clip <= 5 %."""
    m = s["flat"] > 0.5
    if kind == "t51b":
        m &= (s["tmin"] >= 12) & (s["tmax"] <= 250)
    elif kind == "measure":
        m &= (s["frac0"] + s["frac255"]) <= 0.05
    return s.sub(m)


def model(name, tag="raw"):
    z = np.load(OUT / name)
    out = []
    for i in range(int(z["n"])):
        out.append(Set(z["keys"], z[f"{tag}_rec_{i}"], z[f"{tag}_P2_{i}"], z[f"{tag}_dct_{i}"], spec=z[f"spec_{i}"]))
    return out


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def model_curve(sets, q):
    c = np.array([med(s["mean"]) for s in sets])
    v = np.array([med(getattr(s, q)) if q in ("s_px", "s48") else med(s[q]) for s in sets])
    o = np.argsort(c)
    return c[o], v[o]


def interp(curve, code):
    c, v = curve
    return float(np.interp(code, c, v))
