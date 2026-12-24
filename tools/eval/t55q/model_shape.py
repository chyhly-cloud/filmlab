"""T55q: model sigma_D(D) shape for Tri-X (D-76, XTOL) on the product path (macro Callier), closed form,
48 um circular-equivalent aperture and 20 um; ratios sigma(1.7)/sigma(0.6), sigma(1.5)/sigma(0.7), log-log exponent.
Net diffuse density (above base+fog)."""
import json
import sys

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, REPO)
from silvergrain import emulsion, silver  # noqa: E402

SIDE48 = 48.0 * np.sqrt(np.pi) / 2


def curve(em, nets, side):
    spec = em.spec
    lh = np.linspace(-6, 3, 1801)
    D = silver.silver_curve(spec, lh); f = float(silver.silver_density(spec, 0.0))
    Dm = np.maximum.accumulate(D - f + 1e-12 * np.arange(len(D)))
    return np.array([float(silver.silver_granularity(spec, 10 ** np.interp(n, Dm, lh), [side], adjacent=False)[0]) for n in nets]), float(Dm.max())


out = {}
nets = np.round(np.arange(0.3, 2.01, 0.1), 2)
for mode in ("macro", "grain"):
    with emulsion.callier_mode(mode):
        for dev in ("d76", "xtol"):
            em = emulsion.derive("kodak_trix_400", dev)
            for name, side in (("48um", SIDE48), ("20um", 20.0)):
                s, dmax = curve(em, nets, side)
                ok = nets <= dmax
                i = lambda d: float(np.interp(d, nets, s))
                sel = (nets >= 0.4) & (nets <= 1.7)
                out[f"{mode}/{dev}/{name}"] = dict(net=nets.tolist(), sigma=s.tolist(), dmax_net=dmax,
                                                   r17_06=i(1.7) / i(0.6), r15_07=i(1.5) / i(0.7), r19_06=i(1.9) / i(0.6),
                                                   p_04_17=float(np.polyfit(np.log(nets[sel]), np.log(s[sel]), 1)[0]))
                o = out[f"{mode}/{dev}/{name}"]
                print(mode, dev, name, "Dmax_net %.2f" % dmax, "s(0.6) %.4f s(1.7) %.4f" % (i(0.6), i(1.7)),
                      "r17/06 %.3f r15/07 %.3f r19/06 %.3f p %.3f" % (o["r17_06"], o["r15_07"], o["r19_06"], o["p_04_17"]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
