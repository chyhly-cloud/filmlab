"""T55q: T55n's own local-slope estimator (tools/eval/t55n_shoulder.local_slopes + pool, unchanged) on the T55n map (Dold)
and on the dense-warp map (D). Shows how much of the T55n shoulder changes with registration alone.
usage: python3 -I t55n_redo.py PREP_DIR REPO OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

prep, repo = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "tools" / "eval"))
from t55n_shoulder import local_slopes, pool, SIG, CODE_EDGES  # noqa: E402

res = {"old": {}, "new": {}}
for f in sorted(prep.glob("*.npz")):
    z = np.load(f)
    key = f.stem.replace("__", "/")
    Y = z["Y"].astype(float); ok = z["ok"]
    Ys = gaussian_filter(Y, SIG)
    for tag, arr in (("old", "Dold"), ("new", "D")):
        D = gaussian_filter(z[arr].astype(float), SIG)
        res[tag][key] = dict(bins=local_slopes(Ys, D, ok))
    print(key, flush=True)
out = {tag: dict(frames=v, pooled=pool(v)) for tag, v in res.items()}
json.dump(out, open(sys.argv[3], "w"), indent=1)
print("bin      old(frames)  new(frames)  new/old   (median over frames of per-frame median tile slope)")
for a, b in zip(out["old"]["pooled"], out["new"]["pooled"]):
    so, sn = a["slope_median"], b["slope_median"]
    print(f"{a['lo']}-{a['hi']}: {so if so is None else round(so)} ({a['n_frames']})  {sn if sn is None else round(sn)} ({b['n_frames']})  "
          f"{'' if not (so and sn) else round(sn / so, 3)}   q25-75 new {b['slope_q25'] and round(b['slope_q25'])}-{b['slope_q75'] and round(b['slope_q75'])}")
